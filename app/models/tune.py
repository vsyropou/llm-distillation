"""
Fine-tuning entry points: LoRA SFT on chat-format jsonl → adapter on disk.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import EvalPrediction
from trl import SFTConfig, SFTTrainer

_IGNORE = -100
_VERDICT = re.compile(r":\s*(true|false)\b")


# TODO: Remove them. Proved to wishful thinking
def _is_true(text: str) -> bool | None:
    """Extract the boolean value from a `{"is_true": <bool>}` string, or None if not parseable."""
    match = _VERDICT.search(text)
    return match.group(1) == "true" if match else None


def make_classification_metrics(tokenizer: AutoTokenizer) -> Callable[[EvalPrediction], dict[str, float]]:
    def compute_metrics(eval_prediction: EvalPrediction) -> dict[str, float]:
        predictions, labels = eval_prediction
        if labels is None or not isinstance(predictions, np.ndarray):
            return {}
        preds = np.argmax(predictions, axis=-1)
        tp = fp = tn = fn = 0
        for pred_row, label_row in zip(preds, labels, strict=True):
            keep = np.where(label_row != _IGNORE)[0]
            pred = _is_true(tokenizer.decode(pred_row[keep].tolist(), skip_special_tokens=True))
            label = _is_true(tokenizer.decode(label_row[keep].tolist(), skip_special_tokens=True))
            if pred is None or label is None:
                continue
            if label:
                tp, fn = tp + pred, fn + (not pred)
            else:
                fp, tn = fp + pred, tn + (not pred)
        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}

    return compute_metrics


def run_tuning(
    jsonl_path: Path, base_model: str, out_dir: Path, epochs: int = 1, params: dict[str, Any] | None = None
) -> None:
    # TODO: Module out this data prep in order to be able to test i
    params = params or {}
    dataset = load_dataset("json", data_files=str(jsonl_path), split="train").remove_columns(["source", "metadata"])

    train_ds = dataset.filter(lambda r: r["split"] == "train")
    eval_ds = dataset.filter(lambda r: r["split"] == "validation")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model)
    model.config.use_cache = False

    lora = LoraConfig(**params.get("lora_config", {}))
    config = SFTConfig(output_dir=str(out_dir), num_train_epochs=epochs, **params.get("sft_config", {}))
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=lora,
        compute_metrics=make_classification_metrics(tokenizer),
        **params.get("sft_trainer", {}),
    )

    trainer.train()

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
