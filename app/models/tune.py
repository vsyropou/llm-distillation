"""
Fine-tuning entry points: LoRA SFT on chat-format jsonl → adapter on disk.
"""

import json
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer  # type: ignore[attr-defined]


def split(jsonl_path: Path) -> Dataset:
    dataset = load_dataset("json", data_files=str(jsonl_path), split="train").remove_columns(["source", "metadata"])

    train_ds = dataset.filter(lambda r: r["split"] == "train")
    eval_ds = dataset.filter(lambda r: r["split"] == "validation")

    return train_ds, eval_ds


def run_tuning(
    jsonl_path: Path, base_model: str, out_dir: Path, epochs: int = 1, params: dict[str, Any] | None = None
) -> None:
    """LoRA-SFT the base model on chat-format jsonl; saves adapter, tokenizer, metrics to out_dir."""
    params = params or {}

    train_ds, eval_ds = split(jsonl_path)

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
        **params.get("sft_trainer", {}),
    )

    trainer.train()

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
