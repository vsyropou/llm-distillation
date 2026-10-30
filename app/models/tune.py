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


def split(jsonl_path: Path) -> tuple[Dataset, Dataset]:
    """Split a chat-format jsonl into train/validation HF datasets ready for SFTTrainer.

    Rows coming in look like `{"features": {...}, "metadata": {"split": ..., "messages": [...]}}`;
    SFTTrainer trains on a top-level `messages` column, so we keep only that and drop the rest.
    Split tags are "train" and "validation" — written by the pipeline's sampler.
    """

    dataset = load_dataset("json", data_files=str(jsonl_path), split="train")

    def _flat(r: dict) -> dict:
        return {"messages": r["metadata"]["messages"], "_split": r["metadata"]["split"]}

    dataset = dataset.map(_flat, remove_columns=dataset.column_names)

    train_ds = dataset.filter(lambda r: r["_split"] == "train").remove_columns(["_split"])
    eval_ds = dataset.filter(lambda r: r["_split"] == "validation").remove_columns(["_split"])

    # Filter preserves the parent's split name (NamedSplit('train')); override so the
    # eval side reports itself accurately to consumers that read .split metadata.
    eval_ds = Dataset.from_dict(eval_ds.to_dict(), split="validation")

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
