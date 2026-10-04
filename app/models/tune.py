"""
Fine-tuning entry points: LoRA SFT on chat-format jsonl → adapter on disk.
"""

import json
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def run_tuning(jsonl_path: Path, base_model: str, out_dir: Path, epochs: int = 1) -> None:
    dataset = load_dataset("json", data_files=str(jsonl_path), split="train").remove_columns(["source", "metadata"])

    train_ds = dataset.filter(lambda r: r["split"] == "train").select(range(10))
    eval_ds = dataset.filter(lambda r: r["split"] == "validation").select(range(10))

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model)
    model.config.use_cache = False

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
    config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        eval_strategy="epoch",
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        max_length=1024,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=lora,
    )

    trainer.train()

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    keys = ("epoch", "loss", "eval_loss", "eval_entropy", "train_loss", "total_flos")
    metrics = [
        {k: entry[k] for k in keys if k in entry}
        for entry in trainer.state.log_history
        if any(k in entry for k in keys[1:])
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
