from pathlib import Path

import typer

from app.models import tune as t

app = typer.Typer(name="model", help="Model Operations")


@app.command()
def tune(
    jsonl_path: Path = typer.Argument(..., help="Chat-format jsonl produced by `model prepare`."),
    base_model: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct", "--base-model"),
    out_dir: Path = typer.Option(Path("models/factcheck"), "--out"),
    epochs: int = typer.Option(1, "--epochs"),
) -> None:
    """LoRA fine-tune base_model on jsonl_path."""

    t.run_tuning(jsonl_path, base_model, out_dir, epochs)
    typer.echo(f"adapter saved to {out_dir}")
