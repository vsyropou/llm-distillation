from pathlib import Path
from typing import Annotated

import typer
import yaml

from app.models import tune as t

app = typer.Typer(name="model", help="Model Operations")


@app.command()
def tune(
    jsonl_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            file_okay=True,
            dir_okay=False,
            help="Chat-format jsonl produced by `model prepare`.",
        ),
    ],
    base_model: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct", "--base-model"),
    out_dir: Path = typer.Option(Path("models/factcheck"), "--out"),
    epochs: int = typer.Option(1, "--epochs"),
    params: Annotated[
        Path,
        typer.Option(
            exists=True,
            readable=True,
            file_okay=True,
            dir_okay=False,
            help="Hyperparameters yaml path.",
        ),
    ] = Path("hyperparameters/base.yaml"),
) -> None:
    """Fine tune a base_model on jsonl_path data, using tuning params."""

    # hyperparameters
    with params.open() as config_file:
        hyperparameters = yaml.safe_load(config_file)

    t.run_tuning(
        jsonl_path=jsonl_path,
        base_model=base_model,
        out_dir=out_dir,
        epochs=epochs,
        params=hyperparameters,
    )
    typer.echo(f"adapter saved to {out_dir}")
