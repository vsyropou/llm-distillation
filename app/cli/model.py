import datetime as dt
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
import yaml

from app.models import tune as t


class BaseModels(StrEnum):
    QWEN_05B_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"
    QWEN_15B_INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"
    QWEN_3B_INSTRUCT = "Qwen/Qwen2.5-3B-Instruct"
    QWEN3_17B = "Qwen/Qwen3-1.7B"


app = typer.Typer(name="model", help="Model Operations")


@app.command()
def tune(
    base_model: Annotated[BaseModels, typer.Argument(help="Base model to fine-tune.")],
    jsonl_path: Annotated[
        Path,
        typer.Option(
            "--data",
            exists=True,
            readable=True,
            file_okay=True,
            dir_okay=False,
            help="Chat-format jsonl produced by `model prepare`.",
        ),
    ],
    out_dir: Path = typer.Option(Path("models/tuned"), "--out"),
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

    # read hyperparameters
    with params.open() as config_file:
        hyperparameters = yaml.safe_load(config_file)

    # model output path
    path = out_dir / base_model / str(dt.datetime.now(dt.UTC))
    t.run_tuning(
        jsonl_path=jsonl_path,
        base_model=base_model,
        out_dir=path,
        epochs=epochs,
        params=hyperparameters,
    )

    # write hyperparameters
    with open(path / "hyperparameters.yaml", "w") as config_file:
        yaml.dump(hyperparameters, config_file)

    typer.echo(f"adapter saved to {path}")
