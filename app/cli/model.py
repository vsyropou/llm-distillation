import datetime as dt
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
import yaml
from httpx import HTTPError
from rich.console import Console

from app.pipeline.config import create_pipeline_from_config
from app.pipeline.destinations import FileDestination
from app.pipeline.runner import PipelineRunner


class Models(StrEnum):
    """Known Hugging Face model ids available for tuning and scoring."""

    QWEN_05B_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"
    QWEN_15B_INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"
    QWEN_3B_INSTRUCT = "Qwen/Qwen2.5-3B-Instruct"
    QWEN3_17B = "Qwen/Qwen3-1.7B"
    SMOLLM2_360M_INSTRUCT = "HuggingFaceTB/SmolLM2-360M-Instruct"


app = typer.Typer(name="model", help="Model Operations")

err_console = Console(stderr=True)


@app.command()
def tune(
    base_model: Annotated[Models, typer.Argument(help="Base model to fine-tune.")],
    jsonl_path: Annotated[
        Path,
        typer.Option(
            "--data",
            exists=True,
            readable=True,
            file_okay=True,
            dir_okay=False,
            help="Chat-format jsonl produced by `model prepare`, e.g. data/prepare-sft.jsonl.",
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

    # Lazy import: keeps torch/transformers/peft/trl out of the serving image's
    # import path. Only resolved when the `tune` command actually runs.
    from app.models import tune as t

    try:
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

    except ValueError as e:
        err_console.print(str(e))
    except HTTPError as e:
        err_console.print(str(e))


@app.command()
def score(
    spec: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            file_okay=True,
            dir_okay=False,
            help="The file containing the pipeline's specification",
        ),
    ],
    model: Annotated[Models, typer.Option("--model", help="Base model to fine-tune.")],
    batch_size: Annotated[int, typer.Option(min=1, max=100, help="Number of source items to process per batch")] = 10,
) -> None:
    """
    Runs a pipeline.
    """

    try:
        source, pipeline, destination, adapter, sampler = create_pipeline_from_config(spec)
        if not isinstance(destination, FileDestination):
            raise ValueError("model score requires a file destination")

        now = str(dt.datetime.now(dt.UTC))
        original = Path(destination.filename)
        filename = original.parent / model / now / f"{original.stem}{original.suffix}"

        runner = PipelineRunner(
            source=source,
            pipeline=pipeline,
            destination=FileDestination(filename=str(filename), as_json=destination.as_json),
            batch_size=batch_size,
            adapter=adapter,
            sampler=sampler,
        )
        runner.run()
    except ValueError as e:
        err_console.print(str(e))
    except HTTPError as e:
        err_console.print(str(e))
