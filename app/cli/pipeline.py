from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from app.compose.pipeline import Pipeline

app = typer.Typer(name="pipeline", help="Pipelines")


@app.command()
def run(
    yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            file_okay=True,
            dir_okay=False,
            help="The file containing the pipeline's specification",
        ),
    ],
    batch_wait: Annotated[
        float, typer.Option(min=0, help="Seconds to wait between batches (throttles HTTP transformers)")
    ] = 0.0,
) -> None:
    """
    Runs a pipeline.
    """

    try:
        _, pipeline = Pipeline.from_yaml(yaml)
        pipeline.run(batch_wait=batch_wait)
    except Exception as e:
        Console(stderr=True).print(str(e))
