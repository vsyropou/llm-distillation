import datetime as dt
import json
from enum import StrEnum
from hashlib import md5
from pathlib import Path
from typing import Annotated

import typer
import yaml
from httpx import HTTPError
from rich.console import Console

from app.models.functions import evaluate_file
from app.pipeline.config import create_pipeline_from_config, load_pipeline_config
from app.pipeline.destinations import FileDestination
from app.pipeline.runner import PipelineRunner
from app.types import QUANTIZED_LABELS


class Models(StrEnum):
    # Qwen 2.5
    QWEN25_0_5B_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"
    QWEN25_1_5B_INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"

    # Qwen 3
    QWEN3_0_6B = "Qwen/Qwen3-0.6B"

    # SmolLM2
    SMOLLM2_135M_INSTRUCT = "HuggingFaceTB/SmolLM2-135M-Instruct"
    SMOLLM2_360M_INSTRUCT = "HuggingFaceTB/SmolLM2-360M-Instruct"
    SMOLLM2_1_7B_INSTRUCT = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

    # TinyLlama
    TINYLLAMA_1_1B = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    # Llama 3.2
    LLAMA32_1B_INSTRUCT = "meta-llama/Llama-3.2-1B-Instruct"

    # Gemma 3
    GEMMA3_1B_IT = "google/gemma-3-1b-it"

    # OLMo 2
    OLMO2_1B_INSTRUCT = "allenai/OLMo-2-0425-1B-Instruct"

    # StableLM 2
    STABLELM2_1_6B_CHAT = "stabilityai/stablelm-2-1_6b-chat"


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
    out_dir: Annotated[Path, typer.Option("--out")] = Path("models/tuned"),
    epochs: Annotated[int, typer.Option("--epochs")] = 3,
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
        run_id = Path(str(base_model)) / dt.datetime.now().isoformat()

        t.run_tuning(
            jsonl_path=jsonl_path,
            base_model=str(base_model),
            out_dir=out_dir / run_id,
            epochs=epochs,
            params=hyperparameters,
        )

        # write hyperparameters
        path = Path("experiments") / run_id / "hyperparameters.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as config_file:
            yaml.dump(hyperparameters, config_file)

        # write data hash:
        path = Path("experiments") / run_id / "data-hash.json"
        with open(path, "w") as data_hash:
            json.dump(
                {
                    "jsonl_path": str(jsonl_path),
                    "hash": md5(open(jsonl_path).read().encode()).hexdigest(),
                },
                data_hash,
            )

        typer.echo(f"adapter saved to {out_dir / run_id}")

    except ValueError as e:
        err_console.print(str(e))
    except HTTPError as e:
        err_console.print(str(e))

    Console().print(f"Use this path in the scoring pipeline: `--out-dir {run_id}`")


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
    q: Annotated[int, typer.Option("--q", help="The base model quantization used in llama serving, e.g. 4")],
    batch_size: Annotated[int, typer.Option(min=1, max=100, help="Number of source items to process per batch")] = 10,
) -> None:
    """
    Runs a scoring pipeline.
    """

    try:
        name = load_pipeline_config(spec).name
        source, pipeline, _, adapter, sampler = create_pipeline_from_config(spec)

        slug = Path("models/live/base/MODEL").read_text().strip()
        now = dt.datetime.now().isoformat()
        filename = Path("experiments") / slug / now / f"{name}.jsonl"

        runner = PipelineRunner(
            source=source,
            pipeline=pipeline,
            destination=FileDestination(filename=str(filename), as_json=True),
            batch_size=batch_size,
            adapter=adapter,
            sampler=sampler,
        )
        runner.run()

        metrics = evaluate_file(filename)

        meta = metrics.model_dump()
        meta.update({k.value: v for k, v in QUANTIZED_LABELS.items()})
        meta.update({"quantization": q, "slug": slug})
        with open(filename.parent / f"{filename.stem}-meta.json", "w") as f:
            json.dump(meta, f)

    except ValueError as e:
        err_console.print(str(e))
    except HTTPError as e:
        err_console.print(str(e))
