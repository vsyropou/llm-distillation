from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

from app.models.functions import explain, predict
from app.pipeline.config import create_pipeline_from_config
from app.schemas import Explanation, ModelRequest, ModelResponse

PWD = Path(__file__).parent


def _provider(
    fn: Callable[..., list[Explanation] | ModelResponse],
    yaml_name: str,
) -> Callable[..., list[Explanation] | ModelResponse]:
    _, pipeline, _, _, _ = create_pipeline_from_config(PWD / yaml_name)
    return partial(fn, pipeline=pipeline)


def get_predict_base() -> Callable[[list[ModelRequest]], ModelResponse]:
    return cast(Callable[[list[ModelRequest]], ModelResponse], _provider(predict, "serve-base-model.yaml"))


def get_predict_tuned() -> Callable[[list[ModelRequest]], ModelResponse]:
    return cast(Callable[[list[ModelRequest]], ModelResponse], _provider(predict, "serve-tuned-model.yaml"))


def get_explain_base() -> Callable[[list[ModelRequest]], list[Explanation]]:
    return cast(Callable[[list[ModelRequest]], list[Explanation]], _provider(explain, "serve-base-model.yaml"))


def get_explain_tuned() -> Callable[[list[ModelRequest]], list[Explanation]]:
    return cast(Callable[[list[ModelRequest]], list[Explanation]], _provider(explain, "serve-tuned-model.yaml"))
