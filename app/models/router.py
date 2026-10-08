import logging
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.models.dependencies import get_explain_base, get_explain_tuned, get_predict_base, get_predict_tuned
from app.schemas import Explanation, ModelRequest, ModelResponse

router_base = APIRouter(tags=["base"])

log = logging.getLogger(__file__)


def safe_call[T](fnc: Callable[[], T]) -> T:
    try:
        return fnc()
    except Exception as e:
        log.error("Unexpected error. This should not happen")
        raise HTTPException(status_code=500, detail=str(e))


@router_base.post("/predict")
async def predict(
    requests: list[ModelRequest],
    predict_fn: Annotated[Callable[[list[ModelRequest]], ModelResponse], Depends(get_predict_base)],
) -> ModelResponse:
    """Score statements with the base model pipeline."""

    return safe_call(lambda: predict_fn(requests))


@router_base.post("/explain")
async def explain(
    requests: list[ModelRequest],
    explain_fn: Annotated[Callable[[list[ModelRequest]], list[Explanation]], Depends(get_explain_base)],
) -> list[Explanation]:
    """Return feature-swap explanations for the base model."""
    return safe_call(lambda: explain_fn(requests))


router_tuned = APIRouter(tags=["tuned"])


@router_tuned.post("/predict")
async def predict_tuned(
    requests: list[ModelRequest],
    predict_fn: Annotated[Callable[[list[ModelRequest]], ModelResponse], Depends(get_predict_tuned)],
) -> ModelResponse:
    """Score statements with the tuned model pipeline."""
    return safe_call(lambda: predict_fn(requests))


@router_tuned.post("/explain")
async def explain_tuned(
    requests: list[ModelRequest],
    explain_fn: Annotated[Callable[[list[ModelRequest]], list[Explanation]], Depends(get_explain_tuned)],
) -> list[Explanation]:
    """Return feature-swap explanations for the tuned model."""
    return safe_call(lambda: explain_fn(requests))
