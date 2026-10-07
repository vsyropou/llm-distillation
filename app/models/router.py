from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.models.dependencies import get_explain_base, get_explain_tuned, get_predict_base, get_predict_tuned
from app.schemas import Explanation, ModelRequest, ModelResponse

router_base = APIRouter(tags=["base"])


@router_base.post("/predict")
async def predict(
    requests: list[ModelRequest],
    predict_fn: Annotated[Callable[[list[ModelRequest]], ModelResponse], Depends(get_predict_base)],
) -> ModelResponse:
    """Score statements with the base model pipeline."""
    try:
        return predict_fn(requests)
    except Exception:
        raise HTTPException(status_code=500, detail="Unknown server error")


@router_base.post("/explain")
async def explain(
    requests: list[ModelRequest],
    explain_fn: Annotated[Callable[[list[ModelRequest]], list[Explanation]], Depends(get_explain_base)],
) -> list[Explanation]:
    """Return feature-swap explanations for the base model."""
    return explain_fn(requests)
    try:
        return explain_fn(requests)

    except Exception:
        raise HTTPException(status_code=500, detail="Unknown server error")


router_tuned = APIRouter(tags=["tuned"])


@router_tuned.post("/predict")
async def predict_tuned(
    requests: list[ModelRequest],
    predict_fn: Annotated[Callable[[list[ModelRequest]], ModelResponse], Depends(get_predict_tuned)],
) -> ModelResponse:
    """Score statements with the tuned model pipeline."""
    try:
        return predict_fn(requests)
    except Exception:
        raise HTTPException(status_code=500, detail="Unknown server error")


@router_tuned.post("/explain")
async def explain_tuned(
    requests: list[ModelRequest],
    explain_fn: Annotated[Callable[[list[ModelRequest]], list[Explanation]], Depends(get_explain_tuned)],
) -> list[Explanation]:
    """Return feature-swap explanations for the tuned model."""
    try:
        return explain_fn(requests)
    except Exception:
        raise HTTPException(status_code=500, detail="Unknown server error")
