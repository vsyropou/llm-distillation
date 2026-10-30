import httpx
from fastapi import APIRouter, Response

from app import __version__
from app.checks.schemas import AggregateResponse, CheckResult, HealthResponse
from app.config import ModelConfig


async def model_ready(base_url: str, model: str, timeout: float = 2.0) -> CheckResult:
    """
    Check whether the model server is reachable and the requested model is available.

    Uses the OpenAI-compatible GET {base_url}/models listing (the same server the
    serving pipeline's LLM client talks to) rather than a completion — generating
    would load the model into memory on every probe.

    :param base_url: OpenAI-compatible base URL, e.g. "http://localhost:11434/v1".
    :param model: model name to look for, e.g. "qwen2.5:0.5b".
    :return: CheckResult indicating whether the model serves the requested model.
    """
    url = f"{base_url.rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            available = {m.get("id") for m in response.json().get("data", [])}
    except Exception as e:
        return CheckResult(name="model", ok=False, detail=str(e))

    if model not in available:
        return CheckResult(name="model", ok=False, detail=f"model '{model}' not available")
    return CheckResult(name="model", ok=True)


def build_router(model_config: ModelConfig | None = None) -> APIRouter:
    """
    Build the liveness/readiness router.

    :param model_config: ModelConfig (defaults to ModelConfig()) used for the model readiness check.
    :return: a configured APIRouter exposing /healthz and /readyz.
    """
    router = APIRouter(tags=["checks"])
    resolved_model = model_config or ModelConfig()

    @router.get("/healthz", status_code=200, response_model=HealthResponse)
    async def health_check() -> HealthResponse:
        """Liveness probe: return the app version."""
        return HealthResponse(api_version=__version__)

    @router.get("/readyz", response_model=AggregateResponse)
    async def readiness_check(response: Response) -> AggregateResponse:
        """Readiness probe: model-server check; 200 if ok else 503."""
        check = await model_ready(
            resolved_model.base_url or "",
            resolved_model.model or "",
        )
        response.status_code = 200 if check.ok else 503
        return AggregateResponse(ok=check.ok, checks=[check])

    return router
