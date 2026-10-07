from fastapi import APIRouter, Response

from app import __version__
from app.api.middlewares.events import LazyProducer
from app.checks import checks
from app.checks.checks import AggregateResponse, HealthResponse
from app.config import ModelConfig


def build_router(producer: LazyProducer, model_config: ModelConfig | None = None) -> APIRouter:
    """
    Build the liveness/readiness router, closing over the given producer.

    :param producer: the LazyProducer used by the readiness checks.
    :param model_config: ModelConfig (defaults to ModelConfig()) used for the ollama readiness check.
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
        """Readiness probe: aggregate kafka and model checks; 200 if all ok else 503."""
        result = checks.aggregate(
            await checks.kafka_ready(producer),
            await checks.model_ready(
                resolved_model.base_url or "",
                resolved_model.model or "",
            ),
        )
        response.status_code = 200 if result.ok else 503
        return result

    return router
