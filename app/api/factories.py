from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from logging import getLogger

from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import Depends, FastAPI, status
from opentelemetry.sdk.trace import TracerProvider
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse

from app import __version__
from app.api.dependencies import require_bearer
from app.api.middlewares.events import KafkaMiddleware, LazyProducer
from app.api.middlewares.metrics import PrometheusMiddleware, metrics
from app.checks import router as checks_router
from app.config import AppConfig
from app.models import router
from app.tracing import instrument_fastapi

logger = getLogger(__name__)


def app_factory(config: AppConfig, producer: LazyProducer, tracer_provider: TracerProvider | None = None) -> FastAPI:
    """Build the FastAPI app: routers, middlewares (OTel, Kafka, Prometheus, correlation-id), and exception handler."""
    logger.info("Starting FastAPI setup")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:  # noqa: ARG001
        """Start the Kafka producer on boot; stop it and shut down the tracer on shutdown."""
        # kafka audit log producer
        await producer.init_producer()

        yield

        await producer.stop()
        if tracer_provider is not None:
            tracer_provider.shutdown()

    myapp = FastAPI(
        title=config.app_name,
        description="App endpoints",
        version=__version__,
        docs_url="/app/docs",
        redoc_url="/app/redoc",
        contact={
            "name": "Vasilis Syropoulos",
            "email": "vsyropou5@gmail.com",
        },
        debug=config.debug,
        lifespan=lifespan,
    )

    # Composable endpoints
    myapp.include_router(
        router.router_base,
        prefix="/api/v1/base",
        dependencies=[Depends(require_bearer)],
    )

    myapp.include_router(
        router.router_tuned,
        prefix="/api/v1/tuned",
        dependencies=[Depends(require_bearer)],
    )

    # Liveness/readiness probes (root-mounted so k8s probes can hit them directly)
    myapp.include_router(checks_router.build_router(producer, config.model))

    # ======================= #
    # Extra Endpoints
    # ======================= #
    # Metrics endpoint
    myapp.add_route("/metrics", metrics)

    # Default endpoints required for system
    if config.docs_enabled:

        @myapp.get("/", status_code=200, include_in_schema=False)
        async def docs_redirect() -> RedirectResponse:
            """Redirect / to the redoc page."""
            return RedirectResponse(url="/app/redoc")

    # Middlewares
    # OTel instrumentation must be installed before any other middleware so the
    # current request span is active while inner middleware (Prometheus exemplars,
    # Kafka audit) runs.
    if tracer_provider is not None:
        instrument_fastapi(myapp)

    if config.audit_log_enabled:
        logger.info("Enabling Kafka Audit logging")
        myapp.add_middleware(
            KafkaMiddleware,
            producer=producer,
            request_topic=config.kafka.topic_requests,
            response_topic=config.kafka.topic_responses,
            include_request_body=config.kafka.include_request_body,
            include_response_body=config.kafka.include_response_body,
            include_paths=[r"/api/.*"],
            max_retries=config.kafka.max_retries,
            retry_delay=config.kafka.retry_delay,
        )
    else:
        logger.warning("Kafka Audit logging is disabled")

    myapp.add_middleware(PrometheusMiddleware, app_name=config.app_name)

    # Correlation ID Middleware must always be last
    myapp.add_middleware(CorrelationIdMiddleware, header_name="x-request-id", validator=None)

    # Custom exception handlers
    @myapp.exception_handler(Exception)
    async def generic_exception_handler(request: Request, err: Exception) -> JSONResponse:
        """Return a 500 JSONResponse with the error message and API version."""
        base_error_message = f"Error processing the {request.method} to {request.url}: {err}"
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"message": base_error_message, "api_version": __version__},
        )

    return myapp
