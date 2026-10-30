import asyncio
from logging import getLogger

from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import Depends, FastAPI, status
from hypercorn.asyncio import serve
from hypercorn.config import Config as HypercornConfig
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse

from app import __version__
from app.api.dependencies import get_config, require_bearer
from app.checks import router as checks_router
from app.config import AppConfig
from app.models import router

logger = getLogger(__name__)


def api(config: AppConfig) -> FastAPI:
    """Build the FastAPI app: predict/explain routers, probes, and the exception handler."""
    logger.info("Starting FastAPI setup")

    myapp = FastAPI(
        title=config.app_name,
        description="App endpoints",
        version=__version__,
        docs_url="/app/docs",
        redoc_url="/app/redoc",
        contact={
            "name": "Tzeni Botsi",
            "email": "soula.tzantzidou@gmail.com",
        },
        debug=config.debug,
    )

    # endpoint routers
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
    myapp.include_router(checks_router.build_router(config.model))

    # Default endpoints required for system
    if config.docs_enabled:

        @myapp.get("/", status_code=200, include_in_schema=False)
        async def docs_redirect() -> RedirectResponse:
            """Redirect / to the redoc page."""
            return RedirectResponse(url="/app/redoc")

    myapp.add_middleware(CorrelationIdMiddleware, header_name="x-request-id", validator=None)
    myapp.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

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


if __name__ == "__main__":
    # Run using main - useful for attaching debuggers
    cnf_server = HypercornConfig()
    cnf_app = get_config()

    cnf_server.bind = ["0.0.0.0:3000"]
    cnf_server.accesslog = "-"
    asyncio.run(serve(api(cnf_app), cnf_server))  # type: ignore[arg-type]
