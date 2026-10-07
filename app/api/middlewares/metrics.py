import time

from opentelemetry import trace
from prometheus_client import REGISTRY, Counter, Gauge, Histogram
from prometheus_client.openmetrics.exposition import (
    CONTENT_TYPE_LATEST,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Match
from starlette.status import HTTP_500_INTERNAL_SERVER_ERROR
from starlette.types import ASGIApp, Scope

INFO = Gauge("fastapi_app_info", "FastAPI application information.", ["app_name"])
REQUESTS = Counter(
    "fastapi_requests_total",
    "Total count of requests by method and path.",
    ["method", "path", "app_name"],
)
RESPONSES = Counter(
    "fastapi_responses_total",
    "Total count of responses by method, path and status codes.",
    ["method", "path", "status_code", "app_name"],
)
REQUESTS_PROCESSING_TIME = Histogram(
    "fastapi_requests_duration_seconds",
    "Histogram of requests processing time by path (in seconds)",
    ["method", "path", "app_name"],
)
EXCEPTIONS = Counter(
    "fastapi_exceptions_total",
    "Total count of exceptions raised by path and exception type",
    ["method", "path", "exception_type", "app_name"],
)
REQUESTS_IN_PROGRESS = Gauge(
    "fastapi_requests_in_progress",
    "Gauge of requests by method and path currently being processed",
    ["method", "path", "app_name"],
)


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Record request/response/latency/exception/in-progress metrics, labeled by route template to bound cardinality."""

    def __init__(self, app: ASGIApp, app_name: str = "fastapi-app") -> None:
        """Store app_name label and bump the fastapi_app_info gauge."""
        super().__init__(app)
        self.app_name = app_name
        INFO.labels(app_name=self.app_name).inc()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Collect metrics per request; unhandled (unmatched) paths are passed through unmeasured."""
        method = request.method
        path, is_handled_path = self.get_path(request)

        if not is_handled_path:
            return await call_next(request)

        REQUESTS_IN_PROGRESS.labels(method=method, path=path, app_name=self.app_name).inc()
        REQUESTS.labels(method=method, path=path, app_name=self.app_name).inc()
        before_time = time.perf_counter()
        try:
            response = await call_next(request)
        except BaseException as e:
            status_code = HTTP_500_INTERNAL_SERVER_ERROR
            EXCEPTIONS.labels(
                method=method,
                path=path,
                exception_type=type(e).__name__,
                app_name=self.app_name,
            ).inc()
            raise e from None
        else:
            status_code = response.status_code
            after_time = time.perf_counter()
            # retrieve trace id for exemplar
            span = trace.get_current_span()
            trace_id = trace.format_trace_id(span.get_span_context().trace_id)

            REQUESTS_PROCESSING_TIME.labels(method=method, path=path, app_name=self.app_name).observe(
                after_time - before_time, exemplar={"TraceID": trace_id}
            )
        finally:
            RESPONSES.labels(
                method=method,
                path=path,
                status_code=status_code,
                app_name=self.app_name,
            ).inc()
            REQUESTS_IN_PROGRESS.labels(method=method, path=path, app_name=self.app_name).dec()

        return response

    @staticmethod
    def get_path(request: Request) -> tuple[str, bool]:
        """Resolve the longest matching route template; return raw path with matched=False when nothing matches.

        FastAPI's include_router() registers an '_IncludedRouter' wrapper alongside regular routes; it supports
        matches() but has no 'path' attribute, so we introspect its original_router (inner routes) under a
        prefix-stripped scope. Longest-match keeps nested prefixes resolving to the full template instead of
        raw URLs, which would explode cardinality (one label series per path id).
        """
        scope = request.scope
        template, matched = PrometheusMiddleware._path_from_routes(scope)
        if matched:
            return template, True
        return request.url.path, False

    @staticmethod
    def _path_from_routes(scope: Scope) -> tuple[str, bool]:
        """Match scope against routes (including _IncludedRouter inner routes) and return the longest template."""
        candidates: list[tuple[int, str]] = []
        for route in scope["app"].routes:
            match, _ = route.matches(scope)
            if match != Match.FULL:
                continue
            plain_path = getattr(route, "path", "")
            if plain_path:
                candidates.append((len(plain_path), plain_path))
                continue
            # New-style _IncludedRouter (newer FastAPI).
            original_router = getattr(route, "original_router", None)
            prefix = getattr(getattr(route, "include_context", None), "prefix", "")
            if original_router is None or not prefix.startswith("/"):
                continue
            stripped_scope = {**scope, "path": scope["path"][len(prefix) :]}
            for inner in original_router.routes:
                inner_match, _ = inner.matches(stripped_scope)
                if inner_match != Match.FULL:
                    continue
                inner_path = getattr(inner, "path", "")
                if not inner_path:
                    continue
                candidates.append((len(prefix + inner_path), prefix + inner_path))
        if not candidates:
            return "", False
        return max(candidates)[1], True


def metrics(request: Request) -> Response:  # noqa: ARG001
    """Serve the Prometheus registry in openmetrics exposition format."""
    return Response(generate_latest(REGISTRY), headers={"Content-Type": CONTENT_TYPE_LATEST})  # type: ignore
