from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Liveness payload: just the API version."""

    api_version: str


class CheckResult(BaseModel):
    """Single dependency check outcome with optional failure detail."""

    name: str
    ok: bool
    detail: str | None = None


class AggregateResponse(BaseModel):
    """Readiness payload: overall ok plus per-dependency CheckResults."""

    ok: bool
    checks: list[CheckResult]
