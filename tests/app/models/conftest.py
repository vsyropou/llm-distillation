from collections.abc import AsyncGenerator, Callable
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_config
from app.api.main import app_factory
from app.config import get_environment_config
from app.models.dependencies import get_explain_base, get_explain_tuned, get_predict_base, get_predict_tuned
from app.schemas import Features, Labels, ModelRequest


@pytest.fixture
def make_verdict() -> Callable[..., dict[str, Any]]:
    def _make(token: str = "true", logprob: float = -0.1, top: list[str] | None = None) -> dict[str, Any]:
        top_logprobs = [
            {"token": t, "logprob": -0.1, "rank": i + 1} for i, t in enumerate(top or [token, "false", "incorrect"])
        ]
        return {
            "verdict": token.lower() in ("true", "correct", "yes", "positive", "1"),
            "logprobs": [[{"token": token, "logprob": logprob, "top_logprobs": top_logprobs}]],
        }

    return _make


@pytest.fixture
def make_request() -> Callable[[Labels | None], ModelRequest]:
    def _make(label: Labels | None = None) -> ModelRequest:
        features = Features(speaker_name="Jane Doe", speaker_job="Senator", speaker_state="CA")
        return ModelRequest(statement="The sky is blue.", features=features, label=label)

    return _make


def boom(_requests):
    raise RuntimeError("boom")


@pytest.fixture
def error_app() -> AsyncGenerator[FastAPI]:
    config = get_environment_config("test")
    config.api_token = None

    app = app_factory(config)
    app.dependency_overrides[get_config] = lambda: config
    for getter in (get_predict_base, get_predict_tuned, get_explain_base, get_explain_tuned):
        app.dependency_overrides[getter] = lambda: boom
    try:
        yield app
    finally:
        app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def error_client(error_app: FastAPI) -> AsyncGenerator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=error_app), base_url="http://test") as client:
        yield client
