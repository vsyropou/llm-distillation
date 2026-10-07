from collections.abc import AsyncGenerator, Callable
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_config
from app.api.factories import app_factory
from app.api.middlewares.events import LazyProducer
from app.config import get_environment_config
from app.models.dependencies import get_explain_base, get_explain_tuned, get_predict_base, get_predict_tuned
from app.pipeline.base import Pipeline
from app.pipeline.transformers.base import Transformer
from app.schemas import Document, Features, ModelRequest
from app.types import Labels


class _VerdictTransformer(Transformer):
    """Stub LLM: records the doc, emits the pre-configured verdict + logprobs."""

    name = "verdict"

    verdicts: list[dict[str, Any]]

    def transform(self, document: Document) -> list[Document]:
        metadata = self.verdicts.pop(0)
        document.metadata.update(metadata)
        return [document]


@pytest.fixture
def make_pipeline() -> Callable[[list[dict[str, Any]]], Pipeline]:
    def _make(verdicts: list[dict[str, Any]]) -> Pipeline:
        return Pipeline([("verdict", _VerdictTransformer(verdicts=verdicts))])

    return _make


@pytest.fixture
def make_verdict() -> Callable[..., dict[str, Any]]:
    def _make(token: str = "true", logprob: float = -0.1, top: list[str] | None = None) -> dict[str, Any]:
        top_logprobs = [
            {"token": t, "logprob": -0.1, "rank": i + 1} for i, t in enumerate(top or [token, "false", "incorrect"])
        ]
        return {
            "is_true": token.lower() in ("true", "correct", "yes", "positive", "1"),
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
    config.audit_log_enabled = False

    app = app_factory(config, LazyProducer())
    app.dependency_overrides[get_config] = lambda: config
    for getter in (get_predict_base, get_predict_tuned, get_explain_base, get_explain_tuned):
        app.dependency_overrides[getter] = lambda: boom
    try:
        yield app
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
async def error_client(error_app: FastAPI) -> AsyncGenerator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=error_app), base_url="http://test") as client:
        yield client
