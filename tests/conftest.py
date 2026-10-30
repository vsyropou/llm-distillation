from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_config
from app.api.main import app_factory
from app.config import AppConfig, get_environment_config
from app.models.dependencies import get_predict_base
from app.schemas import ModelRequest, ModelResponse


@pytest.fixture
def test_config() -> AppConfig:
    config = get_environment_config("test")
    config.api_token = None
    return config


def test_predict(_requests: list[ModelRequest]) -> ModelResponse:
    return ModelResponse(scores=[])


@pytest_asyncio.fixture
async def test_app(test_config: AppConfig) -> AsyncGenerator[FastAPI]:
    app = app_factory(test_config)
    app.dependency_overrides[get_config] = lambda: test_config
    app.dependency_overrides[get_predict_base] = lambda: test_predict
    try:
        async with app.router.lifespan_context(app):
            yield app
    finally:
        app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def test_client(test_app: FastAPI) -> AsyncGenerator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        yield client
