from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import __version__
from app.checks.router import build_router
from app.config import ModelConfig


def _client_for() -> TestClient:
    ## Build a minimal FastAPI app mounting just the checks router.
    app = FastAPI()
    app.include_router(build_router())
    return TestClient(app)


class TestHealthzEndpoint:
    def test_returns_api_version(self) -> None:
        ## GIVEN: a checks router
        client = _client_for()

        ## WHEN: GET /healthz
        response = client.get("/healthz")

        ## THEN: 200 and body contains the api_version
        assert response.status_code == 200
        assert response.json() == {"api_version": __version__}


class TestReadyzEndpoint:
    def test_model_ok_returns_200(self) -> None:
        ## GIVEN: the model server lists the configured model
        cfg = ModelConfig(model="m", base_url="http://localhost:1")
        with patch("app.checks.router.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value.raise_for_status = lambda: None
            mock_client.get.return_value.json = lambda: {"data": [{"id": "m"}]}
            mock_client_cls.return_value.__aenter__.return_value = mock_client

            app = FastAPI()
            app.include_router(build_router(cfg))
            client = TestClient(app)

            ## WHEN: GET /readyz
            response = client.get("/readyz")

        ## THEN: 200 and model check ok
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is True
        assert body["checks"] == [{"name": "model", "ok": True, "detail": None}]

    def test_model_unreachable_returns_503(self) -> None:
        ## GIVEN: the model server is down (connection error inside get)
        cfg = ModelConfig(model="m", base_url="http://localhost:1")
        with patch("app.checks.router.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = RuntimeError("connection refused")
            mock_client_cls.return_value.__aenter__.return_value = mock_client

            app = FastAPI()
            app.include_router(build_router(cfg))
            client = TestClient(app)

            ## WHEN: GET /readyz
            response = client.get("/readyz")

        ## THEN: 503 and detail carries the exception message
        assert response.status_code == 503
        body = response.json()
        assert body["ok"] is False
        assert body["checks"][0]["name"] == "model"
        assert "connection refused" in body["checks"][0]["detail"]
