from fastapi import FastAPI
from httpx import AsyncClient

from app.config import AppConfig

URL = "/api/v1/base/predict"


class TestRequireBearer:
    async def test_auth_disabled_passes_without_header(
        self, test_config: AppConfig, test_app: FastAPI, test_client: AsyncClient
    ) -> None:
        ## GIVEN: cfg with no api_token (auth disabled), predict stubbed
        test_config.api_token = None

        ## WHEN: POST a protected route with no Authorization header
        response = await test_client.post(URL, json=[])

        ## THEN: 200
        assert response.status_code == 200

    async def test_missing_credentials_returns_401(self, test_config: AppConfig, test_client: AsyncClient) -> None:
        ## GIVEN: cfg with an api_token set
        test_config.api_token = "secret123"

        ## WHEN: POST a protected route with no Authorization header
        response = await test_client.post(URL, json=[])

        ## THEN: 401
        assert response.status_code == 401
        assert response.json() == {"detail": "Missing bearer token"}

    async def test_wrong_token_returns_401(self, test_config: AppConfig, test_client: AsyncClient) -> None:
        ## GIVEN: cfg with an api_token set
        test_config.api_token = "secret123"

        ## WHEN: POST a protected route with a wrong bearer token
        response = await test_client.post(URL, json=[], headers={"Authorization": "Bearer wrong"})

        ## THEN: 401
        assert response.status_code == 401
        assert response.json() == {"detail": "Invalid bearer token"}

    async def test_correct_token_returns_200(
        self, test_config: AppConfig, test_app: FastAPI, test_client: AsyncClient
    ) -> None:
        ## GIVEN: cfg with an api_token set, predict stubbed
        test_config.api_token = "secret123"

        ## WHEN: POST a protected route with the correct bearer token
        response = await test_client.post(URL, json=[], headers={"Authorization": "Bearer secret123"})

        ## THEN: 200
        assert response.status_code == 200
