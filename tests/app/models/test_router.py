import pytest
from httpx import AsyncClient

from app.schemas import Features


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/base/predict",
        "/api/v1/tuned/predict",
        "/api/v1/base/explain",
        "/api/v1/tuned/explain",
    ],
)
async def test_unknown_server_error_returns_500(error_client: AsyncClient, path: str) -> None:
    ## GIVEN: a valid request body
    body = [{"statement": "The sky is blue.", "features": Features().model_dump()}]

    ## WHEN: endpoint is hit and the pipeline raises
    response = await error_client.post(path, json=body)

    ## THEN: 500 with generic detail is returned
    assert response.status_code == 500
    assert response.json()["detail"] == "Unknown server error"
