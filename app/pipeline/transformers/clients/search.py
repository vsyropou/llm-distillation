from typing import Any, cast

import httpx

from app.pipeline.transformers.clients.base import SearchClient


class BraveClient(SearchClient):
    """Client for the Brave Search grounding API."""

    def __init__(self, api_key: str, url: str, timeout: int = 30):
        """Store credentials, endpoint and timeout for the Brave client."""
        self._api_key = api_key
        self._url = url
        self._timeout = timeout

    def llm_context(self, query: str, max_urls: int = 3, max_tokens: int = 2000, **kwargs: Any) -> dict[str, Any]:
        """Call the Brave grounding endpoint and return its JSON payload."""
        params = {
            "q": query,
            "maximum_number_of_urls": max_urls,
            "maximum_number_of_tokens": max_tokens,
            "context_threshold_mode": "strict",
            **kwargs,
        }

        headers = {"X-Subscription-Token": self._api_key, "Accept": "application/json"}
        with httpx.Client(timeout=self._timeout) as client:
            response = client.get(self._url, params=params, headers=headers)
            response.raise_for_status()
            return cast(dict[str, Any], response.json())
