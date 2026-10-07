from typing import Any
from urllib.parse import urljoin

import httpx

from app.llms.clients.base import BaseLLMModel
from app.llms.schemas import ChatCompletionMessage


class OpenAICompatibleModel(BaseLLMModel):
    """HTTP client for OpenAI-compatible chat-completion endpoints (e.g. llama.cpp server)."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: str | None = None,
        timeout: int = 60,
        headers: dict[str, str] | None = None,
        chat_completions_path: str | None = "/v1/chat/completions",
        completion_url: str | None = None,
    ):
        """Set endpoints, headers, and timeout; at least one of base_url/completion_url is required."""
        self._api_key = api_key
        self._base_url = base_url.rstrip("/") if base_url else None
        self._chat_completions_path = chat_completions_path
        self._completion_url = completion_url
        self._model_name = model_name
        self._timeout = timeout

        # Validate that at least one URL configuration is provided
        if not base_url and not completion_url:
            raise ValueError("Either base_url must be provided, or completion_url must be specified")

        self._headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        if headers:
            self._headers.update(headers)

    def completion(
        self, messages: list[ChatCompletionMessage], **kwargs: Any
    ) -> tuple[list[str | None], list[Any] | None]:
        """
        Chat completion.

        :param messages: The list of messages to pass to the LLM.
        :return: (content list, logprobs) tuple.
        """
        # `timeout` is an HTTP-level kwarg, not a model parameter — don't send it in the payload
        timeout = kwargs.pop("timeout", self._timeout)

        # build messages
        payload = {
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "model": self._model_name,
            **kwargs,
        }

        with httpx.Client(timeout=timeout) as client:
            if self._completion_url:
                completion_url = self._completion_url
            elif self._base_url and self._chat_completions_path:
                completion_url = urljoin(self._base_url, self._chat_completions_path)
            elif self._base_url:
                completion_url = self._base_url
            else:
                raise ValueError("Either completion_url or base_url must be provided")

            response = client.post(completion_url, json=payload, headers=self._headers)

            response.raise_for_status()
            data = response.json()

            if "logprobs" in kwargs:
                logprobs = [choice.get("logprobs", {}).get("content") for choice in data.get("choices")]
            else:
                logprobs = None

            content = [choice.get("message", {}).get("content") for choice in data.get("choices")]

            return content, logprobs

    @property
    def model_name(self) -> str:
        """
        Returns a user-friendly name of the model.
        :return: The name of the model.
        """
        return self._model_name
