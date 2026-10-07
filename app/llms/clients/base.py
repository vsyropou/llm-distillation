from abc import ABCMeta, abstractmethod
from typing import Any

from app.llms.schemas import ChatCompletionMessage


class BaseLLMModel(metaclass=ABCMeta):
    """
    Base class for all different methods that convert text to embeddings.
    """

    @abstractmethod
    def completion(
        self, messages: list[ChatCompletionMessage], **kwargs: Any
    ) -> tuple[list[str | None], list[Any] | None]:
        """
        Chat completion.

        :param messages: The list of messages to pass to the LLM.
        :return: (content list, logprobs) tuple.
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """
        Returns a user-friendly name of the model.
        :return: The name of the model.
        """
        pass
