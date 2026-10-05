from typing import Literal

from jinja2 import Template, TemplateError
from pydantic import BaseModel, Field, model_validator

from app.config import ModelConfig
from app.schemas import CustomModel


class EnvVar(BaseModel):
    envvar: str = Field(description="The name of the environment variable to use")


class OpenAIConfig(CustomModel):
    provider: Literal["openai"] = "openai"
    model: str = Field(description="The name of the model")
    api_key: str | EnvVar | None = Field(None, description="The API key to use on each request.")
    base_url: str | None = Field(None, description="URL to use for overriding OpenAI default URL.")

    @model_validator(mode="after")
    def render_templates(self) -> "OpenAICompatibleConfig":
        context = ModelConfig().model_dump(exclude_none=True)
        for field in ("model", "base_url", "api_key"):
            value = getattr(self, field)
            if isinstance(value, str) and "{{" in value:
                try:
                    rendered = Template(value).render(**context)
                except TemplateError as e:
                    raise ValueError(f"Invalid Jinja template in {field}: {e}")
                setattr(self, field, rendered)
        return self


class OpenAICompatibleConfig(CustomModel):
    provider: Literal["openai-compatible"] = "openai-compatible"
    model: str = Field(description="The name of the model")
    api_key: str | EnvVar | None = Field(None, description="The API key to use on each request.")
    base_url: str | None = Field(None, description="Base URL for the OpenAI-compatible API.")
    completion_url: str | None = Field(None, description="URL to use for chat completion.")
    chat_completions_path: str | None = Field("/v1/chat/completions", description="Path for chat completions endpoint.")
    timeout: int = Field(60, description="Request timeout in seconds.")

    @model_validator(mode="after")
    def validate_url_configuration(self) -> "OpenAICompatibleConfig":
        """Validate that at least one URL configuration is provided"""
        if not self.base_url and not self.completion_url:
            raise ValueError("Either base_url must be provided, or completion_url must be specified")

        return self

    @model_validator(mode="after")
    def render_templates(self) -> "OpenAICompatibleConfig":
        context = ModelConfig().model_dump(exclude_none=True)
        for field in ("model", "base_url", "api_key"):
            value = getattr(self, field)
            if isinstance(value, str) and "{{" in value:
                try:
                    rendered = Template(value).render(**context)
                except TemplateError as e:
                    raise ValueError(f"Invalid Jinja template in {field}: {e}")
                setattr(self, field, rendered)
        return self


LLMConfig = OpenAIConfig | OpenAICompatibleConfig


class ChatCompletionMessage(CustomModel):
    role: Literal["user", "system", "assistant", "developer", "function", "tool"]
    content: str = Field(description="The message's content")  # TODO: add support for other types of content
