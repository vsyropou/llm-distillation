import json
from typing import Any, ClassVar

import jsonschema
from jinja2 import Environment, Template, TemplateError
from pydantic import Field, field_validator, model_validator

from app.compose.transform.interface import ITransformer
from app.llms.openai_compatible import OpenAICompatibleModel
from app.llms.schemas import ChatCompletionMessage, LLMConfig
from app.schemas import DataPoint
from app.templates import Prompts


class LLMTransformer(ITransformer):
    """
    Transformer that uses an LLM to transform the document via a prompt.

    Model output is merged into the document's metadata. When the model returns a
    JSON object its keys become metadata keys; otherwise the raw text is stored
    under `llm_output`.
    """

    name: ClassVar[str] = "llm"
    description: ClassVar[str] = "Uses an LLM to transform the document via a prompt."

    model: LLMConfig = Field(description="The model to use for the transformer.")
    model_role: Prompts = Field(description="The model's role , [teacher, student].")
    system_template: str | None = Field(None, description="The system prompt template to use for the model.")
    user_template: str | None = Field(None, description="The user prompt template to use for the model.")
    response_format: dict[str, Any] | None = Field(
        None, description="Optional response format definition for responses."
    )
    temperature: float | None = Field(
        None, description="Temperature to use for generating the response", ge=0.0, le=1.0
    )
    top_p: float | None = Field(None, description="Nucleus sampling value.", ge=0.0, le=1.0)
    timeout: float | None = Field(None, description="Timeout for HTTP requests", gt=0.0)
    logprobs: bool | None = Field(None, description="Return the next token logits")
    top_logprobs: int | None = Field(None, description="Number of next token logits to return")

    @field_validator("response_format")
    @classmethod
    def validate_response_format(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        """Validate response_format contains valid JSON schema if present."""
        if v is None:
            return v

        try:
            # Handle different response_format structures
            schema_to_validate = None

            # OpenAI structured outputs format: {"type": "json_schema", "json_schema": {"schema": {...}}}
            if isinstance(v, dict) and "json_schema" in v:
                json_schema_obj = v["json_schema"]
                if isinstance(json_schema_obj, dict) and "schema" in json_schema_obj:
                    schema_to_validate = json_schema_obj["schema"]

            # Direct schema format: {"schema": {...}}
            elif isinstance(v, dict) and "schema" in v:
                schema_to_validate = v["schema"]

            # Validate the schema if found
            if schema_to_validate is not None:
                jsonschema.Draft7Validator.check_schema(schema_to_validate)

        except (jsonschema.SchemaError, KeyError, TypeError) as e:
            raise ValueError(f"Invalid JSON schema in response_format: {e}")

        return v

    @model_validator(mode="after")
    def setup_and_validate(self) -> "LLMTransformer":
        """Validate and setup after model creation."""

        # Build prompt templates and validate them
        prompts = Prompts[self.model_role].build()

        for role in ["user", "system"]:
            template_text = getattr(self, f"{role}_template")
            if not template_text:
                template_text = getattr(prompts, role)()
                setattr(self, f"{role}_template", template_text)
            try:
                # Test template rendering to catch syntax errors
                Environment().parse(template_text)
            except TemplateError as e:
                raise ValueError(f"Invalid Jinja2 template in prompt template: {e}")

        # Build LLM client
        self._client = OpenAICompatibleModel(
            api_key=self.model.api_key or "",
            model_name=self.model.model,
            base_url=self.model.base_url,
            timeout=self.model.timeout,
            chat_completions_path=self.model.chat_completions_path,
            completion_url=self.model.completion_url,
        )
        return self

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """Run the LLM on the data point given prompt templates."""

        # Prepare chat completion
        messages = []
        if self.system_template:
            messages.append(
                ChatCompletionMessage(role="system", content=Template(self.system_template).render(p.model_dump()))
            )
        assert self.user_template is not None
        messages.append(
            ChatCompletionMessage(role="user", content=Template(self.user_template).render(p.model_dump()))
        )

        # Build model parameters, excluding None values
        model_params: dict[str, Any] = {}
        for par in ["response_format", "temperature", "top_p", "timeout", "logprobs", "top_logprobs"]:
            if (value := getattr(self, par)) is not None:
                model_params[par] = value

        model_output, logprobs = self._client.completion(messages, **model_params)
        result: Any = model_output[0] if model_output else ""

        if self.response_format and isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                pass

        # Merge dict outputs into metadata; wrap scalars/strings under `llm_output`.
        update = result if isinstance(result, dict) else {"llm_output": result}
        if logprobs:
            update["logprobs"] = logprobs

        metadata = p.metadata.model_copy(update=update)
        return [DataPoint(features=p.features, metadata=metadata)]
