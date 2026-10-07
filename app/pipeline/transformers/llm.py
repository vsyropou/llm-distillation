import json
from typing import Any, ClassVar, Literal

import jsonschema
from jinja2 import Environment, Template, TemplateError
from pydantic import Field, field_validator, model_validator

from app.llms.factory import build_client
from app.llms.schemas import ChatCompletionMessage, LLMConfig
from app.pipeline.transformers.base import Transformer
from app.schemas import Document
from app.templates import Prompts


class LLMTransformer(Transformer):
    """
    Transformer that uses an LLM to transform the document via a prompt.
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

    target: Literal["source", "metadata"] = Field(
        "source",
        description="Where to store the output: 'source' replaces document source, 'metadata' stores in metadata",
    )
    output_key: str | None = Field(
        None,
        description="The metadata key to use for storing the output when target is 'metadata'. If result is not an"
        " object and this value is empty, defaults to 'llm_output'.",
    )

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
        self._client = build_client(self.model)
        return self

    def transform(self, document: Document) -> list[Document]:
        """
        Transform the document using an LLM with the specified prompt.

        :param document: The document to transform.
        :return: A list containing the transformed document.
        """

        # Prepare chat completion
        messages = []
        if self.system_template:
            messages.append(
                ChatCompletionMessage(role="system", content=Template(self.system_template).render(document))
            )
        assert self.user_template is not None
        messages.append(ChatCompletionMessage(role="user", content=Template(self.user_template).render(document)))

        # Build model parameters, excluding None values
        model_params: dict[str, Any] = {}
        for par in ["response_format", "temperature", "top_p", "timeout", "logprobs", "top_logprobs"]:
            if (value := getattr(self, par)) is not None:
                model_params[par] = value

        model_output, logprobs = self._client.completion(messages, **model_params)
        result = model_output[0] if model_output else ""

        # Parse JSON response if response_format is specified
        if self.response_format and result:
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                # Keep original result if JSON parsing fails
                pass

        metadata = document.metadata.copy()

        if self.target == "source":
            # Output replaces document source
            source = result
        else:  # target == "metadata"
            # Output goes to metadata
            source = document.source

            # If output_key is missing/empty and result is a dict, merge the dicts
            if (not self.output_key) and isinstance(result, dict):
                # Merge result dict into metadata, preferring result values in case of conflicts
                metadata.update(result)
            else:
                # Use output_key or default to "llm_output"
                metadata_key = self.output_key if self.output_key else "llm_output"
                metadata[metadata_key] = result
            if logprobs:
                metadata["logprobs"] = logprobs

        return [Document(source=source, metadata=metadata)]
