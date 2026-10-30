from typing import Literal

from jinja2 import Template, TemplateError
from pydantic import Field, model_validator

from app.config import get_environment_config
from app.schemas import CustomModel


class SearchClientConfig(CustomModel):
    """Pydantic config for the Brave search provider; api_key/url may embed Jinja templates."""

    provider: Literal["brave"] = "brave"
    api_key: str | None = Field(None, description="Search API key.")
    url: str = Field("https://api.search.brave.com/res/v1/llm/context", description="Brave grounding endpoint.")
    timeout: float = Field(30.0, description="HTTP timeout (seconds) for the search call.")

    @model_validator(mode="after")
    def render_templates(self) -> "SearchClientConfig":
        """Jinja-render api_key/url using the environment search config as context."""
        cnf = get_environment_config().search
        context = cnf.model_dump(exclude_none=True)

        for field in ("api_key", "url"):
            value = getattr(self, field)
            if isinstance(value, str) and "{{" in value:
                try:
                    rendered = Template(value).render(**context)
                except TemplateError as e:
                    raise ValueError(f"Invalid Jinja template in {field}: {e}")
                setattr(self, field, rendered)
        return self
