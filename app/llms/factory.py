import os
from logging import getLogger

from app.llms.clients.openai_compatible import OpenAICompatibleModel
from app.llms.schemas import EnvVar, LLMConfig

logger = getLogger(__name__)


def build_client(config: LLMConfig) -> OpenAICompatibleModel:
    """Build an OpenAI-compatible LLM client."""
    logger.info("Initializing LLM client")
    api_key = config.api_key
    if isinstance(api_key, EnvVar):
        api_key = os.environ.get(api_key.envvar)
    return OpenAICompatibleModel(
        api_key=api_key or "",
        model_name=config.model,
        base_url=config.base_url,
        timeout=config.timeout,
        chat_completions_path=config.chat_completions_path,
        completion_url=config.completion_url,
    )
