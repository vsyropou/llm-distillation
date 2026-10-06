import os
from logging import getLogger

from app.llms.schemas import EnvVar
from app.pipeline.transformers.clients.base import SearchClient, SearchClientConfig
from app.pipeline.transformers.clients.search import BraveClient

logger = getLogger(__name__)


def build_search_client(config: SearchClientConfig) -> SearchClient:
    """Build a search client from a config."""
    logger.info("Initializing search client")

    if config.provider == "brave":
        api_key = config.api_key
        if isinstance(api_key, EnvVar):
            api_key = os.environ.get(api_key.envvar)
        return BraveClient(api_key=api_key or "", url=config.url)
    raise ValueError(f"Unsupported search provider: {config.provider}")
