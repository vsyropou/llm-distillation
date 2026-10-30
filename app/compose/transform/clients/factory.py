import os
from logging import getLogger

from app.compose.transform.clients.base import SearchClient, SearchClientConfig
from app.compose.transform.clients.search import BraveClient
from app.llms.schemas import EnvVar

logger = getLogger(__name__)


def build_search_client(config: SearchClientConfig) -> SearchClient:
    """Build a search client from a config."""
    logger.info("Initializing search client")

    if config.provider == "brave":
        api_key = config.api_key
        if isinstance(api_key, EnvVar):
            api_key = os.environ.get(api_key.envvar)
        return BraveClient(api_key=api_key or "", url=config.url, timeout=int(config.timeout))
    raise ValueError(f"Unsupported search provider: {config.provider}")
