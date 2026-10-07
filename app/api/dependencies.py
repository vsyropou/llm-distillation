import hmac
import pathlib
from logging import getLogger

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import AppConfig, get_environment_config

log = getLogger(__name__)
PWD = pathlib.Path(__file__).parent

_bearer_scheme = HTTPBearer(auto_error=False)


def get_config() -> AppConfig:
    """Resolve the AppConfig for the current ENVIRONMENT."""
    return get_environment_config()


async def require_bearer(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    cfg: AppConfig = Depends(get_config),
) -> None:
    """Validate the bearer token against cfg.api_token (no-op when unset); raises 401 otherwise."""
    if cfg.api_token is None:
        return  # auth disabled
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    if not hmac.compare_digest(credentials.credentials.encode(), cfg.api_token.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid bearer token")
