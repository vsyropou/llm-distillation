import os
import pathlib
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PWD = pathlib.Path(__file__).parent


class SentryConfig(BaseSettings):
    """Grouped Sentry settings (DSN and profiling options)."""

    dsn: str | None = None
    profile_session_sample_rate: float | None = None
    profile_lifecycle: Literal["manual", "trace"] = "manual"


class OtelConfig(BaseSettings):
    """OpenTelemetry tracing settings."""

    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = True
    endpoint: str | None = None
    sample_rate: float = 1.0


class SearchConfig(BaseSettings):
    """Search provider settings (e.g. Brave) used for grounding retrieval."""

    model_config = SettingsConfigDict(extra="ignore")

    provider: Literal["brave"] = "brave"
    api_key: str | None = None


class ModelConfig(BaseSettings):
    """Paths/endpoints for the base, tuned, and teacher LLMs."""

    model_config = SettingsConfigDict(extra="ignore")

    model: str | None = "/models/live/base/Qwen/Qwen2.5-0.5B-Instruct/adapter.gguf"
    base_url: str | None = "http://localhost:11434/v1"
    api_key: str | None = "test_key"

    tuned_model: str | None = "/models/live/tuned/Qwen/Qwen2.5-0.5B-Instruct/adapter.gguf"
    tuned_base_url: str | None = "http://localhost:8081/v1"

    teacher_model: str | None = "/models/live/base/Qwen/Qwen2.5-1.5B-Instruct/adapter.gguf"
    teacher_base_url: str | None = "http://localhost:11434/v1"
    teacher_api_key: str | None = "test_key"


class KafkaConfig(BaseSettings):
    """Kafka audit-log topics, SASL connection, and producer settings."""

    model_config = SettingsConfigDict(extra="ignore")

    sasl_enabled: bool = False
    sasl_username: str | None = "user"
    sasl_password: str | None = "password"
    brokers: str = "localhost:9092"
    ca_cert: str | None = None
    topic_requests: str = "domain.subdomain.app.requests"
    topic_responses: str = "domain.subdomain.app.responses"
    include_request_body: bool = True
    include_response_body: bool = True
    max_retries: int = 2
    retry_delay: float = 0.1


class AppConfig(BaseSettings):
    """Root application settings; nested sections loaded from env/`.env`."""

    model_config = SettingsConfigDict(
        env_file=PWD / ".." / ".env",
        env_ignore_empty=True,
        extra="ignore",
        env_nested_delimiter="_",
        env_nested_max_split=1,
    )

    environment: Literal["local", "test", "development", "staging", "production"] = "local"

    app_name: str = "app"
    debug: bool = False

    # Logging
    log_config: Literal["logging.json", "logging.prod.json"] = "logging.json"

    # Documentation
    docs_enabled: bool = False

    # Audit log
    audit_log_enabled: bool = True

    # Security
    api_token: str | None = "api-key"

    # Sentry
    sentry: SentryConfig = SentryConfig()

    # OpenTelemetry
    otel: OtelConfig = OtelConfig()

    # Model
    model: ModelConfig = ModelConfig()

    # Search (Brave grounding)
    search: SearchConfig = SearchConfig()

    # Kafka
    kafka: KafkaConfig = KafkaConfig()

    # Audit log (kept in AppConfig; KafkaConfig.kafka holds connection + producers)


class LocalConfig(AppConfig):
    """Local/test configuration (debug on, docs enabled)."""

    debug: bool = True
    docs_enabled: bool = True


class LiveConfig(AppConfig):
    """Production configuration."""

    debug: bool = False
    log_config: Literal["logging.json", "logging.prod.json"] = "logging.prod.json"
    docs_enabled: bool = False
    kafka: KafkaConfig = KafkaConfig(sasl_enabled=True)


CONFIGS = {
    "local": LocalConfig(),
    "test": LocalConfig(),
    "live": LiveConfig(),
}


def get_environment_config(environment: str | None = None) -> AppConfig:
    """Pick the config object for `environment` (or the `ENVIRONMENT` env var, default local)."""
    _env = environment if environment else os.environ.get("ENVIRONMENT", "local")
    return CONFIGS[_env]
