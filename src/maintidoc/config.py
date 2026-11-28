"""MaintiDoc configuration management via pydantic-settings.

Loads settings from environment variables and .env file.
Supports dual profiles: 'dev' (laptop) and 'target' (GPU server).
"""

from __future__ import annotations

from enum import StrEnum
from functools import cached_property

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Profile(StrEnum):
    """Deployment profile."""

    DEV = "dev"
    TARGET = "target"


class Settings(BaseSettings):
    """MaintiDoc application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Profile ---
    maintidoc_profile: Profile = Profile.DEV

    # --- PostgreSQL ---
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "maintidoc"
    postgres_password: str = "changeme_pg"
    postgres_db: str = "maintidoc"

    # --- Qdrant ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # --- MinIO ---
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "maintidoc"
    minio_secret_key: str = "changeme_minio"
    minio_secure: bool = False

    # --- MLflow ---
    mlflow_tracking_uri: str = "http://localhost:5000"

    # --- Ollama ---
    # Base URL is shared across profiles; model name is profile-specific.
    ollama_base_url: str = "http://localhost:11434"
    # Production LLM model name served by Ollama for the TARGET profile.
    # Override with e.g. OLLAMA_MODEL=llama3.1:70b in the production environment.
    ollama_model: str = "llama3.2"

    # --- Security Secrets ---
    secret_key: str = "changeme_secret_key"
    approval_secret_key: str = "changeme_approval_key"
    internal_service_secret: str = "changeme_internal_secret"

    # --- Budget Limits (optional overrides) ---
    max_model_calls: int | None = None
    query_timeout_seconds: int | None = None

    # ---- Derived Properties ----

    @cached_property
    def postgres_dsn(self) -> str:
        """Synchronous PostgreSQL DSN (psycopg2).

        Uses ``URL.create`` to safely percent-encode credentials that
        may contain reserved URI characters (``@``, ``/``, ``:``, etc.).
        """
        return URL.create(
            drivername="postgresql+psycopg2",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)

    @cached_property
    def postgres_async_dsn(self) -> str:
        """Asynchronous PostgreSQL DSN (asyncpg).

        Uses ``URL.create`` to safely percent-encode credentials.
        """
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)

    @cached_property
    def effective_max_model_calls(self) -> int:
        """Max LLM calls per query, resolved from override or profile default."""
        if self.max_model_calls is not None:
            return self.max_model_calls
        return 2 if self.maintidoc_profile == Profile.DEV else 6

    @cached_property
    def effective_query_timeout(self) -> int:
        """Query timeout in seconds, resolved from override or profile default."""
        if self.query_timeout_seconds is not None:
            return self.query_timeout_seconds
        return 120 if self.maintidoc_profile == Profile.DEV else 60


def get_settings() -> Settings:
    """Create and return a Settings instance. Not cached — call once at startup."""
    return Settings()
