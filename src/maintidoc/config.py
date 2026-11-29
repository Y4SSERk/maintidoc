"""MaintiDoc configuration management via pydantic-settings.

Loads settings from environment variables and .env file.
Supports dual profiles: 'dev' (laptop) and 'target' (GPU server).
"""

from __future__ import annotations

from enum import StrEnum
from functools import cached_property

from pydantic import Field, model_validator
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
    # 127.0.0.1, not "localhost": services listen on IPv4 loopback only, and resolving
    # "localhost" to IPv6 ::1 first costs ~2 s per new connection on Windows.
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_user: str = "maintidoc"
    postgres_password: str = Field(default="changeme_pg", repr=False)
    postgres_db: str = "maintidoc"

    # --- Qdrant ---
    qdrant_host: str = "127.0.0.1"
    qdrant_port: int = 6333
    qdrant_api_key: str = Field(default="changeme_qdrant", repr=False)
    # Prefix for collection names; the test suite uses "test_" so it never touches real vectors.
    qdrant_collection_prefix: str = ""

    # --- MinIO ---
    minio_endpoint: str = "127.0.0.1:9000"
    minio_access_key: str = "maintidoc"
    minio_secret_key: str = Field(default="changeme_minio", repr=False)
    minio_secure: bool = False
    minio_bucket: str = "maintidoc-documents"

    # --- MLflow ---
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"

    # --- Ollama ---
    # Base URL is shared across profiles; model name is profile-specific.
    ollama_base_url: str = "http://localhost:11434"
    # Production LLM model name served by Ollama for the TARGET profile.
    # Override with e.g. OLLAMA_MODEL=llama3.1:70b in the production environment.
    ollama_model: str = "llama3.2"

    # --- TARGET models (override to trade quality for RAM/latency; compare with `evaluate`) ---
    text_embedding_model: str = "BAAI/bge-m3"
    visual_embedding_model: str = "jinaai/jina-clip-v2"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Fine-tuned reranker checkpoint (`maintidoc finetune-reranker`); used when the directory
    # exists, otherwise the pretrained `reranker_model` is loaded.
    finetuned_reranker_path: str = "models/reranker-finetuned"

    # --- OCR of scanned pages (Tesseract + these language packs; see README) ---
    ocr_languages: str = "fra+eng"

    # --- Security Secrets ---
    approval_secret_key: str = Field(default="changeme_approval_key", repr=False)
    # Lifetime of API session tokens (hours).
    session_ttl_hours: int = 12
    # Bearer token for /metrics; when empty, /metrics is served to loopback clients only.
    metrics_token: str = Field(default="", repr=False)
    # Queries processed concurrently per API process; more are rejected with 503.
    max_concurrent_queries: int = 4
    login_max_failures: int = 5
    login_lockout_minutes: int = 15

    # --- Retention (uv run maintidoc purge) ---
    audit_retention_days: int = 365
    superseded_revisions_kept: int = 1

    # --- Telemetry ---
    log_level: str = "INFO"
    log_json: bool = False

    # --- Budget Limits (optional overrides) ---
    max_model_calls: int | None = None
    query_timeout_seconds: int | None = None

    @model_validator(mode="after")
    def _reject_default_secrets_in_target(self) -> Settings:
        """Refuse to start the TARGET profile with placeholder or weak secrets."""
        if self.maintidoc_profile != Profile.TARGET:
            return self
        weak = [
            name
            for name in (
                "postgres_password",
                "minio_secret_key",
                "approval_secret_key",
                "qdrant_api_key",
            )
            if str(getattr(self, name)).startswith("changeme")
        ]
        if len(self.approval_secret_key) < 32 and "approval_secret_key" not in weak:
            weak.append("approval_secret_key (min 32 chars)")
        if weak:
            raise ValueError(
                "TARGET profile refuses default/weak secrets: "
                + ", ".join(weak)
                + '. Generate with: python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
        return self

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
        # TARGET on CPU measured ~80 s per model call (llama3.2:3b), up to 2 calls per query.
        return 120 if self.maintidoc_profile == Profile.DEV else 240


def get_settings() -> Settings:
    """Create and return a Settings instance. Not cached — call once at startup."""
    return Settings()
