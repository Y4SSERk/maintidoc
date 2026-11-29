"""Unit tests for MaintiDoc configuration."""

from __future__ import annotations

from maintidoc.config import Profile, Settings, get_settings


def test_default_dev_profile():
    settings = Settings(maintidoc_profile=Profile.DEV)
    assert settings.maintidoc_profile == Profile.DEV
    assert settings.effective_max_model_calls == 2
    assert settings.effective_query_timeout == 120
    assert "postgresql+psycopg2://" in settings.postgres_dsn


def test_target_profile():
    settings = Settings(  # type: ignore[call-arg]
        maintidoc_profile=Profile.TARGET,
        postgres_password="strong-pg-password",
        minio_secret_key="strong-minio-password",
        qdrant_api_key="strong-qdrant-key",
        approval_secret_key="a" * 40,
        _env_file=None,
    )
    assert settings.maintidoc_profile == Profile.TARGET
    assert settings.effective_max_model_calls == 6
    assert settings.effective_query_timeout == 240


def test_budget_override():
    settings = Settings(
        maintidoc_profile=Profile.DEV,
        max_model_calls=5,
        query_timeout_seconds=45,
    )
    assert settings.effective_max_model_calls == 5
    assert settings.effective_query_timeout == 45


def test_get_settings_factory():
    settings = get_settings()
    assert isinstance(settings, Settings)
