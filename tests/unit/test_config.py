"""Unit tests for MaintiDoc configuration."""

from __future__ import annotations

from maintidoc.config import Profile, Settings, get_settings


def test_default_dev_profile():
    settings = Settings(maintidoc_profile=Profile.DEV)
    assert settings.maintidoc_profile == Profile.DEV
    assert settings.effective_max_model_calls == 2
    assert settings.effective_query_timeout == 120
    assert "postgresql+psycopg2://" in settings.postgres_dsn
    assert "postgresql+asyncpg://" in settings.postgres_async_dsn


def test_target_profile():
    settings = Settings(maintidoc_profile=Profile.TARGET)
    assert settings.maintidoc_profile == Profile.TARGET
    assert settings.effective_max_model_calls == 6
    assert settings.effective_query_timeout == 60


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
