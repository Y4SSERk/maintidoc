"""Shared pytest fixtures for MaintiDoc tests.

Provides Docker service clients for integration tests.
"""

from __future__ import annotations

import os

import pytest

# Tests must not depend on the developer's .env profile (which may be "target" and would
# pull real models / Ollama into "unit" tests). Real env vars override the .env file.
# Smoke tests opt back into the configured runtime via MAINTIDOC_SMOKE_USE_ENV=1.
if os.environ.get("MAINTIDOC_SMOKE_USE_ENV") != "1":
    os.environ["MAINTIDOC_PROFILE"] = "dev"
    # Tests never write to the real stores: they get a throwaway database, prefixed Qdrant
    # collections and their own bucket, all removed at the end of the session
    # (tests/integration/conftest.py).
    os.environ["POSTGRES_DB"] = os.environ.get("MAINTIDOC_TEST_POSTGRES_DB", "maintidoc_test")
    os.environ["QDRANT_COLLECTION_PREFIX"] = "test_"
    os.environ["MINIO_BUCKET"] = "maintidoc-test"
# Fail fast instead of minutes of HTTP retries when MLflow is intentionally unreachable.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")


@pytest.fixture(scope="session")
def settings():
    """Provide MaintiDoc Settings loaded from the environment / .env."""
    from maintidoc.config import get_settings

    return get_settings()


@pytest.fixture(scope="session")
def pg_engine(settings):
    """Create a synchronous SQLAlchemy engine for PostgreSQL."""
    from sqlalchemy import create_engine

    engine = create_engine(settings.postgres_dsn, echo=False)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def qdrant_client(settings):
    """Create a Qdrant client."""
    from qdrant_client import QdrantClient

    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key or None,
        https=False,
    )
    yield client
    client.close()


@pytest.fixture(scope="session")
def minio_client(settings):
    """Create a MinIO client."""
    from minio import Minio

    client = Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )
    return client


@pytest.fixture(autouse=True)
def clean_mlflow_runs():
    """Ensure no dangling MLflow runs leak across tests."""
    try:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run()
    except Exception:
        pass
    yield
    try:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run()
    except Exception:
        pass
