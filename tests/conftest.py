"""Shared pytest fixtures for MaintiDoc tests.

Provides Docker service clients for integration tests.
"""

from __future__ import annotations

import pytest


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

    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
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
