"""Unit tests for MaintiDoc UI supervision health checks.

Validates that check_services_health() handles:
- All services healthy (PostgreSQL, Qdrant, MinIO, MLflow)
- PostgreSQL failure isolation
- Qdrant failure isolation (using get_collections API)
- MinIO failure isolation (using list_buckets API)
- MLflow failure isolation
- Independent failure handling (one service failure does not block others)
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from maintidoc.ui.app import check_services_health


def _build_mock_services(
    *,
    postgres_ok: bool = True,
    qdrant_ok: bool = True,
    minio_ok: bool = True,
    mlflow_ok: bool = True,
) -> dict[str, Any]:
    """Helper to build mock services dictionary for UI health check tests."""
    mock_postgres = MagicMock()
    if postgres_ok:
        mock_postgres.get_active_revision.return_value = {"revision": "1.1"}
    else:
        mock_postgres.get_active_revision.side_effect = RuntimeError(
            "PostgreSQL connection refused"
        )

    mock_qdrant = MagicMock()
    if qdrant_ok:
        mock_qdrant.client.get_collections.return_value = ["text_chunks", "visual_elements"]
    else:
        mock_qdrant.client.get_collections.side_effect = ConnectionError("Qdrant unavailable")

    mock_minio = MagicMock()
    mock_minio.BUCKET_DOCUMENTS = "maintidoc-documents"
    if minio_ok:
        mock_minio.client.list_buckets.return_value = [MagicMock(name="maintidoc-documents")]
        mock_minio.client.bucket_exists.return_value = True
    else:
        mock_minio.client.list_buckets.side_effect = ConnectionError("MinIO connection failed")

    mock_settings = MagicMock()
    mock_settings.mlflow_tracking_uri = "http://localhost:5000"

    return {
        "postgres": mock_postgres,
        "qdrant": mock_qdrant,
        "minio": mock_minio,
        "settings": mock_settings,
    }


def test_check_services_health_all_healthy() -> None:
    """All 4 services should report True when operational."""
    services = _build_mock_services()

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_urlopen.return_value = mock_resp
        health = check_services_health(services)

    assert health == {
        "postgres": True,
        "qdrant": True,
        "minio": True,
        "mlflow": True,
    }


def test_check_services_health_postgres_failure_isolated() -> None:
    """PostgreSQL failure should only mark postgres as False and not affect others."""
    services = _build_mock_services(postgres_ok=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_urlopen.return_value = mock_resp
        health = check_services_health(services)

    assert health["postgres"] is False
    assert health["qdrant"] is True
    assert health["minio"] is True
    assert health["mlflow"] is True


def test_check_services_health_qdrant_failure_isolated() -> None:
    """Qdrant failure should only mark qdrant as False and not affect others."""
    services = _build_mock_services(qdrant_ok=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_urlopen.return_value = mock_resp
        health = check_services_health(services)

    assert health["postgres"] is True
    assert health["qdrant"] is False
    assert health["minio"] is True
    assert health["mlflow"] is True


def test_check_services_health_minio_failure_isolated() -> None:
    """MinIO failure should only mark minio as False and not affect others."""
    services = _build_mock_services(minio_ok=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_urlopen.return_value = mock_resp
        health = check_services_health(services)

    assert health["postgres"] is True
    assert health["qdrant"] is True
    assert health["minio"] is False
    assert health["mlflow"] is True


def test_check_services_health_mlflow_failure_isolated() -> None:
    """MLflow failure should only mark mlflow as False and not affect others."""
    services = _build_mock_services()

    with patch("urllib.request.urlopen", side_effect=OSError("MLflow connection timed out")):
        health = check_services_health(services)

    assert health["postgres"] is True
    assert health["qdrant"] is True
    assert health["minio"] is True
    assert health["mlflow"] is False


def test_check_services_health_all_down_independent() -> None:
    """When all services fail, each failure is recorded without raising uncaught exceptions."""
    services = _build_mock_services(
        postgres_ok=False,
        qdrant_ok=False,
        minio_ok=False,
        mlflow_ok=False,
    )

    with patch("urllib.request.urlopen", side_effect=OSError("Down")):
        health = check_services_health(services)

    assert health == {
        "postgres": False,
        "qdrant": False,
        "minio": False,
        "mlflow": False,
    }
