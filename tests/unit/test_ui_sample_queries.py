"""Focused UI tests for recommended sample queries interaction in MaintiDoc."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from maintidoc.config import Profile
from maintidoc.ui.app import DEFAULT_SAMPLE_QUERY, SAMPLE_QUERIES

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "maintidoc" / "ui" / "app.py"


def _build_mock_orchestrator() -> MagicMock:
    mock_orchestrator = MagicMock()
    mock_orchestrator.run.return_value = {
        "is_blocked": False,
        "final_response": "Mocked technical response.",
        "citation_report": None,
        "retrieved_evidence": [],
    }
    return mock_orchestrator


def _build_mock_settings() -> MagicMock:
    """Build a mock Settings object whose profile is DEV.

    Setting profile to Profile.DEV ensures that:
    - get_embedding_service() returns FastDevEmbeddingService (no model loading)
    - get_model_client() returns DevMockModelClient (no Ollama connectivity check)
    Without this, mock_settings.maintidoc_profile.value returns a MagicMock which
    != "dev", triggering real BGE-M3 / Ollama initialisation and hanging the test.
    """
    mock_settings = MagicMock()
    mock_settings.maintidoc_profile = Profile.DEV
    mock_settings.mlflow_tracking_uri = "http://localhost:5000"
    return mock_settings


def test_sample_query_buttons_replace_input_and_remain_editable() -> None:
    """Clicking each sample query button replaces the text input, which remains editable."""
    mock_postgres = MagicMock()
    mock_postgres.get_active_revision.return_value = {
        "document_id": "SAN-MAN-001",
        "revision": "1.1",
        "status": "ACTIVE",
        "id": "410a4548-111a-40b0-abaa-377d3eceb0e2",
        "activated_at": "2026-11-26T00:00:00Z",
    }
    mock_qdrant = MagicMock()
    mock_qdrant.TEXT_COLLECTION = "text_chunks"
    mock_qdrant.VISUAL_COLLECTION = "visual_elements"
    mock_qdrant.count_revision_points.return_value = 0

    mock_minio = MagicMock()
    mock_minio.BUCKET_DOCUMENTS = "maintidoc-documents"
    mock_minio.client.bucket_exists.return_value = True

    mock_orchestrator = _build_mock_orchestrator()
    mock_settings = _build_mock_settings()

    mock_resp = MagicMock()
    mock_resp.status = 200

    # Patch at the *source* module paths: AppTest executes app.py via exec() in a fresh
    # __main__ namespace, so the script re-imports names from their origin modules.
    # Patching the origin module attributes ensures the script sees the mocks.
    # mock_settings.maintidoc_profile = Profile.DEV prevents BGE-M3 / Ollama init.
    with (
        patch("maintidoc.config.get_settings", return_value=mock_settings),
        patch("maintidoc.storage.postgres.PostgresStorageAdapter", return_value=mock_postgres),
        patch("maintidoc.storage.qdrant.QdrantStorageAdapter", return_value=mock_qdrant),
        patch("maintidoc.storage.minio.MinIOStorageAdapter", return_value=mock_minio),
        patch("maintidoc.security.approval.ApprovalManager", return_value=MagicMock()),
        patch("maintidoc.security.auth.AuthService", return_value=MagicMock()),
        patch("maintidoc.mcp.server.MaintenanceMCPService", return_value=MagicMock()),
        patch("maintidoc.orchestration.graph.WorkflowOrchestrator", return_value=mock_orchestrator),
        patch(
            "maintidoc.application.build_services",
            return_value=MagicMock(
                postgres=mock_postgres,
                qdrant=mock_qdrant,
                minio=mock_minio,
                orchestrator=mock_orchestrator,
                settings=mock_settings,
            ),
        ),
        patch("urllib.request.urlopen", return_value=mock_resp),
    ):
        from uuid import uuid4

        from maintidoc.security.auth import Principal

        at = AppTest.from_file(str(APP_PATH))
        # Logged-in technician (login itself is exercised by the auth unit tests).
        at.session_state["principal"] = Principal(
            user_id=uuid4(),
            username="tech-01",
            role="technician",
            access_groups=["default", "technicians"],
            equipment_permissions={"SAN-LAB-2000": ["read", "ticket_create"]},
        )
        at.run()
        assert not at.exception
        assert at.text_input(key="user_query_input").value == DEFAULT_SAMPLE_QUERY

        # Click each recommended sample query button and verify replacement (not append)
        for label, expected_query in SAMPLE_QUERIES[1:]:
            at.button(key=f"sample_query_{label}").click().run()
            assert not at.exception
            assert at.text_input(key="user_query_input").value == expected_query

        # Click the first button back and verify it replaces the previous value
        first_label, first_query = SAMPLE_QUERIES[0]
        at.button(key=f"sample_query_{first_label}").click().run()
        assert not at.exception
        assert at.text_input(key="user_query_input").value == first_query

        # Verify the input remains editable and Submit uses the edited value
        edited_query = "Custom inquiry about B03 module"
        at.text_input(key="user_query_input").set_value(edited_query).run()
        assert at.text_input(key="user_query_input").value == edited_query

        submit_btn = next(b for b in at.button if b.label == "Submit")
        submit_btn.click().run()
        assert not at.exception
        mock_orchestrator.run.assert_called_once()
        assert mock_orchestrator.run.call_args.kwargs["query"] == edited_query
