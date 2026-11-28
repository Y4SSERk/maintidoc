"""Integration tests for ingestion integrity, atomic tickets, and authentication (real Docker DB)."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import text

from maintidoc.ingestion.pipeline import DocumentIngestionPipeline
from maintidoc.mcp.server import MaintenanceMCPService
from maintidoc.security.approval import ApprovalManager
from maintidoc.security.auth import AuthError, AuthService
from maintidoc.storage.postgres import PostgresStorageAdapter, RevisionConflictError
from maintidoc.storage.qdrant import QdrantStorageAdapter

pytestmark = pytest.mark.integration

PDF = Path("docs/source/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")
TECH_ID = uuid.UUID("a0000000-0000-0000-0000-000000000001")
EQ = "SAN-LAB-2000"


def test_active_revision_cannot_be_overwritten_with_different_content(settings, tmp_path) -> None:
    pg = PostgresStorageAdapter(settings)
    active = pg.get_active_revision("SAN-MAN-001")
    assert active is not None

    altered = tmp_path / "altered.pdf"
    shutil.copy(PDF, altered)
    with altered.open("ab") as f:
        f.write(b"\n% different bytes, same label\n")

    with pytest.raises(RevisionConflictError):
        DocumentIngestionPipeline(settings=settings).ingest(
            altered, document_id="SAN-MAN-001", revision=active["revision"]
        )

    after = pg.get_active_revision("SAN-MAN-001")
    assert after is not None
    assert after["id"] == active["id"] and after["status"] == "active"
    assert pg.count_elements_by_revision(after["id"]) > 100


def test_failed_ingestion_leaves_no_orphan_vectors_or_rows(settings) -> None:
    pipeline = DocumentIngestionPipeline(settings=settings)
    pg = PostgresStorageAdapter(settings)
    qdrant = QdrantStorageAdapter(settings)
    label = f"orphan-test-{uuid.uuid4().hex[:6]}"

    with (
        patch.object(pg, "activate_revision", side_effect=RuntimeError("boom")),
        patch.object(pipeline, "postgres", pg),
        pytest.raises(RuntimeError, match="boom"),
    ):
        pipeline.ingest(PDF, document_id="SAN-MAN-001", revision=label)

    with pg.engine.connect() as conn:
        rev_id, status = conn.execute(
            text(
                "SELECT id, status FROM document_revisions "
                "WHERE document_id = 'SAN-MAN-001' AND revision = :r"
            ),
            {"r": label},
        ).one()
    assert status == "failed"
    assert pg.count_elements_by_revision(rev_id) == 0
    assert qdrant.count_revision_points(QdrantStorageAdapter.TEXT_COLLECTION, rev_id) == 0
    assert qdrant.count_revision_points(QdrantStorageAdapter.VISUAL_COLLECTION, rev_id) == 0


def _unique_ticket() -> tuple[str, str]:
    tag = uuid.uuid4().hex[:8]
    return f"Test atomique {tag}", f"Description de test {tag}"


def test_ticket_creation_is_atomic_single_use_and_idempotent(settings) -> None:
    approvals = ApprovalManager(settings)
    svc = MaintenanceMCPService(settings, approval_manager=approvals)
    title, desc = _unique_ticket()

    appr_id, token = approvals.create_approval_request(TECH_ID, EQ, "create_ticket", title, desc)
    # The raw token is never stored.
    with svc.engine.connect() as conn:
        stored = conn.execute(
            text("SELECT hmac_signature FROM approvals WHERE id = :i"), {"i": appr_id}
        ).scalar_one()
    assert token not in stored

    # Tampered content is rejected and does NOT consume the approval.
    bad = svc.create_ticket(EQ, title, desc + " (modifié)", token, appr_id, TECH_ID)
    assert bad["status_code"] == "rejected"

    created = svc.create_ticket(EQ, title, desc, token, appr_id, TECH_ID)
    assert created["status_code"] == "created"

    # Replay of the same approval: idempotent duplicate, no second ticket.
    replay = svc.create_ticket(EQ, title, desc, token, appr_id, TECH_ID)
    assert replay["status_code"] == "already_exists"

    with svc.engine.begin() as conn:
        n = conn.execute(
            text("SELECT COUNT(*) FROM tickets WHERE title = :t"), {"t": title}
        ).scalar_one()
        assert n == 1
        # Once closed, the same issue may be reported again with a new approval.
        conn.execute(text("UPDATE tickets SET status = 'closed' WHERE title = :t"), {"t": title})
    appr2, token2 = approvals.create_approval_request(TECH_ID, EQ, "create_ticket", title, desc)
    assert svc.create_ticket(EQ, title, desc, token2, appr2, TECH_ID)["status_code"] == "created"


def test_login_session_and_permissions(settings) -> None:
    auth = AuthService(settings)
    username = f"it-{uuid.uuid4().hex[:8]}"
    with auth.engine.begin() as conn:
        uid = conn.execute(
            text(
                "INSERT INTO users (username, full_name, password_hash, role) "
                "VALUES (:u, 'Integration Test', 'x', 'technician') RETURNING id"
            ),
            {"u": username},
        ).scalar_one()
        conn.execute(
            text(
                "INSERT INTO user_equipment_access (user_id, equipment_id, role, permissions) "
                "VALUES (:u, :e, 'technician', ARRAY['read'])"
            ),
            {"u": uid, "e": EQ},
        )
    try:
        with pytest.raises(AuthError):
            auth.login(username, "no-password-set-yet")
        auth.set_password(username, "integration-pass-123")
        token, principal = auth.login(username, "integration-pass-123")
        assert principal.access_groups == ["default", "technicians"]
        assert principal.can(EQ, "read") and not principal.can(EQ, "ticket_create")

        with auth.engine.connect() as conn:
            stored = conn.execute(
                text("SELECT session_token_hash FROM sessions WHERE user_id = :u"), {"u": uid}
            ).scalar_one()
        assert stored == hashlib.sha256(token.encode()).hexdigest()

        assert auth.authenticate(token).user_id == principal.user_id
        auth.logout(token)
        with pytest.raises(AuthError):
            auth.authenticate(token)
    finally:
        with auth.engine.begin() as conn:
            conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": uid})
