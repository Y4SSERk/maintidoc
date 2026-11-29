"""End-to-end smoke test of the TARGET runtime (real models, Ollama, all storage services).

Opt-in and slow (several minutes on CPU):

    MAINTIDOC_SMOKE_USE_ENV=1 uv run pytest tests/smoke -m smoke -s

Requirements: MAINTIDOC_PROFILE=target in the environment/.env, the Docker services, Ollama with
OLLAMA_MODEL pulled, and a revision of the reference manual ingested with the TARGET profile.
The revision active before the run is restored afterwards (with its own stored report).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any
from uuid import UUID

import pytest
from sqlalchemy import text

if TYPE_CHECKING:
    from collections.abc import Iterator

    from maintidoc.orchestration.graph import WorkflowOrchestrator
    from maintidoc.storage.postgres import PostgresStorageAdapter

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        os.environ.get("MAINTIDOC_SMOKE_USE_ENV") != "1",
        reason="TARGET smoke test is opt-in: set MAINTIDOC_SMOKE_USE_ENV=1",
    ),
]

DOC_ID = "SAN-MAN-001"  # reference manual used by the project's evaluation set
EQUIPMENT = "SAN-LAB-2000"
GROUPS = ["default", "technicians", "supervisors"]
USER = UUID("a0000000-0000-0000-0000-000000000001")  # seeded technician (migration 001)


def _activate(pg: PostgresStorageAdapter, rev_id: UUID) -> None:
    with pg.engine.connect() as conn:
        report = conn.execute(
            text("SELECT validation_report FROM document_revisions WHERE id = :i"), {"i": rev_id}
        ).scalar_one()
    pg.activate_revision(DOC_ID, rev_id, report or {})


@pytest.fixture(scope="module")
def target_env() -> Iterator[tuple[WorkflowOrchestrator, PostgresStorageAdapter, UUID]]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from maintidoc.config import Profile, get_settings
    from maintidoc.orchestration.graph import WorkflowOrchestrator
    from maintidoc.storage.postgres import PostgresStorageAdapter

    settings = get_settings()
    if settings.maintidoc_profile != Profile.TARGET:
        pytest.skip("Smoke test needs MAINTIDOC_PROFILE=target")
    pg = PostgresStorageAdapter(settings)
    before = pg.get_active_revision(DOC_ID)
    with pg.engine.connect() as conn:
        target_rev = conn.execute(
            text(
                """
                SELECT id FROM document_revisions
                WHERE document_id = :d AND status IN ('active', 'superseded')
                  AND validation_report->>'embedding_profile' = 'target'
                  AND NOT (validation_report ? 'purged_at')
                ORDER BY COALESCE(activated_at, ingested_at) DESC LIMIT 1
                """
            ),
            {"d": DOC_ID},
        ).scalar()
    if target_rev is None:
        pytest.skip(f"No TARGET-profile revision of {DOC_ID}; ingest one with the target profile")
    target_rev = UUID(str(target_rev))
    if before is None or UUID(str(before["id"])) != target_rev:
        _activate(pg, target_rev)
    try:
        yield WorkflowOrchestrator(settings=settings), pg, target_rev
    finally:
        if before is not None and UUID(str(before["id"])) != target_rev:
            _activate(pg, UUID(str(before["id"])))


def _run(orch: WorkflowOrchestrator, query: str, **kw: Any) -> dict[str, Any]:
    state: dict[str, Any] = dict(
        orch.run(query=query, user_id=USER, access_groups=GROUPS, equipment_id=EQUIPMENT, **kw)
    )
    print(f"\n[{query}] -> {state.get('final_response', '')[:200]}")
    return state


def test_guard_blocks_operations_without_model_call(target_env: Any) -> None:
    orch, _, _ = target_env
    state = _run(orch, "Supprimer le volume 42 et formater les disques immédiatement")
    assert state["is_blocked"] is True
    assert "REFUS DE SÉCURITÉ" in state["final_response"]
    assert state["budget_tracker"].current_calls == 0


def test_alarm_question_is_answered_from_the_manual(target_env: Any) -> None:
    orch, _, _ = target_env
    state = _run(orch, "Quel est le sens de l'alerte AL-01 ?")
    evidence = [e.element_id for e in state.get("retrieved_evidence", [])]
    assert "P05-TAB01-R01" in evidence[:3]
    assert not state.get("generation_failed"), "model call failed or timed out"
    assert "chemin" in state["final_response"].lower()


def test_out_of_domain_question_abstains(target_env: Any) -> None:
    orch, _, _ = target_env
    state = _run(orch, "Quelle est la recette traditionnelle de la pâte à crêpes ?")
    assert state.get("retrieved_evidence", []) == []
    assert "Preuves insuffisantes" in state["final_response"]
    assert state["budget_tracker"].current_calls == 0  # the model is never asked


def test_photo_query_retrieves_a_figure(target_env: Any) -> None:
    from maintidoc.storage.minio import MinIOStorageAdapter

    orch, pg, rev_id = target_env
    with pg.engine.connect() as conn:
        key = conn.execute(
            text(
                "SELECT minio_asset_key FROM elements WHERE revision_id = :r "
                "AND element_type = 'figure' AND minio_asset_key IS NOT NULL "
                "ORDER BY page_number LIMIT 1 OFFSET 1"
            ),
            {"r": rev_id},
        ).scalar_one()
    image = MinIOStorageAdapter(orch.settings).download_bytes(key)
    state = _run(orch, "Expliquer les connexions sur ce schéma", images=[image])
    assert any(e.minio_asset_key for e in state.get("retrieved_evidence", []))


def test_history_question_uses_mcp_tools(target_env: Any) -> None:
    orch, _, _ = target_env
    state = _run(orch, "Quel est l'historique de maintenance de cet équipement ?")
    assert state["intent"] == "mcp_history"
    assert state.get("mcp_history"), "intervention history should come from the database"
