"""Application layer shared by every front-end (HTTP API, Streamlit UI).

Service wiring and the "ask the assistant" use case live here once, so authorization checks,
audit journaling and metrics cannot diverge between clients.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from maintidoc.config import Settings, get_settings
from maintidoc.mcp.server import MaintenanceMCPService
from maintidoc.observability import METRICS
from maintidoc.orchestration.graph import WorkflowOrchestrator
from maintidoc.security.approval import ApprovalManager
from maintidoc.security.auth import AuthError, AuthService, audit
from maintidoc.storage.minio import MinIOStorageAdapter
from maintidoc.storage.postgres import PostgresStorageAdapter
from maintidoc.storage.qdrant import QdrantStorageAdapter

if TYPE_CHECKING:
    from maintidoc.orchestration.graph import AssistantState
    from maintidoc.security.auth import Principal


@dataclass
class Services:
    settings: Settings
    auth: AuthService
    postgres: PostgresStorageAdapter
    qdrant: QdrantStorageAdapter
    minio: MinIOStorageAdapter
    approvals: ApprovalManager
    mcp: MaintenanceMCPService
    orchestrator: WorkflowOrchestrator


def build_services(settings: Settings | None = None) -> Services:
    """Wire every service once, sharing one PostgreSQL pool."""
    cfg = settings or get_settings()
    postgres = PostgresStorageAdapter(cfg)
    approvals = ApprovalManager(cfg, engine=postgres.engine)
    mcp_svc = MaintenanceMCPService(cfg, engine=postgres.engine, approval_manager=approvals)
    return Services(
        settings=cfg,
        auth=AuthService(cfg, engine=postgres.engine),
        postgres=postgres,
        qdrant=QdrantStorageAdapter(cfg),
        minio=MinIOStorageAdapter(cfg),
        approvals=approvals,
        mcp=mcp_svc,
        orchestrator=WorkflowOrchestrator(cfg, mcp_service=mcp_svc, approval_manager=approvals),
    )


def ask(
    svc: Services,
    user: Principal,
    question: str,
    equipment_id: str = "",
    images: list[bytes] | None = None,
    document_ids: list[str] | None = None,
) -> AssistantState:
    """Run the assistant for an authenticated user, with authorization, metrics and audit.

    Raises AuthError if the user may not read `equipment_id`.
    """
    eq_id = equipment_id.strip().upper()
    if eq_id and not user.can(eq_id, "read"):
        raise AuthError(f"No access to equipment {eq_id}")
    imgs = [i for i in (images or []) if i]

    start = time.perf_counter()
    state = svc.orchestrator.run(
        query=question,
        user_id=user.user_id,
        access_groups=user.access_groups,
        equipment_id=eq_id,
        equipment_permissions=user.equipment_permissions.get(eq_id, []),
        images=imgs,
        document_ids=document_ids or None,
    )
    elapsed = time.perf_counter() - start
    report = state.get("citation_report")
    intent = state.get("intent")
    METRICS.observe_query(str(intent or "blocked"), elapsed, report.is_valid if report else None)

    with svc.postgres.engine.begin() as conn:
        # Minimal journaling: no free text, only a hash of the question for correlation.
        audit(
            conn,
            user.user_id,
            "QUERY",
            "assistant",
            None,
            {
                "intent": intent,
                "blocked": bool(state.get("is_blocked")),
                "question_sha256": hashlib.sha256(question.encode()).hexdigest()[:16],
                "images": len(imgs),
                "evidence": len(state.get("retrieved_evidence", [])),
                "generation_failed": bool(state.get("generation_failed")),
                "duration_ms": round(elapsed * 1000),
            },
        )
    return state
