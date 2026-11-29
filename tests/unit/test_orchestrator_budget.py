"""Unit tests for per-query BudgetTracker isolation in WorkflowOrchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from maintidoc.config import Profile, Settings
from maintidoc.domain.models import ElementType, MatchType, RetrievedElement
from maintidoc.orchestration.graph import AssistantState, WorkflowOrchestrator
from maintidoc.orchestration.model_client import BudgetTracker

EVIDENCE = RetrievedElement(
    element_id="P05-TAB01-R01",
    revision_id=uuid4(),
    document_id="SAN-MAN-001",
    page_number=5,
    content_text="Code: AL-01 | Chemin FC degrade",
    element_type=ElementType.TABLE_ROW,
    score=1.0,
    match_type=MatchType.HYBRID,
    content_hash_sha256="h",
)


def _build_orchestrator() -> WorkflowOrchestrator:
    """Create a WorkflowOrchestrator with DEV profile (max 2 LLM calls/query) and mocked backends."""
    settings = Settings(maintidoc_profile=Profile.DEV)

    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = [EVIDENCE]
    retrieval.format_context.return_value = "[UNTRUSTED_DOCUMENT_DATA]\n[/UNTRUSTED_DOCUMENT_DATA]"
    retrieval.verify_citations.return_value = None

    model_client = MagicMock()
    model_client.generate.return_value = "Grounded response."

    return WorkflowOrchestrator(
        settings=settings,
        retrieval_service=retrieval,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=model_client,
    )


def test_multiple_sequential_queries_succeed_beyond_dev_limit() -> None:
    """1st, 2nd, and 3rd independent queries all succeed on a cached orchestrator."""
    orch = _build_orchestrator()

    res1 = orch.run(query="Query 1: Alert AL-01")
    res2 = orch.run(query="Query 2: Controller B")
    res3 = orch.run(query="Query 3: Fibre Channel path")

    assert res1["final_response"] == "Grounded response."
    assert res2["final_response"] == "Grounded response."
    assert res3["final_response"] == "Grounded response."


def test_single_query_enforces_two_call_limit() -> None:
    """A single query execution still enforces the 2-call DEV limit and rejects a 3rd call."""
    orch = _build_orchestrator()
    tracker = BudgetTracker(max_calls=orch.settings.effective_max_model_calls)
    assert tracker.max_calls == 2

    state: AssistantState = {
        "query": "Alert AL-01",
        "retrieved_evidence": [EVIDENCE],
        "mcp_history": [],
        "budget_tracker": tracker,
    }

    # Calls 1 and 2 within the same execution succeed
    orch._generation_node(state)
    orch._generation_node(state)
    assert tracker.current_calls == 2
    assert tracker.remaining == 0

    # 3rd LLM call in the same execution is rejected
    with pytest.raises(RuntimeError, match="Query budget exhausted"):
        orch._generation_node(state)


def test_concurrent_executions_do_not_share_or_corrupt_budgets() -> None:
    """Concurrent WorkflowOrchestrator.run() calls get independent budgets and all succeed."""
    orch = _build_orchestrator()

    def run_query(i: int) -> str:
        res = orch.run(query=f"Concurrent query {i}")
        return res["final_response"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run_query, range(12)))

    assert len(results) == 12
    assert all(r == "Grounded response." for r in results)
