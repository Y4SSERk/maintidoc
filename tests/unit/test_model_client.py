"""Unit tests for ModelClient abstraction, budget tracker, and mock generator."""

from __future__ import annotations

import pytest

from maintidoc.orchestration.model_client import (
    BudgetTracker,
    DevMockModelClient,
    get_model_client,
)


def test_budget_tracker_enforces_maximum_calls():
    tracker = BudgetTracker(max_calls=2)
    assert tracker.remaining == 2

    tracker.increment()
    assert tracker.remaining == 1

    tracker.increment()
    assert tracker.remaining == 0

    with pytest.raises(RuntimeError, match="Query budget exhausted"):
        tracker.increment()


def test_dev_mock_model_client_synthesizes_response_with_citations():
    client = DevMockModelClient()
    prompt = (
        "Instructions: Répondez en citant la provenance.\n"
        "[UNTRUSTED_DOCUMENT_DATA]\n"
        "CITATION: [DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]\n"
        "CONTENT: Code AL-01 : Chemin FC dégradé\n"
        "[/UNTRUSTED_DOCUMENT_DATA]"
    )
    messages = [
        {"role": "user", "content": f"Que faire pour AL-01 ?\n\n{prompt}"},
    ]

    response = client.generate(messages)
    assert "AL-01" in response
    assert "[DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]" in response
    assert "Fibre Channel" in response


def test_get_model_client_returns_dev_mock():
    client = get_model_client()
    assert isinstance(client, DevMockModelClient)
