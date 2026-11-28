"""Targeted tests for visual asset loading, retrieval quality, answer grounding, and citation status."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID, uuid4

from maintidoc.domain.models import ElementType, MatchType, RetrievedElement
from maintidoc.orchestration.graph import WorkflowOrchestrator
from maintidoc.orchestration.model_client import DevMockModelClient
from maintidoc.retrieval.citation import CitationVerifier
from maintidoc.retrieval.fusion import reciprocal_rank_fusion
from maintidoc.retrieval.reranker import FastDevRerankerService
from maintidoc.ui.app import load_visual_asset_bytes


def _rows(rows: list[dict]) -> list[dict]:
    """DB rows as returned by PostgresStorageAdapter.get_elements_by_ids (with doc/revision)."""
    return [{"document_id": "SAN-MAN-001", "revision": "1.1", **r} for r in rows]


def _make_el(
    element_id: str,
    content_text: str,
    *,
    score: float = 0.5,
    match_type: MatchType = MatchType.FTS,
    element_type: ElementType = ElementType.TEXT_PARA,
    page_number: int = 2,
    content_hash: str | None = None,
    minio_asset_key: str | None = None,
) -> RetrievedElement:
    return RetrievedElement(
        element_id=element_id,
        revision_id=UUID("410a4548-111a-40b0-abaa-377d3eceb0e2"),
        document_id="SAN-MAN-001",
        page_number=page_number,
        content_text=content_text,
        element_type=element_type,
        score=score,
        match_type=match_type,
        content_hash_sha256=content_hash or f"hash-{element_id}",
        minio_asset_key=minio_asset_key,
    )


def test_load_visual_asset_bytes_resolves_and_handles_missing_assets() -> None:
    """load_visual_asset_bytes uses MinIOStorageAdapter.object_exists + download_bytes."""
    minio_ok = MagicMock()
    minio_ok.object_exists.return_value = True
    minio_ok.download_bytes.return_value = b"png-bytes"
    data, err = load_visual_asset_bytes(minio_ok, "figures/SAN-MAN-001/1.1/FIG-04.png")
    assert data == b"png-bytes"
    assert err is None
    minio_ok.download_bytes.assert_called_once_with("figures/SAN-MAN-001/1.1/FIG-04.png")

    minio_missing = MagicMock()
    minio_missing.object_exists.return_value = False
    data_m, err_m = load_visual_asset_bytes(minio_missing, "figures/SAN-MAN-001/1.1/FIG-99.png")
    assert data_m is None
    assert err_m is not None and "missing from MinIO" in err_m
    minio_missing.download_bytes.assert_not_called()


def test_rrf_deduplicates_identical_hashes_and_drops_empty_noise() -> None:
    """RRF skips empty non-visual chunks and deduplicates identical content hashes."""
    c1 = _make_el("P02-TXT-01", "Procedure PROC-SAN-01 for AL-01", content_hash="same-hash")
    c2 = _make_el("P02-TXT-02", "Procedure PROC-SAN-01 for AL-01", content_hash="same-hash")
    empty_noise = _make_el("P01-EMPTY", "   ", content_hash="empty-hash")
    fused = reciprocal_rank_fusion([[c1, empty_noise], [c2]], weights=[1.0, 1.0])
    assert [el.element_id for el in fused] == ["P02-TXT-01"]


def test_fast_dev_reranker_ranks_relevant_technical_passage_above_stopword_noise() -> None:
    """Stopword filtering and normalized RRF scores rank relevant technical content first."""
    noise = _make_el(
        "P01-NOISE",
        "What are the steps for this and that in the manual",
        score=0.02,
    )
    relevant = _make_el(
        "P05-TAB01-R01",
        "Alert AL-01 indicates Fibre Channel link degradation on port FC-SW01.",
        score=0.03,
        element_type=ElementType.TABLE_ROW,
        page_number=5,
    )
    reranker = FastDevRerankerService()
    ranked = reranker.rerank(
        query="What are the steps for AL-01?",
        candidates=[noise, relevant],
        top_k=2,
    )
    assert ranked[0].element_id == "P05-TAB01-R01"


def test_retrieval_node_requests_five_excerpts_for_completeness() -> None:
    """WorkflowOrchestrator._retrieval_node requests top_k_rerank=5 for excerpt completeness."""
    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = []
    orch = WorkflowOrchestrator(
        retrieval_service=retrieval,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=MagicMock(),
    )
    orch._retrieval_node({"query": "AL-01", "access_groups": ["technicians"]})
    assert retrieval.search_hybrid.call_args.kwargs["top_k_rerank"] == 5


def test_dev_mock_model_client_insufficient_evidence_and_grounded_response() -> None:
    """DevMockModelClient never invents procedures when evidence is missing and grounds in evidence."""
    client = DevMockModelClient()

    no_ev_resp = client.generate(
        messages=[{"role": "user", "content": "How to replace flux capacitor?"}],
        system_prompt="[UNTRUSTED_DOCUMENT_DATA]\nNo evidence retrieved.\n[/UNTRUSTED_DOCUMENT_DATA]",
    )
    assert "Insufficient evidence" in no_ev_resp
    assert "Fibre Channel" not in no_ev_resp

    grounded_resp = client.generate(
        messages=[{"role": "user", "content": "What is AL-02?"}],
        system_prompt=(
            "[UNTRUSTED_DOCUMENT_DATA]\n"
            "=== EVIDENCE #1 ===\n"
            "CITATION: [DOC: SAN-MAN-001 REV: 1.1 PAGE: 6 ELEM: P06-TAB01-R02]\n"
            "ELEMENT_ID: P06-TAB01-R02\n"
            "DOCUMENT: SAN-MAN-001 (Revision 1.1)\n"
            "PAGE: 6\n"
            "TYPE: table_row\n"
            "CONTENT:\n"
            "Code AL-02: Redundant PSU-B fan speed threshold exceeded.\n"
            "[/UNTRUSTED_DOCUMENT_DATA]"
        ),
    )
    assert "PSU-B fan speed threshold exceeded" in grounded_resp
    assert "[DOC: SAN-MAN-001 REV: 1.1 PAGE: 6 ELEM: P06-TAB01-R02]" in grounded_resp


def test_citation_verifier_distinguishes_no_citations_vs_verified_vs_ungrounded() -> None:
    """CitationReport distinguishes no_citations, citations_verified, and ungrounded_claims."""
    mock_pg = MagicMock()
    mock_pg.get_active_revision.return_value = {"id": uuid4(), "revision": "1.1"}
    verifier = CitationVerifier(postgres=mock_pg)
    mock_pg.get_elements_by_ids = MagicMock(
        return_value=_rows(
            [
                {
                    "element_id": "P05-TAB01-R01",
                    "page_number": 5,
                    "content_text": "AL-01: FC link down.",
                    "structured_data": {},
                }
            ]
        )
    )
    mock_pg.get_active_revisions.return_value = {
        uuid4(): {"document_id": "SAN-MAN-001", "revision": "1.1"}
    }

    rep_none = verifier.verify_citations("No citations in this answer.")
    assert rep_none.verification_status == "no_citations"
    assert rep_none.has_citations is False
    assert rep_none.claims_grounded is False

    rep_ok = verifier.verify_citations(
        "Alert AL-01 detected [DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]."
    )
    assert rep_ok.verification_status == "citations_verified"
    assert rep_ok.has_citations is True
    assert rep_ok.claims_grounded is True

    rep_bad_claim = verifier.verify_citations(
        "Alert AL-99 detected [DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]."
    )
    assert rep_bad_claim.verification_status == "ungrounded_claims"
    assert rep_bad_claim.claims_grounded is False
