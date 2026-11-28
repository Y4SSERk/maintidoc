"""Regression tests for multi-line bullet citation checks and insufficient-evidence abstention."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID, uuid4

from maintidoc.domain.models import ElementType, MatchType, RetrievedElement
from maintidoc.orchestration.model_client import DevMockModelClient
from maintidoc.retrieval.citation import CitationVerifier
from maintidoc.retrieval.reranker import FastDevRerankerService
from maintidoc.retrieval.service import RetrievalService


def _rows(rows: list[dict]) -> list[dict]:
    """DB rows as returned by PostgresStorageAdapter.get_elements_by_ids (with doc/revision)."""
    return [{"document_id": "SAN-MAN-001", "revision": "1.1", **r} for r in rows]


def _make_el(
    element_id: str,
    content_text: str,
    *,
    match_type: MatchType = MatchType.DENSE_TEXT,
    element_type: ElementType = ElementType.TEXT_PARA,
    page_number: int = 5,
    minio_asset_key: str | None = None,
) -> RetrievedElement:
    return RetrievedElement(
        element_id=element_id,
        revision_id=UUID("410a4548-111a-40b0-abaa-377d3eceb0e2"),
        document_id="SAN-MAN-001",
        page_number=page_number,
        content_text=content_text,
        element_type=element_type,
        score=0.75,
        match_type=match_type,
        content_hash_sha256=f"hash-{element_id}",
        minio_asset_key=minio_asset_key,
    )


def test_citation_verifier_evaluates_markdown_bullets_independently() -> None:
    """Multiple Markdown bullets with distinct citations and codes do not cross-contaminate."""
    mock_pg = MagicMock()
    mock_pg.get_active_revision.return_value = {"id": uuid4(), "revision": "1.1"}
    verifier = CitationVerifier(postgres=mock_pg)
    mock_pg.get_elements_by_ids = MagicMock(
        return_value=_rows(
            [
                {
                    "element_id": "P05-TAB01-R01",
                    "page_number": 5,
                    "content_text": "Code: AL-01 | Check DIAG-FC-01 and FIG-02.",
                    "structured_data": {},
                },
                {
                    "element_id": "P07-TAB01-R02",
                    "page_number": 7,
                    "content_text": "Ticket: INC-117 | Disk B03 pre-alert.",
                    "structured_data": {},
                },
            ]
        )
    )
    mock_pg.get_active_revisions.return_value = {
        uuid4(): {"document_id": "SAN-MAN-001", "revision": "1.1"}
    }

    grounded_bullets = (
        "**Retrieved Technical Findings:**\n"
        "- **[table_row]** Code AL-01 requires checking DIAG-FC-01 and FIG-02 "
        "[DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]\n"
        "- **[table_row]** Ticket INC-117 documents disk B03 pre-alert "
        "[DOC: SAN-MAN-001 REV: 1.1 PAGE: 7 ELEM: P07-TAB01-R02]"
    )
    report = verifier.verify_citations(grounded_bullets)
    assert report.is_valid is True
    assert report.claims_grounded is True
    assert report.verification_status == "citations_verified"
    assert report.unsupported_claims == []

    # An ungrounded code in bullet 2 is still caught against bullet 2's citation only
    ungrounded_bullets = (
        "**Retrieved Technical Findings:**\n"
        "- **[table_row]** Code AL-01 requires checking DIAG-FC-01 "
        "[DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]\n"
        "- **[table_row]** Alert AL-99 on disk B03 "
        "[DOC: SAN-MAN-001 REV: 1.1 PAGE: 7 ELEM: P07-TAB01-R02]"
    )
    bad_report = verifier.verify_citations(ungrounded_bullets)
    assert bad_report.is_valid is False
    assert bad_report.verification_status == "ungrounded_claims"
    assert len(bad_report.unsupported_claims) == 1
    assert bad_report.unsupported_claims[0]["code"] == "AL-99"


def test_search_hybrid_abstains_on_unrelated_dense_only_results() -> None:
    """Unrelated dense nearest neighbors with zero lexical/exact/term overlap return []."""
    pg = MagicMock()
    rev_id = UUID("410a4548-111a-40b0-abaa-377d3eceb0e2")
    pg.get_active_revisions.return_value = {
        rev_id: {"document_id": "SAN-MAN-001", "revision": "1.1", "embedding_profile": "dev"}
    }
    pg.search_lexical.return_value = []
    pg.search_exact_identifiers.return_value = []
    pg.revalidate_elements.side_effect = lambda candidates, *_a, **_k: candidates

    qdrant = MagicMock()
    qdrant.get_collection_embedding_profiles.return_value = set()
    qdrant.search_text.return_value = [
        _make_el("P06-PARA-02", "Standard non-intrusive procedure PROC-SAN-01.", page_number=6)
    ]
    qdrant.search_visual.return_value = []

    embedder = MagicMock()
    embedder.profile_name = "dev"
    embedder.embed_text.return_value = [[0.1] * 1024]
    embedder.embed_text_for_visual.return_value = [[0.1] * 1024]

    svc = RetrievalService(
        postgres=pg,
        qdrant=qdrant,
        embedder=embedder,
        reranker=FastDevRerankerService(),
        citation_verifier=MagicMock(),
    )

    res = svc.search_hybrid(
        query="How do I calibrate a quantum flux capacitor on Mars?",
        access_groups=["technicians"],
        include_visual=True,
    )
    assert res == []


def test_dev_mock_model_client_abstains_when_evidence_is_unrelated() -> None:
    """DevMockModelClient explicitly abstains when retrieved blocks have zero query overlap."""
    client = DevMockModelClient()
    resp = client.generate(
        messages=[{"role": "user", "content": "How do I calibrate a quantum flux capacitor?"}],
        system_prompt=(
            "[UNTRUSTED_DOCUMENT_DATA]\n"
            "=== EVIDENCE #1 ===\n"
            "CITATION: [DOC: SAN-MAN-001 REV: 1.1 PAGE: 6 ELEM: P06-PARA-02]\n"
            "TYPE: text_para\n"
            "CONTENT:\n"
            "Procedure standard non intrusive PROC-SAN-01.\n"
            "[/UNTRUSTED_DOCUMENT_DATA]"
        ),
    )
    assert "Insufficient evidence" in resp
    assert "[DOC: SAN-MAN-001" not in resp
    assert "Standard non intrusive" not in resp


def test_search_hybrid_preserves_image_only_and_combined_queries_without_lexical_overlap() -> None:
    """Image-only and combined text+image queries preserve visual results without lexical overlap."""
    pg = MagicMock()
    rev_id = UUID("410a4548-111a-40b0-abaa-377d3eceb0e2")
    pg.get_active_revisions.return_value = {
        rev_id: {"document_id": "SAN-MAN-001", "revision": "1.1", "embedding_profile": "dev"}
    }
    pg.search_lexical.return_value = []
    pg.search_exact_identifiers.return_value = []
    pg.revalidate_elements.side_effect = lambda candidates, *_a, **_k: candidates

    fig = _make_el(
        "FIG-04",
        "Figure FIG-04: SAN-LAB 2000 diagnostic diagram",
        match_type=MatchType.VISUAL,
        element_type=ElementType.FIGURE,
        minio_asset_key="figures/SAN-MAN-001/1.1/FIG-04.png",
    )
    qdrant = MagicMock()
    qdrant.get_collection_embedding_profiles.return_value = set()
    qdrant.search_text.return_value = [
        _make_el("P03-PARA-01", "Controller B Fibre Channel multipathing overview.", page_number=3)
    ]
    qdrant.search_visual.return_value = [fig]

    embedder = MagicMock()
    embedder.profile_name = "dev"
    embedder.embed_text.return_value = [[0.1] * 1024]
    embedder.embed_text_for_visual.return_value = [[0.1] * 1024]
    embedder.embed_image.return_value = [[0.2] * 1024]

    svc = RetrievalService(
        postgres=pg,
        qdrant=qdrant,
        embedder=embedder,
        reranker=FastDevRerankerService(),
        citation_verifier=MagicMock(),
    )

    img_only = svc.search_hybrid(
        query="",
        access_groups=["technicians"],
        query_images=[b"fake-png-bytes"],
    )
    assert [el.element_id for el in img_only] == ["FIG-04"]

    combined = svc.search_hybrid(
        query="Check Controller B wiring",
        access_groups=["technicians"],
        include_visual=True,
        query_images=[b"fake-png-bytes"],
    )
    ids = {el.element_id for el in combined}
    assert "FIG-04" in ids
    assert "P03-PARA-01" in ids
