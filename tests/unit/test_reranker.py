"""Unit tests for cross-encoder reranking services (FastDev & SentenceTransformer)."""

from __future__ import annotations

from uuid import uuid4

from maintidoc.domain.models import ElementType, MatchType, RetrievedElement
from maintidoc.retrieval.reranker import (
    FastDevRerankerService,
    SentenceTransformerRerankerService,
    get_reranker_service,
)


def _make_candidate(
    element_id: str,
    content_text: str,
    score: float = 0.5,
    page: int = 1,
) -> RetrievedElement:
    return RetrievedElement(
        element_id=element_id,
        revision_id=uuid4(),
        document_id="SAN-MAN-001",
        page_number=page,
        content_text=content_text,
        element_type=ElementType.TEXT_PARA,
        score=score,
        match_type=MatchType.HYBRID,
        content_hash_sha256="abc123hash",
        access_groups=["default", "technicians"],
    )


def test_fast_dev_reranker_empty():
    reranker = FastDevRerankerService()
    assert reranker.rerank("query", []) == []


def test_fast_dev_reranker_technical_code_boost():
    reranker = FastDevRerankerService()

    cand_generic = _make_candidate(
        "P01",
        "Introduction générale à la baie de stockage SAN.",
        score=0.8,
    )
    cand_alarm = _make_candidate(
        "P05",
        "Alerte critique AL-01 : dégradation du chemin optique Fibre Channel.",
        score=0.4,  # lower incoming score
    )

    query = "Que faire en cas d'alerte AL-01 ?"
    results = reranker.rerank(query, [cand_generic, cand_alarm], top_k=2)

    assert len(results) == 2
    # cand_alarm should jump to rank 1 due to exact AL-01 match + token overlap
    assert results[0].element_id == "P05"
    assert results[0].match_type == MatchType.RERANKED
    assert "rerank_score" in results[0].structured_data


def test_fast_dev_reranker_truncates_to_top_k():
    reranker = FastDevRerankerService()
    candidates = [_make_candidate(f"P{i}", f"Texte {i}") for i in range(10)]

    results = reranker.rerank("Texte", candidates, top_k=3)
    assert len(results) == 3


def test_reranker_factory_profiles():
    dev_service = get_reranker_service(prefer_dev=True)
    assert isinstance(dev_service, FastDevRerankerService)
    assert dev_service.profile_name == "dev"

    target_service = get_reranker_service(prefer_dev=False)
    assert isinstance(target_service, SentenceTransformerRerankerService)
    assert target_service.profile_name == "target"
