"""MaintiDoc hybrid multimodal retrieval, fusion, reranking, and citation verification."""

from __future__ import annotations

from maintidoc.retrieval.citation import (
    CitationReport,
    CitationVerificationResult,
    CitationVerifier,
    ParsedCitation,
    format_untrusted_context,
    parse_citations,
)
from maintidoc.retrieval.fusion import reciprocal_rank_fusion
from maintidoc.retrieval.reranker import (
    FastDevRerankerService,
    RerankerService,
    SentenceTransformerRerankerService,
    get_reranker_service,
)
from maintidoc.retrieval.service import RetrievalService

__all__ = [
    "CitationReport",
    "CitationVerificationResult",
    "CitationVerifier",
    "FastDevRerankerService",
    "ParsedCitation",
    "RerankerService",
    "RetrievalService",
    "SentenceTransformerRerankerService",
    "format_untrusted_context",
    "get_reranker_service",
    "parse_citations",
    "reciprocal_rank_fusion",
]
