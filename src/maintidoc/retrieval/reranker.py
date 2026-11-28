"""Cross-encoder reranking services supporting dual profiles (BGE Reranker v2 M3 & fast dev)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from maintidoc.config import Settings, get_settings
from maintidoc.domain.models import MatchType, RetrievedElement
from maintidoc.storage.postgres import extract_technical_identifiers

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class RerankerService(Protocol):
    """Protocol for scoring (query, candidate) pairs and selecting top passages."""

    profile_name: str

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Score (query, passage) pairs and return top_k candidates sorted by relevance."""
        ...


class NoOpRerankerService:
    """Pass-through reranker preserving candidate order (pure RRF baseline).

    Used for ablation baseline evaluations where no reranking is applied,
    preserving the exact rank order returned by Reciprocal Rank Fusion.
    """

    profile_name: str = "none"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Return the top_k candidates in their existing fusion order without rescoring."""
        return candidates[:top_k]


_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "what",
        "with",
        "this",
        "that",
        "from",
        "how",
        "can",
        "les",
        "des",
        "une",
        "que",
        "qui",
        "dans",
        "pour",
        "sur",
        "avec",
        "est",
        "sont",
        "par",
        "pas",
        "plus",
        "faire",
        "cas",
        "quelles",
        "quels",
    }
)


class FastDevRerankerService:
    """Deterministic, CPU-only reranker for local development and CI testing.

    Combines:
    1. Normalized base retrieval / RRF score.
    2. Exact technical identifier matching boost (e.g. AL-01, B03).
    3. Content-token overlap (filtering stopwords).
    """

    profile_name: str = "dev"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Rerank candidates using deterministic lexical and identifier scoring."""
        if not candidates:
            return []

        raw_tokens = re.findall(r"\w+", query.lower())
        query_tokens = {t for t in raw_tokens if len(t) > 1 and t not in _STOPWORDS}
        if not query_tokens:
            query_tokens = set(raw_tokens)
        query_tech_codes = set(extract_technical_identifiers(query))
        max_base_score = max((cand.score for cand in candidates), default=1.0) or 1.0

        scored: list[tuple[float, RetrievedElement]] = []
        for cand in candidates:
            cand_text = cand.content_text.lower()
            cand_tokens = set(re.findall(r"\w+", cand_text))

            # 1. Base score contribution normalized within candidate batch
            base_contrib = (cand.score / max_base_score) * 0.4

            # 2. Meaningful token overlap score
            if query_tokens and cand_tokens:
                overlap = len(query_tokens.intersection(cand_tokens)) / len(query_tokens)
            else:
                overlap = 0.0
            overlap_contrib = overlap * 0.35

            # 3. Exact technical identifier match boost
            tech_match_contrib = 0.0
            if query_tech_codes:
                matched_codes = [c for c in query_tech_codes if c in cand.content_text.upper()]
                if matched_codes:
                    tech_match_contrib = 0.25 * (len(matched_codes) / len(query_tech_codes))

            final_rerank_score = float(base_contrib + overlap_contrib + tech_match_contrib)
            scored.append((final_rerank_score, cand))

        # Sort descending by rerank score, breaking ties by page and element_id
        scored.sort(key=lambda pair: (-pair[0], pair[1].page_number, pair[1].element_id))

        top_candidates = scored[:top_k]

        reranked_elements: list[RetrievedElement] = []
        for score, cand in top_candidates:
            merged_structured = dict(cand.structured_data)
            merged_structured["original_score"] = cand.score
            merged_structured["rerank_score"] = score

            reranked_elements.append(
                RetrievedElement(
                    element_id=cand.element_id,
                    revision_id=cand.revision_id,
                    document_id=cand.document_id,
                    page_number=cand.page_number,
                    content_text=cand.content_text,
                    element_type=cand.element_type,
                    score=score,
                    match_type=MatchType.RERANKED,
                    content_hash_sha256=cand.content_hash_sha256,
                    minio_asset_key=cand.minio_asset_key,
                    access_groups=list(cand.access_groups),
                    equipment_type=cand.equipment_type,
                    structured_data=merged_structured,
                )
            )

        return reranked_elements


class SentenceTransformerRerankerService:
    """Production cross-encoder reranker using BAAI/bge-reranker-v2-m3.

    Accepts either a HuggingFace model id or a local directory path so that
    a fine-tuned checkpoint produced by TargetFineTuner can be loaded directly.
    """

    profile_name: str = "target"

    def __init__(self, model_name_or_path: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name_or_path = model_name_or_path
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        """Lazy load the CrossEncoder model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name_or_path)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Rerank candidates using cross-encoder inference."""
        if not candidates:
            return []

        pairs = [(query, cand.content_text) for cand in candidates]
        raw_scores: Any = self.model.predict(pairs)

        scored: list[tuple[float, RetrievedElement]] = []
        for idx, cand in enumerate(candidates):
            score = float(raw_scores[idx])
            scored.append((score, cand))

        scored.sort(key=lambda pair: (-pair[0], pair[1].page_number, pair[1].element_id))
        top_candidates = scored[:top_k]

        reranked_elements: list[RetrievedElement] = []
        for score, cand in top_candidates:
            merged_structured = dict(cand.structured_data)
            merged_structured["original_score"] = cand.score
            merged_structured["rerank_score"] = score

            reranked_elements.append(
                RetrievedElement(
                    element_id=cand.element_id,
                    revision_id=cand.revision_id,
                    document_id=cand.document_id,
                    page_number=cand.page_number,
                    content_text=cand.content_text,
                    element_type=cand.element_type,
                    score=score,
                    match_type=MatchType.RERANKED,
                    content_hash_sha256=cand.content_hash_sha256,
                    minio_asset_key=cand.minio_asset_key,
                    access_groups=list(cand.access_groups),
                    equipment_type=cand.equipment_type,
                    structured_data=merged_structured,
                )
            )

        return reranked_elements


class FineTunedRerankerService:
    """Cross-encoder reranker that loads a fine-tuned checkpoint from a local path.

    Wraps SentenceTransformerRerankerService with graceful fallback: if the
    checkpoint directory does not exist or cannot be loaded, the service falls
    back to the pretrained base model and logs a warning.
    """

    profile_name: str = "finetuned"

    def __init__(
        self,
        checkpoint_path: str,
        fallback_model: str = "BAAI/bge-reranker-v2-m3",
        strict: bool = False,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.fallback_model = fallback_model
        self.strict = strict
        self.is_fallback: bool = False
        self._delegate: SentenceTransformerRerankerService | None = None

    @property
    def delegate(self) -> SentenceTransformerRerankerService:
        """Return the underlying reranker, loading the checkpoint or falling back."""
        if self._delegate is None:
            path = Path(self.checkpoint_path)
            if path.exists() and any(path.iterdir()):
                logger.info("FineTunedRerankerService: loading checkpoint from %s", path)
                try:
                    self._delegate = SentenceTransformerRerankerService(str(path))
                    # Trigger load to surface errors early
                    _ = self._delegate.model
                    self.is_fallback = False
                except Exception as exc:
                    if self.strict:
                        raise RuntimeError(
                            f"FineTunedRerankerService: failed to load checkpoint at '{path}': {exc}"
                        ) from exc
                    logger.warning(
                        "FineTunedRerankerService: failed to load checkpoint %s (%s). "
                        "Falling back to pretrained %s.",
                        path,
                        exc,
                        self.fallback_model,
                    )
                    self._delegate = SentenceTransformerRerankerService(self.fallback_model)
                    self.is_fallback = True
            else:
                if self.strict:
                    raise FileNotFoundError(
                        f"FineTunedRerankerService: checkpoint path '{path}' does not exist or is empty."
                    )
                logger.warning(
                    "FineTunedRerankerService: checkpoint path %s not found or empty. "
                    "Falling back to pretrained %s.",
                    path,
                    self.fallback_model,
                )
                self._delegate = SentenceTransformerRerankerService(self.fallback_model)
                self.is_fallback = True
        return self._delegate

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Rerank using fine-tuned checkpoint (or pretrained fallback)."""
        return self.delegate.rerank(query, candidates, top_k)


def get_reranker_service(
    settings: Settings | None = None,
    prefer_dev: bool | None = None,
    checkpoint_path: str | None = None,
) -> RerankerService:
    """Factory creating the appropriate reranker service based on profile settings.

    Args:
        settings: Application settings (resolved from environment if None).
        prefer_dev: Override profile detection; True forces FastDevRerankerService.
        checkpoint_path: Optional path to a fine-tuned checkpoint directory.
            When provided (and prefer_dev is False), returns FineTunedRerankerService
            which loads the checkpoint with graceful fallback to the pretrained model.
    """
    cfg = settings or get_settings()
    use_dev = prefer_dev if prefer_dev is not None else (cfg.maintidoc_profile.value == "dev")
    if use_dev:
        return FastDevRerankerService()
    if checkpoint_path:
        return FineTunedRerankerService(checkpoint_path=checkpoint_path)
    return SentenceTransformerRerankerService()
