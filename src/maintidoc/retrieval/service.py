"""Retrieval coordination service enforcing PostgreSQL authority, profile isolation, and revalidation."""

from __future__ import annotations

import re
from uuid import UUID

from maintidoc.config import Settings, get_settings
from maintidoc.domain.models import (
    EmbeddingProfileMismatchError,
    RetrievedElement,
)
from maintidoc.ingestion.embedder import EmbeddingService, get_embedding_service
from maintidoc.retrieval.citation import CitationReport, CitationVerifier, format_untrusted_context
from maintidoc.retrieval.fusion import reciprocal_rank_fusion
from maintidoc.retrieval.reranker import RerankerService, get_reranker_service
from maintidoc.storage.postgres import PostgresStorageAdapter, extract_technical_identifiers
from maintidoc.storage.qdrant import QdrantStorageAdapter


class RetrievalService:
    """Coordinates hybrid retrieval queries, profile isolation, and evidence revalidation."""

    def __init__(
        self,
        settings: Settings | None = None,
        postgres: PostgresStorageAdapter | None = None,
        qdrant: QdrantStorageAdapter | None = None,
        embedder: EmbeddingService | None = None,
        reranker: RerankerService | None = None,
        citation_verifier: CitationVerifier | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.postgres = postgres or PostgresStorageAdapter(self.settings)
        self.qdrant = qdrant or QdrantStorageAdapter(self.settings)
        self.embedder = embedder or get_embedding_service(
            prefer_dev=(self.settings.maintidoc_profile.value == "dev")
        )
        self.reranker = reranker or get_reranker_service(
            settings=self.settings,
            prefer_dev=(self.settings.maintidoc_profile.value == "dev"),
        )
        self.citation_verifier = citation_verifier or CitationVerifier(postgres=self.postgres)

    def resolve_active_revision_id(self, document_id: str = "SAN-MAN-001") -> UUID:
        """Resolve the authoritative active revision UUID from PostgreSQL.

        PostgreSQL is the sole authority for active revision state.
        Raises ValueError if document does not exist or has no active revision.
        """
        active_rev = self.postgres.get_active_revision(document_id)
        if not active_rev or not active_rev.get("id"):
            raise ValueError(f"Document '{document_id}' has no active revision in PostgreSQL.")
        return UUID(str(active_rev["id"]))

    def verify_embedding_profile_compatibility(
        self,
        document_id: str = "SAN-MAN-001",
        revision_id: UUID | None = None,
    ) -> None:
        """Verify that query embedder's profile matches the revision's ingestion profile.

        Raises EmbeddingProfileMismatchError if there is a mismatch.
        """
        rev_id = revision_id or self.resolve_active_revision_id(document_id)
        active_rev = self.postgres.get_active_revision(document_id)
        if not active_rev:
            raise ValueError(f"Document '{document_id}' has no active revision.")

        val_report = active_rev.get("validation_report") or {}
        ingested_profile = val_report.get("embedding_profile", "dev")
        current_profile = getattr(self.embedder, "profile_name", "dev")

        if current_profile != ingested_profile:
            raise EmbeddingProfileMismatchError(
                f"Embedding profile mismatch: Query embedder profile '{current_profile}' "
                f"does not match revision {rev_id} ingestion profile '{ingested_profile}'."
            )

    def search_lexical(
        self,
        query: str,
        document_id: str = "SAN-MAN-001",
        access_groups: list[str] | None = None,
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Execute French full-text search against active document elements in PostgreSQL."""
        if not access_groups or not query.strip():
            return []

        active_rev_id = self.resolve_active_revision_id(document_id)
        return self.postgres.search_lexical(
            query=query,
            revision_id=active_rev_id,
            access_groups=access_groups,
            limit=limit,
        )

    def search_exact_identifiers(
        self,
        query_or_codes: str | list[str],
        document_id: str = "SAN-MAN-001",
        access_groups: list[str] | None = None,
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Execute exact technical identifier matching (e.g. AL-01, B03, FC-SW01)."""
        if not access_groups:
            return []

        if isinstance(query_or_codes, str):
            codes = extract_technical_identifiers(query_or_codes)
        else:
            codes = [c.strip().upper() for c in query_or_codes if c.strip()]

        if not codes:
            return []

        active_rev_id = self.resolve_active_revision_id(document_id)
        return self.postgres.search_exact_identifiers(
            identifiers=codes,
            revision_id=active_rev_id,
            access_groups=access_groups,
            limit=limit,
        )

    def search_dense_text(
        self,
        query: str,
        document_id: str = "SAN-MAN-001",
        access_groups: list[str] | None = None,
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Search text_chunks in Qdrant and revalidate returned candidates against PostgreSQL."""
        if not access_groups or not query.strip():
            return []

        active_rev_id = self.resolve_active_revision_id(document_id)
        self.verify_embedding_profile_compatibility(document_id, active_rev_id)

        query_vector = self.embedder.embed_text([query])[0]
        raw_candidates = self.qdrant.search_text(
            query_vector=query_vector,
            revision_id=active_rev_id,
            access_groups=access_groups,
            limit=limit,
        )

        # Revalidate candidates against PostgreSQL sole authority
        return self.postgres.revalidate_elements(
            candidates=raw_candidates,
            active_revision_id=active_rev_id,
            authorized_access_groups=access_groups,
        )

    def search_visual(
        self,
        query_or_image: str | bytes,
        document_id: str = "SAN-MAN-001",
        access_groups: list[str] | None = None,
        limit: int = 5,
        is_technical_only: bool = True,
    ) -> list[RetrievedElement]:
        """Search visual_elements in Qdrant (text-to-figure or photo-to-figure)."""
        if not access_groups:
            return []

        active_rev_id = self.resolve_active_revision_id(document_id)
        self.verify_embedding_profile_compatibility(document_id, active_rev_id)

        if isinstance(query_or_image, str):
            if not query_or_image.strip():
                return []
            query_vector = self.embedder.embed_text_for_visual([query_or_image])[0]
        else:
            if not query_or_image:
                return []
            query_vector = self.embedder.embed_image([query_or_image])[0]

        raw_candidates = self.qdrant.search_visual(
            query_vector=query_vector,
            revision_id=active_rev_id,
            access_groups=access_groups,
            limit=limit,
            is_technical_only=is_technical_only,
        )

        return self.postgres.revalidate_elements(
            candidates=raw_candidates,
            active_revision_id=active_rev_id,
            authorized_access_groups=access_groups,
        )

    def search_hybrid(
        self,
        query: str,
        document_id: str = "SAN-MAN-001",
        access_groups: list[str] | None = None,
        limit_per_channel: int = 10,
        top_k_rerank: int = 3,
        include_visual: bool = False,
        query_images: list[bytes] | None = None,
    ) -> list[RetrievedElement]:
        """Execute end-to-end hybrid multimodal retrieval with RRF and cross-encoder reranking.

        Sequence:
        1. Access group fail-safe check (empty access_groups or empty text+images -> []).
        2. Resolve active revision UUID from PostgreSQL sole authority.
        3. Verify embedding profile compatibility.
        4. Multi-channel retrieval:
           - Lexical FTS (PostgreSQL plainto_tsquery French + ts_rank) when text query is provided
           - Dense text search (Qdrant text_chunks 1024d) when text query is provided
           - Exact technical codes (PostgreSQL regex / element_id match) when text query is provided
           - (Optional) Text-to-visual technical diagrams (Qdrant visual_elements)
           - (Optional) Image-to-visual technical diagrams via Jina CLIP v2 (Qdrant visual_elements)
        5. Reciprocal Rank Fusion (RRF k=60) combining all candidate channels.
        6. Cross-Encoder reranking selecting top_k_rerank verified passages (preserved RRF order for image-only).
        7. Revalidate final candidates against PostgreSQL active revision authority.
        """
        has_text = bool(query and query.strip())
        valid_images: list[bytes] = []
        for img in query_images or []:
            if isinstance(img, tuple) and len(img) == 2 and isinstance(img[1], bytes):
                valid_images.append(img[1])
            elif isinstance(img, bytes) and img:
                valid_images.append(img)
        if not access_groups or (not has_text and not valid_images):
            return []

        active_rev_id = self.resolve_active_revision_id(document_id)
        self.verify_embedding_profile_compatibility(document_id, active_rev_id)

        # 1-3. Text retrieval channels (when text query is present)
        lexical_candidates: list[RetrievedElement] = []
        dense_candidates: list[RetrievedElement] = []
        exact_candidates: list[RetrievedElement] = []
        if has_text:
            lexical_candidates = self.search_lexical(
                query=query,
                document_id=document_id,
                access_groups=access_groups,
                limit=limit_per_channel,
            )
            dense_candidates = self.search_dense_text(
                query=query,
                document_id=document_id,
                access_groups=access_groups,
                limit=limit_per_channel,
            )
            exact_candidates = self.search_exact_identifiers(
                query_or_codes=query,
                document_id=document_id,
                access_groups=access_groups,
                limit=limit_per_channel,
            )

        # 4. Assemble channels for RRF
        ranked_channels: list[list[RetrievedElement]] = []
        weights: list[float] = []

        if lexical_candidates:
            ranked_channels.append(lexical_candidates)
            weights.append(1.0)

        if dense_candidates:
            ranked_channels.append(dense_candidates)
            weights.append(1.0)

        if exact_candidates:
            # Exact technical code matches are given high confidence in fusion
            ranked_channels.append(exact_candidates)
            weights.append(1.5)

        if include_visual and has_text:
            visual_candidates = self.search_visual(
                query_or_image=query,
                document_id=document_id,
                access_groups=access_groups,
                limit=3,
                is_technical_only=True,
            )
            if visual_candidates:
                ranked_channels.append(visual_candidates)
                weights.append(0.8)

        for img_bytes in valid_images:
            img_visual_candidates = self.search_visual(
                query_or_image=img_bytes,
                document_id=document_id,
                access_groups=access_groups,
                limit=limit_per_channel,
                is_technical_only=True,
            )
            if img_visual_candidates:
                ranked_channels.append(img_visual_candidates)
                weights.append(1.2)

        if not ranked_channels:
            return []

        # 5. Reciprocal Rank Fusion (k=60)
        fused = reciprocal_rank_fusion(
            ranked_lists=ranked_channels,
            weights=weights,
            k=60,
            limit=limit_per_channel * 2,
        )

        # 6. Cross-encoder reranking (text queries) or preserve visual RRF order (image-only)
        if has_text:
            reranked = self.reranker.rerank(
                query=query,
                candidates=fused,
                top_k=top_k_rerank,
            )
            # When uploaded images were provided alongside text, ensure top visual evidence is preserved
            if valid_images and not any(el.minio_asset_key for el in reranked):
                top_visual = next((el for el in fused if el.minio_asset_key), None)
                if top_visual is not None:
                    reranked = [*reranked[: max(0, top_k_rerank - 1)], top_visual]

            # Abstain on text-only queries when no lexical or exact-code match was found
            # and none of the dense-only candidates share meaningful query terms or codes.
            if not valid_images and not lexical_candidates and not exact_candidates:
                import unicodedata

                def _strip_accents(text: str) -> str:
                    return "".join(
                        c
                        for c in unicodedata.normalize("NFD", text)
                        if unicodedata.category(c) != "Mn"
                    )

                query_codes = set(extract_technical_identifiers(query))
                query_terms = {
                    _strip_accents(t)
                    for t in re.findall(r"\w+", query.lower())
                    if len(t) > 2
                    and t
                    not in {
                        "the",
                        "and",
                        "for",
                        "are",
                        "what",
                        "how",
                        "can",
                        "with",
                        "this",
                        "that",
                        "from",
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
                    }
                }
                has_grounding_signal = any(
                    any(code in el.content_text.upper() for code in query_codes)
                    or any(term in _strip_accents(el.content_text.lower()) for term in query_terms)
                    for el in reranked
                )
                if not has_grounding_signal:
                    return []
        else:
            reranked = fused[:top_k_rerank]

        # 7. Final PostgreSQL revalidation
        return self.postgres.revalidate_elements(
            candidates=reranked,
            active_revision_id=active_rev_id,
            authorized_access_groups=access_groups,
        )

    def format_context(self, elements: list[RetrievedElement]) -> str:
        """Format retrieved elements into [UNTRUSTED_DOCUMENT_DATA] delimited context."""
        active_rev = self.postgres.get_active_revision("SAN-MAN-001")
        revision_label = active_rev.get("revision", "1.1") if active_rev else "1.1"
        return format_untrusted_context(elements, revision_label=revision_label)

    def verify_citations(
        self,
        text: str,
        document_id: str = "SAN-MAN-001",
    ) -> CitationReport:
        """Verify citations in text against active document revision in PostgreSQL."""
        active_rev_id = self.resolve_active_revision_id(document_id)
        return self.citation_verifier.verify_citations(
            text=text,
            document_id=document_id,
            active_revision_id=active_rev_id,
        )
