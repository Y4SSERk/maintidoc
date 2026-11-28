"""Qdrant storage adapter for dense text and visual vector collections."""

from __future__ import annotations

import contextlib
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from maintidoc.config import Settings, get_settings
from maintidoc.domain.models import ElementType, MatchType, RetrievedElement


class QdrantStorageAdapter:
    """Manages Qdrant vector collections and revision-filtered upserts/deletions."""

    TEXT_COLLECTION = "text_chunks"
    VISUAL_COLLECTION = "visual_elements"
    VECTOR_DIM = 1024

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = QdrantClient(host=self.settings.qdrant_host, port=self.settings.qdrant_port)

    def ensure_collections(self) -> None:
        """Ensure text_chunks and visual_elements collections and payload indexes exist."""
        existing = [c.name for c in self.client.get_collections().collections]

        for coll_name in [self.TEXT_COLLECTION, self.VISUAL_COLLECTION]:
            if coll_name not in existing:
                self.client.create_collection(
                    collection_name=coll_name,
                    vectors_config=qmodels.VectorParams(
                        size=self.VECTOR_DIM,
                        distance=qmodels.Distance.COSINE,
                    ),
                )

            # Ensure payload indexes for filtering
            for field in ["revision_id", "access_groups", "element_id", "document_id"]:
                with contextlib.suppress(Exception):
                    self.client.create_payload_index(
                        collection_name=coll_name,
                        field_name=field,
                        field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    )

    def upsert_points(
        self,
        collection_name: str,
        points: list[qmodels.PointStruct],
        batch_size: int = 100,
    ) -> None:
        """Batch upsert points into the specified collection."""
        if not points:
            return

        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(collection_name=collection_name, points=batch)

    def count_revision_points(self, collection_name: str, revision_id: str | UUID) -> int:
        """Count the number of points matching a specific revision_id."""
        rev_str = str(revision_id)
        count_result = self.client.count(
            collection_name=collection_name,
            count_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="revision_id",
                        match=qmodels.MatchValue(value=rev_str),
                    )
                ]
            ),
        )
        return count_result.count

    def delete_revision_points(self, collection_name: str, revision_id: str | UUID) -> None:
        """Delete all points associated with a specific revision_id."""
        rev_str = str(revision_id)
        self.client.delete(
            collection_name=collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="revision_id",
                            match=qmodels.MatchValue(value=rev_str),
                        )
                    ]
                )
            ),
        )

    def search_text(
        self,
        query_vector: list[float],
        revision_id: str | UUID,
        access_groups: list[str],
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Search text_chunks collection by dense vector with revision and access filtering."""
        if not access_groups or not query_vector:
            return []

        rev_str = str(revision_id)
        filter_conditions: list[qmodels.Condition] = [
            qmodels.FieldCondition(
                key="revision_id",
                match=qmodels.MatchValue(value=rev_str),
            ),
            qmodels.FieldCondition(
                key="access_groups",
                match=qmodels.MatchAny(any=access_groups),
            ),
        ]

        query_filter = qmodels.Filter(must=filter_conditions)

        response = self.client.query_points(
            collection_name=self.TEXT_COLLECTION,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
        )

        return [self._map_scored_point(p, MatchType.DENSE_TEXT) for p in response.points]

    def search_visual(
        self,
        query_vector: list[float],
        revision_id: str | UUID,
        access_groups: list[str],
        limit: int = 5,
        is_technical_only: bool = False,
    ) -> list[RetrievedElement]:
        """Search visual_elements collection by vector with revision, access, and diagram filtering."""
        if not access_groups or not query_vector:
            return []

        rev_str = str(revision_id)
        filter_conditions: list[qmodels.Condition] = [
            qmodels.FieldCondition(
                key="revision_id",
                match=qmodels.MatchValue(value=rev_str),
            ),
            qmodels.FieldCondition(
                key="access_groups",
                match=qmodels.MatchAny(any=access_groups),
            ),
        ]

        query_filter = qmodels.Filter(must=filter_conditions)

        # Over-fetch if is_technical_only is requested to account for filtered items
        fetch_limit = limit * 2 if is_technical_only else limit
        response = self.client.query_points(
            collection_name=self.VISUAL_COLLECTION,
            query=query_vector,
            query_filter=query_filter,
            limit=fetch_limit,
        )

        results: list[RetrievedElement] = []
        for p in response.points:
            payload = p.payload or {}
            if is_technical_only and (
                payload.get("is_technical_diagram") is False
                or payload.get("image_kind") == "cover_illustration"
                or payload.get("element_id") == "FIG-P01"
            ):
                continue

            results.append(self._map_scored_point(p, MatchType.VISUAL))
            if len(results) >= limit:
                break

        return results

    def _map_scored_point(
        self, point: qmodels.ScoredPoint, match_type: MatchType
    ) -> RetrievedElement:
        """Map a Qdrant ScoredPoint to the unified RetrievedElement domain model."""
        payload = point.payload or {}
        rev_id_str = payload.get("revision_id")
        rev_id = (
            UUID(str(rev_id_str)) if rev_id_str else UUID("00000000-0000-0000-0000-000000000000")
        )

        return RetrievedElement(
            element_id=str(payload.get("element_id", "")),
            revision_id=rev_id,
            document_id=str(payload.get("document_id", "")),
            page_number=int(payload.get("page_number", 1)),
            content_text=str(payload.get("content_text", "")),
            element_type=ElementType(payload.get("element_type", "text_para")),
            score=float(point.score),
            match_type=match_type,
            content_hash_sha256=str(payload.get("content_hash", "")),
            minio_asset_key=payload.get("minio_asset_key"),
            access_groups=list(payload.get("access_groups", [])),
            equipment_type=payload.get("equipment_type"),
            structured_data={
                "is_technical_diagram": payload.get("is_technical_diagram"),
                "image_kind": payload.get("image_kind"),
                "caption": payload.get("caption"),
                "embedding_profile": payload.get("embedding_profile"),
            },
        )
