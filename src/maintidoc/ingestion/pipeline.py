"""Two-phase document ingestion pipeline with multi-store transactional consistency."""

from __future__ import annotations

import hashlib
import time
import uuid
from pathlib import Path
from typing import Any
from uuid import UUID

from qdrant_client.http import models as qmodels

from maintidoc.config import Settings, get_settings
from maintidoc.domain.models import (
    ElementType,
    ExtractedChunk,
    IngestionResult,
    ValidationReport,
)
from maintidoc.ingestion.chunker import DocumentChunker
from maintidoc.ingestion.embedder import EmbeddingService, get_embedding_service
from maintidoc.ingestion.extractor import PDFExtractor
from maintidoc.storage.minio import MinIOStorageAdapter
from maintidoc.storage.postgres import PostgresStorageAdapter
from maintidoc.storage.qdrant import QdrantStorageAdapter


class DocumentIngestionPipeline:
    """Orchestrates end-to-end ingestion of technical manuals across PostgreSQL, Qdrant, and MinIO."""

    def __init__(
        self,
        settings: Settings | None = None,
        postgres: PostgresStorageAdapter | None = None,
        minio: MinIOStorageAdapter | None = None,
        qdrant: QdrantStorageAdapter | None = None,
        extractor: PDFExtractor | None = None,
        chunker: DocumentChunker | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.postgres = postgres or PostgresStorageAdapter(self.settings)
        self.minio = minio or MinIOStorageAdapter(self.settings)
        self.qdrant = qdrant or QdrantStorageAdapter(self.settings)
        self.extractor = extractor or PDFExtractor()
        self.chunker = chunker or DocumentChunker()
        self.embedder = embedder or get_embedding_service(
            prefer_dev=(self.settings.maintidoc_profile.value == "dev")
        )

    def ingest(
        self,
        pdf_path: str | Path,
        document_id: str = "SAN-MAN-001",
        revision: str = "1.1",
        title: str = "Manuel de Maintenance SAN-LAB 2000",
        equipment_family: str = "SAN-LAB-2000",
        access_groups: list[str] | None = None,
    ) -> IngestionResult:
        """Execute two-phase ingestion of a technical PDF manual."""
        start_time = time.perf_counter()
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"Source PDF does not exist: {path}")

        groups = access_groups or ["default", "technicians", "supervisors"]

        # 1. Compute file SHA-256
        file_bytes = path.read_bytes()
        file_hash = hashlib.sha256(file_bytes).hexdigest()

        # 2. Idempotency Check: if identical revision is already active, return unchanged
        active_rev = self.postgres.get_active_revision_by_hash(document_id, file_hash)
        if active_rev and active_rev.get("revision") == revision:
            duration = time.perf_counter() - start_time
            return IngestionResult(
                document_id=document_id,
                revision=revision,
                revision_id=UUID(str(active_rev["id"])),
                status="unchanged",
                element_count=self.postgres.count_elements_by_revision(UUID(str(active_rev["id"]))),
                message="Identical active revision already exists. Zero rows modified.",
                duration_seconds=duration,
            )

        # 3. Ensure destination storage structures exist
        self.minio.ensure_bucket()
        self.qdrant.ensure_collections()

        # 4. Register document in PostgreSQL
        self.postgres.register_document(
            document_id=document_id,
            title=title,
            document_type="manual",
            equipment_family=equipment_family,
            access_groups=groups,
        )

        # 5. Create draft revision
        minio_pdf_key = f"originals/{document_id}/{revision}/{path.name}"
        rev_id = self.postgres.create_revision(
            document_id=document_id,
            revision=revision,
            file_hash_sha256=file_hash,
            minio_pdf_key=minio_pdf_key,
        )

        try:
            # 6. Extract & chunk elements
            raw_chunks = self.extractor.extract(path)
            chunks = self.chunker.process(raw_chunks)

            # 7. Upload binary assets to MinIO
            self.minio.upload_file(path, minio_pdf_key, content_type="application/pdf")
            asset_count = 1

            for chunk in chunks:
                if chunk.image_bytes:
                    asset_key = f"figures/{document_id}/{revision}/{chunk.element_id}.png"
                    self.minio.upload_bytes(chunk.image_bytes, asset_key, content_type="image/png")
                    chunk.structured_data["minio_asset_key"] = asset_key
                    asset_count += 1

            # 8. Separate text and visual chunks for embedding
            text_chunks: list[ExtractedChunk] = []
            visual_chunks: list[ExtractedChunk] = []

            for c in chunks:
                if c.element_type == ElementType.FIGURE:
                    visual_chunks.append(c)
                else:
                    text_chunks.append(c)

            # Generate embeddings
            text_embeddings: list[list[float]] = []
            if text_chunks:
                text_embeddings = self.embedder.embed_text([c.content_text for c in text_chunks])

            visual_embeddings: list[list[float]] = []
            if visual_chunks:
                # Use image bytes if available, else caption
                img_bytes_list = [c.image_bytes or b"" for c in visual_chunks]
                visual_embeddings = self.embedder.embed_image(img_bytes_list)

            # 9. Prepare Qdrant points
            text_points: list[qmodels.PointStruct] = []
            elements_data: list[dict[str, Any]] = []

            for chunk, emb in zip(text_chunks, text_embeddings, strict=False):
                point_id = uuid.uuid5(uuid.NAMESPACE_DNS, f"{rev_id}:{chunk.element_id}")
                text_points.append(
                    qmodels.PointStruct(
                        id=str(point_id),
                        vector=emb,
                        payload={
                            "revision_id": str(rev_id),
                            "document_id": document_id,
                            "element_id": chunk.element_id,
                            "element_type": chunk.element_type.value,
                            "page_number": chunk.page_number,
                            "access_groups": groups,
                            "equipment_type": equipment_family,
                            "content_text": chunk.content_text,
                            "content_hash": chunk.content_hash_sha256,
                            "embedding_profile": getattr(self.embedder, "profile_name", "dev"),
                        },
                    )
                )

                elements_data.append(
                    {
                        "revision_id": rev_id,
                        "element_id": chunk.element_id,
                        "element_type": chunk.element_type.value,
                        "page_number": chunk.page_number,
                        "content_text": chunk.content_text,
                        "structured_data": chunk.structured_data,
                        "content_hash_sha256": chunk.content_hash_sha256,
                        "minio_asset_key": chunk.structured_data.get("minio_asset_key"),
                        "qdrant_point_id": point_id,
                        "access_groups": groups,
                        "equipment_type": equipment_family,
                    }
                )

            visual_points: list[qmodels.PointStruct] = []
            for chunk, emb in zip(visual_chunks, visual_embeddings, strict=False):
                point_id = uuid.uuid5(uuid.NAMESPACE_DNS, f"{rev_id}:{chunk.element_id}")
                vis_asset_key = str(chunk.structured_data.get("minio_asset_key") or "")
                visual_points.append(
                    qmodels.PointStruct(
                        id=str(point_id),
                        vector=emb,
                        payload={
                            "revision_id": str(rev_id),
                            "document_id": document_id,
                            "element_id": chunk.element_id,
                            "element_type": chunk.element_type.value,
                            "page_number": chunk.page_number,
                            "access_groups": groups,
                            "equipment_type": equipment_family,
                            "minio_asset_key": vis_asset_key,
                            "caption": chunk.caption,
                            "content_text": chunk.content_text,
                            "content_hash": chunk.content_hash_sha256,
                            "embedding_profile": getattr(self.embedder, "profile_name", "dev"),
                            "is_technical_diagram": chunk.structured_data.get(
                                "is_technical_diagram", True
                            ),
                            "image_kind": chunk.structured_data.get(
                                "image_kind", "technical_diagram"
                            ),
                        },
                    )
                )

                elements_data.append(
                    {
                        "revision_id": rev_id,
                        "element_id": chunk.element_id,
                        "element_type": chunk.element_type.value,
                        "page_number": chunk.page_number,
                        "content_text": chunk.content_text,
                        "structured_data": chunk.structured_data,
                        "content_hash_sha256": chunk.content_hash_sha256,
                        "minio_asset_key": vis_asset_key,
                        "qdrant_point_id": point_id,
                        "access_groups": groups,
                        "equipment_type": equipment_family,
                    }
                )

            # Upsert into Qdrant
            if text_points:
                self.qdrant.upsert_points(QdrantStorageAdapter.TEXT_COLLECTION, text_points)
            if visual_points:
                self.qdrant.upsert_points(QdrantStorageAdapter.VISUAL_COLLECTION, visual_points)

            # 10. Insert elements into PostgreSQL
            self.postgres.insert_elements(elements_data)

            # 11. Integrity Validation
            validation = self._validate_ingestion(
                rev_id=rev_id,
                expected_chunks=chunks,
                minio_pdf_key=minio_pdf_key,
            )

            if not validation.is_valid:
                error_msg = f"Ingestion validation failed: {'; '.join(validation.errors)}"
                self.postgres.mark_revision_failed(rev_id, validation.model_dump())
                raise ValueError(error_msg)

            # 12. Two-Phase Commit Activation
            self.postgres.activate_revision(
                document_id=document_id,
                revision_id=rev_id,
                validation_report=validation.model_dump(),
            )

            duration = time.perf_counter() - start_time
            return IngestionResult(
                document_id=document_id,
                revision=revision,
                revision_id=rev_id,
                status="active",
                element_count=len(chunks),
                vector_count=len(text_points) + len(visual_points),
                asset_count=asset_count,
                message="Revision validated and activated successfully.",
                duration_seconds=duration,
            )

        except Exception as e:
            # On error, ensure revision is marked failed without altering active revision
            self.postgres.mark_revision_failed(rev_id, {"error": str(e), "failed_at": time.time()})
            raise

    def _validate_ingestion(
        self,
        rev_id: UUID,
        expected_chunks: list[ExtractedChunk],
        minio_pdf_key: str,
    ) -> ValidationReport:
        """Verify storage consistency across PostgreSQL, Qdrant, and MinIO before activation."""
        errors: list[str] = []
        warnings: list[str] = []

        # Check PG element count
        pg_count = self.postgres.count_elements_by_revision(rev_id)
        if pg_count != len(expected_chunks):
            errors.append(
                f"PostgreSQL element count mismatch: {pg_count} != {len(expected_chunks)}"
            )

        # Check Qdrant vector counts
        text_count = self.qdrant.count_revision_points(QdrantStorageAdapter.TEXT_COLLECTION, rev_id)
        visual_count = self.qdrant.count_revision_points(
            QdrantStorageAdapter.VISUAL_COLLECTION, rev_id
        )
        total_vectors = text_count + visual_count

        if total_vectors != len(expected_chunks):
            errors.append(
                f"Qdrant point count mismatch: {total_vectors} ({text_count} text + {visual_count} visual) != {len(expected_chunks)}"
            )

        # Check MinIO PDF existence
        if not self.minio.object_exists(minio_pdf_key):
            errors.append(f"MinIO source PDF missing: {minio_pdf_key}")

        return ValidationReport(
            is_valid=(len(errors) == 0),
            total_elements=len(expected_chunks),
            text_elements=text_count,
            visual_elements=visual_count,
            vector_count=total_vectors,
            minio_assets_verified=1 if self.minio.object_exists(minio_pdf_key) else 0,
            embedding_profile=getattr(self.embedder, "profile_name", "dev"),
            errors=errors,
            warnings=warnings,
        )
