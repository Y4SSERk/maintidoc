"""MaintiDoc domain models and typed schemas."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class ElementType(StrEnum):
    """Types of document elements extracted during ingestion."""

    TEXT_PARA = "text_para"
    TABLE_ROW = "table_row"
    FIGURE = "figure"
    OCR_PAGE = "ocr_page"


class RevisionStatus(StrEnum):
    """Lifecycle status of a document revision."""

    DRAFT = "draft"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    FAILED = "failed"
    FAILED_ABANDONED = "failed_abandoned"


class Document(BaseModel):
    """Document entity representing an indexed technical manual or spec."""

    document_id: str = Field(description="Unique document code, e.g. SAN-MAN-001")
    title: str = Field(description="Human-readable title")
    document_type: str = Field(description="Type: manual, procedure, spec", default="manual")
    equipment_family: str = Field(description="Equipment family, e.g. SAN-LAB-2000")
    access_groups: list[str] = Field(
        default_factory=lambda: ["default", "technicians", "supervisors"]
    )
    active_revision_id: UUID | None = Field(
        default=None, description="Authoritative active revision UUID"
    )
    created_at: datetime | None = None
    updated_at: datetime | None = None


class DocumentRevision(BaseModel):
    """A specific version or revision of a document."""

    id: UUID
    document_id: str
    revision: str = Field(description="Semantic revision string, e.g. 1.0, 1.1")
    status: RevisionStatus = RevisionStatus.DRAFT
    file_hash_sha256: str = Field(description="SHA-256 hash of source PDF file")
    minio_pdf_key: str | None = None
    validation_report: dict[str, Any] | None = None
    ingested_at: datetime | None = None
    activated_at: datetime | None = None


class Element(BaseModel):
    """An individual indexed element (paragraph, table row, figure, or OCR page)."""

    id: UUID
    revision_id: UUID
    element_id: str = Field(description="Human-readable reference ID, e.g. P05-TAB01-R02, FIG-04")
    element_type: ElementType
    page_number: int
    content_text: str | None = None
    structured_data: dict[str, Any] | None = None
    content_hash_sha256: str
    minio_asset_key: str | None = None
    qdrant_point_id: UUID | None = None
    access_groups: list[str] = Field(default_factory=lambda: ["default"])
    equipment_type: str | None = None


class ExtractedChunk(BaseModel):
    """In-memory intermediate chunk produced by the extraction and chunking stage."""

    element_id: str
    element_type: ElementType
    page_number: int
    content_text: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    content_hash_sha256: str
    image_bytes: bytes | None = None
    image_format: str | None = None
    caption: str | None = None


class ValidationReport(BaseModel):
    """Integrity check report verifying an ingestion before revision activation."""

    is_valid: bool
    total_elements: int
    text_elements: int
    visual_elements: int
    vector_count: int
    minio_assets_verified: int
    embedding_profile: str = "dev"
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class IngestionResult(BaseModel):
    """Result summary of a document ingestion run."""

    document_id: str
    revision: str
    revision_id: UUID | None = None
    status: str = Field(description="'active', 'unchanged', or 'failed'")
    element_count: int = 0
    vector_count: int = 0
    asset_count: int = 0
    message: str = ""
    duration_seconds: float = 0.0


class MatchType(StrEnum):
    """Channel or method used to retrieve an evidence candidate."""

    FTS = "fts"
    EXACT_CODE = "exact_code"
    DENSE_TEXT = "dense_text"
    VISUAL = "visual"
    HYBRID = "hybrid"
    RERANKED = "reranked"


class RetrievedElement(BaseModel):
    """An evidence candidate retrieved from PostgreSQL or Qdrant."""

    element_id: str = Field(description="Element reference code, e.g. P05-TAB01-R02, FIG-04")
    revision_id: UUID = Field(description="Document revision UUID")
    document_id: str = Field(description="Document code, e.g. SAN-MAN-001")
    page_number: int = Field(description="1-based page number")
    content_text: str = Field(description="Textual content or description")
    element_type: ElementType = Field(description="Element type (text_para, table_row, figure)")
    score: float = Field(description="Relevance or similarity score")
    match_type: MatchType = Field(
        description="Matching channel (fts, exact_code, dense_text, visual)"
    )
    content_hash_sha256: str = Field(description="SHA-256 hash of element content")
    minio_asset_key: str | None = Field(
        default=None, description="MinIO object key for binary assets"
    )
    access_groups: list[str] = Field(default_factory=lambda: ["default"])
    equipment_type: str | None = None
    structured_data: dict[str, Any] = Field(default_factory=dict)


class EmbeddingProfileMismatchError(RuntimeError):
    """Raised when query embedding profile does not match the active revision ingestion profile."""

    pass
