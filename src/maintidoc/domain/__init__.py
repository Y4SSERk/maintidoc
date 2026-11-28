"""MaintiDoc domain layer — business entities and typed protocols."""

from __future__ import annotations

from maintidoc.domain.models import (
    Document,
    DocumentRevision,
    Element,
    ElementType,
    ExtractedChunk,
    IngestionResult,
    RevisionStatus,
    ValidationReport,
)

__all__ = [
    "Document",
    "DocumentRevision",
    "Element",
    "ElementType",
    "ExtractedChunk",
    "IngestionResult",
    "RevisionStatus",
    "ValidationReport",
]
