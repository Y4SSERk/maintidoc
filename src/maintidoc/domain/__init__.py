"""MaintiDoc domain layer — business entities and typed protocols."""

from __future__ import annotations

from maintidoc.domain.models import (
    ElementType,
    ExtractedChunk,
    IngestionResult,
    ValidationReport,
)

__all__ = [
    "ElementType",
    "ExtractedChunk",
    "IngestionResult",
    "ValidationReport",
]
