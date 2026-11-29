"""MaintiDoc document ingestion package."""

from __future__ import annotations

from maintidoc.ingestion.chunker import DocumentChunker
from maintidoc.ingestion.embedder import (
    EmbeddingService,
    SentenceTransformerEmbeddingService,
    get_embedding_service,
)
from maintidoc.ingestion.extractor import PDFExtractor
from maintidoc.ingestion.pipeline import DocumentIngestionPipeline

__all__ = [
    "DocumentChunker",
    "DocumentIngestionPipeline",
    "EmbeddingService",
    "PDFExtractor",
    "SentenceTransformerEmbeddingService",
    "get_embedding_service",
]
