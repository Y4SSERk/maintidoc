"""Embedding services: BGE-M3 for text, Jina CLIP v2 for images and text-to-figure search."""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

from maintidoc.config import Settings, get_settings
from maintidoc.inference import model_slot


class EmbeddingService(Protocol):
    """Protocol for embedding generation across dense text and visual search spaces.

    `model_id` identifies the models that produced the vectors; it is stored with each ingested
    revision, and queries refuse revisions embedded by other models (incomparable vectors).
    """

    model_id: str

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for text chunks and text queries.

        Operates in the dense text space (BGE-M3).
        """
        ...

    def embed_image(self, images_bytes: list[bytes]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for figure images and user photos.

        Operates in the visual multimodal space (Jina CLIP v2 image encoder).
        """
        ...

    def embed_text_for_visual(self, texts: list[str]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for text queries searching figures.

        Operates in the shared visual multimodal space (Jina CLIP v2 text encoder).
        """
        ...


def embedding_model_id(text_model: str, visual_model: str) -> str:
    """Identity of the vectors an embedder produces (stored with every ingested revision)."""
    return f"{text_model}|{visual_model}"


def _check_ram(min_free_gib: float = 1.0) -> None:
    """Check that at least *min_free_gib* GiB of RAM is available.

    On a 16 GB RAM machine with Ollama and Docker services running, available RAM
    typically ranges between 1.5 and 3.0 GiB. Models are loaded lazily on demand
    (~1.1 GiB for BGE-M3 text encoder, ~1.2 GiB for Jina CLIP v2 visual encoder).
    We require >=1.0 GiB free memory per lazy loading stage to avoid triggering OOM.

    If psutil is not installed the guard is skipped with an explicit warning so
    the developer is not silently left without protection.
    """
    try:
        import psutil

        free_gib = psutil.virtual_memory().available / (1024**3)
        if free_gib < min_free_gib:
            raise RuntimeError(
                f"Insufficient free RAM ({free_gib:.1f} GiB). "
                f"Loading the models requires >={min_free_gib:.1f} GiB free memory on CPU."
            )
    except ImportError:
        warnings.warn(
            "psutil is not installed — RAM guard is disabled. "
            "Each model needs >=1.0 GiB free RAM on CPU. "
            "Install psutil to enable automatic enforcement: pip install psutil",
            RuntimeWarning,
            stacklevel=3,
        )


class SentenceTransformerEmbeddingService:
    """Dense text & multimodal embedding service.

    Text embeddings: BAAI/bge-m3  (1024 dimensions)
    Image embeddings: jinaai/jina-clip-v2  (1024 dimensions, shared text/image space)

    Models are loaded lazily on first use and held as shared singleton instances to
    avoid reloading them for every query.  On a 16 GB RAM machine, loading models
    lazily consumes approximately 1.1-1.2 GiB each.

    Raises RuntimeError explicitly if model loading fails — never falls back to placeholder
    vectors.
    """

    def __init__(
        self,
        text_model_name: str = "BAAI/bge-m3",
        visual_model_name: str = "jinaai/jina-clip-v2",
        target_dim: int = 1024,
    ) -> None:
        # Guard runs before any weight is touched so we fail fast.
        _check_ram(min_free_gib=1.0)

        self.text_model_name = text_model_name
        self.visual_model_name = visual_model_name
        self.model_id = embedding_model_id(text_model_name, visual_model_name)
        self.target_dim = target_dim
        self._text_model: Any = None
        self._visual_model: Any = None

    def _get_text_model(self) -> Any:
        with model_slot():
            if self._text_model is None:
                from sentence_transformers import SentenceTransformer

                self._text_model = SentenceTransformer(self.text_model_name)
            return self._text_model

    def _get_visual_model(self) -> Any:
        with model_slot():
            if self._visual_model is None:
                from sentence_transformers import SentenceTransformer

                self._visual_model = SentenceTransformer(
                    self.visual_model_name, trust_remote_code=True
                )
            return self._visual_model

    @staticmethod
    def _encode(model: Any, inputs: list[Any]) -> list[list[float]]:
        with model_slot():
            embeddings = model.encode(inputs, normalize_embeddings=True)
        return [emb.tolist() for emb in embeddings]

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        """Encode text using BGE-M3 text encoder."""
        if not texts:
            return []
        return self._validate_and_normalize(self._encode(self._get_text_model(), texts))

    def embed_image(self, images_bytes: list[bytes]) -> list[list[float]]:
        """Encode images using Jina CLIP v2 image encoder with context-managed RGB conversion."""
        if not images_bytes:
            return []
        from io import BytesIO

        from PIL import Image

        model = self._get_visual_model()
        images = []
        for b in images_bytes:
            with Image.open(BytesIO(b)) as img:
                images.append(img.convert("RGB"))
        return self._validate_and_normalize(self._encode(model, images))

    def embed_text_for_visual(self, texts: list[str]) -> list[list[float]]:
        """Encode text query in Jina CLIP v2 shared space using its text encoder."""
        if not texts:
            return []
        return self._validate_and_normalize(self._encode(self._get_visual_model(), texts))

    def _validate_and_normalize(self, embeddings_list: list[list[float]]) -> list[list[float]]:
        """Strictly validate dimension and L2-normalize before vectors reach storage.

        Raises ValueError if any vector does not match target_dim (no silent truncation/padding).
        """
        arr = np.asarray(embeddings_list, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.target_dim:
            got = arr.shape[1] if arr.ndim == 2 else arr.shape
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.target_dim}, got {got}. "
                "Vectors are never silently padded or truncated."
            )
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("Zero-norm embedding vector encountered; cannot L2 normalize.")
        result: list[list[float]] = (arr / norms).tolist()
        return result


@lru_cache(maxsize=2)
def _shared_service(text_model: str, visual_model: str) -> SentenceTransformerEmbeddingService:
    """One process-wide embedder per model pair: ingestion and retrieval share weights."""
    return SentenceTransformerEmbeddingService(text_model, visual_model)


def get_embedding_service(settings: Settings | None = None) -> EmbeddingService:
    """Shared embedding service for the configured models (loaded lazily, never simulated)."""
    cfg = settings or get_settings()
    return _shared_service(cfg.text_embedding_model, cfg.visual_embedding_model)
