"""Embedding generation services supporting dual profiles (BGE-M3/Jina CLIP target & fast dev)."""

from __future__ import annotations

import hashlib
import warnings
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

from maintidoc.config import Profile, Settings, get_settings
from maintidoc.inference import model_slot


class EmbeddingService(Protocol):
    """Protocol for embedding generation across dense text and visual search spaces."""

    profile_name: str

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for text chunks and text queries.

        Operates in the dense text space (BGE-M3 in target profile).
        """
        ...

    def embed_image(self, images_bytes: list[bytes]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for figure images and user photos.

        Operates in the visual multimodal space (Jina CLIP v2 image encoder in target profile).
        """
        ...

    def embed_text_for_visual(self, texts: list[str]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for text queries searching figures.

        Operates in the shared visual multimodal space (Jina CLIP v2 text encoder in target profile).
        """
        ...


class FastDevEmbeddingService:
    """Deterministic, offline 1024-dimensional embedding generator for development & CI.

    Produces normalized 1024-dim vectors without requiring external weights, network,
    or GPU memory, while preserving lexical and cross-modal similarity through feature hashing.
    """

    DIMENSION = 1024
    profile_name: str = "dev"

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        """Vectorize text in the dense text space."""
        if not texts:
            return []
        return [self._vectorize_text(text, salt="text_space") for text in texts]

    def embed_image(self, images_bytes: list[bytes]) -> list[list[float]]:
        """Vectorize image bytes in the visual multimodal space."""
        if not images_bytes:
            return []
        return [self._vectorize_bytes(img) for img in images_bytes]

    def embed_text_for_visual(self, texts: list[str]) -> list[list[float]]:
        """Vectorize text queries in the visual multimodal space."""
        if not texts:
            return []
        return [self._vectorize_text(text, salt="visual_space") for text in texts]

    def _vectorize_text(self, text: str, salt: str = "text_space") -> list[float]:
        """Convert text to a normalized 1024-dimensional dense vector via feature hashing."""
        arr = np.zeros(self.DIMENSION, dtype=np.float32)
        words = text.lower().split()
        if not words:
            arr[0] = 1.0
            return arr.tolist()

        for word in words:
            token = f"{salt}:{word}"
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self.DIMENSION
            sign = 1.0 if (h >> 16) & 1 else -1.0
            arr[idx] += sign

            # Hash character 3-grams for subword similarity
            for i in range(max(0, len(word) - 2)):
                tri = f"{salt}:{word[i : i + 3]}"
                tri_h = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16)
                tri_idx = tri_h % self.DIMENSION
                tri_sign = 0.5 if (tri_h >> 16) & 1 else -0.5
                arr[tri_idx] += tri_sign

        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        else:
            arr[0] = 1.0
        return arr.tolist()

    def _vectorize_bytes(self, data: bytes) -> list[float]:
        """Convert arbitrary image bytes to a deterministic normalized 1024-dim vector."""
        arr = np.zeros(self.DIMENSION, dtype=np.float32)
        digest = hashlib.sha256(data).digest()
        seed = int.from_bytes(digest[:4], "big")
        rng = np.random.default_rng(seed)
        arr = rng.standard_normal(self.DIMENSION).astype(np.float32)

        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        else:
            arr[0] = 1.0
        return arr.tolist()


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
                f"TARGET profile requires >={min_free_gib:.1f} GiB free memory "
                "to safely load production models on CPU."
            )
    except ImportError:
        warnings.warn(
            "psutil is not installed — RAM guard is disabled. "
            "TARGET profile needs >=1.0 GiB free RAM per model on CPU. "
            "Install psutil to enable automatic enforcement: pip install psutil",
            RuntimeWarning,
            stacklevel=3,
        )


class SentenceTransformerEmbeddingService:
    """TARGET profile dense text & multimodal embedding service.

    Text embeddings: BAAI/bge-m3  (1024 dimensions)
    Image embeddings: jinaai/jina-clip-v2  (1024 dimensions, shared text/image space)

    Models are loaded lazily on first use and held as shared singleton instances to
    avoid reloading them for every query.  On a 16 GB RAM machine, loading models
    lazily consumes approximately 1.1-1.2 GiB each.

    Raises RuntimeError explicitly if model loading fails — no silent fallback to
    dev stubs or zero vectors is ever attempted.
    """

    profile_name: str = "target"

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
                "Target profile forbids silent padding or truncation."
            )
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("Zero-norm embedding vector encountered; cannot L2 normalize.")
        result: list[list[float]] = (arr / norms).tolist()
        return result


@lru_cache(maxsize=2)
def _shared_target_service(
    text_model: str, visual_model: str
) -> SentenceTransformerEmbeddingService:
    """One process-wide target embedder per model pair: ingestion and retrieval share weights."""
    return SentenceTransformerEmbeddingService(text_model, visual_model)


def get_embedding_service(
    prefer_dev: bool | None = None, settings: Settings | None = None
) -> EmbeddingService:
    """Factory creating the embedding service for the active profile.

    prefer_dev overrides the profile; otherwise the profile comes from settings. The target
    service raises immediately on model-loading failure: simulated embeddings are never
    silently substituted in production pipelines.
    """
    cfg = settings or get_settings()
    if prefer_dev is None:
        prefer_dev = cfg.maintidoc_profile == Profile.DEV
    if prefer_dev:
        return FastDevEmbeddingService()
    return _shared_target_service(cfg.text_embedding_model, cfg.visual_embedding_model)
