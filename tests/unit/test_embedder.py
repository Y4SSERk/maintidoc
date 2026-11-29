"""Unit tests for embedding services."""

from __future__ import annotations

import importlib.util
import math

import pytest

from maintidoc.ingestion.embedder import FastDevEmbeddingService

# These tests exercise the real TARGET model stack; CI installs no `ml` extra.
requires_ml = pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None
    or importlib.util.find_spec("torch") is None,
    reason="needs the `ml` extra (sentence-transformers, torch)",
)


@pytest.mark.unit
def test_fast_dev_embedding_dimension_and_norm() -> None:
    embedder = FastDevEmbeddingService()
    texts = ["Alarme AL-01 sur fabric A", "Controleur SAN-LAB 2000"]
    embeddings = embedder.embed_text(texts)

    assert len(embeddings) == 2
    for emb in embeddings:
        assert len(emb) == 1024
        norm = math.sqrt(sum(x * x for x in emb))
        assert pytest.approx(norm, rel=1e-3) == 1.0


@pytest.mark.unit
def test_fast_dev_embedding_deterministic() -> None:
    embedder = FastDevEmbeddingService()
    text = "Verification du disque B03 et code AL-02"
    emb1 = embedder.embed_text([text])[0]
    emb2 = embedder.embed_text([text])[0]
    assert emb1 == emb2


@pytest.mark.unit
def test_fast_dev_embedding_image() -> None:
    embedder = FastDevEmbeddingService()
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    embeddings = embedder.embed_image([fake_png])

    assert len(embeddings) == 1
    emb = embeddings[0]
    assert len(emb) == 1024
    norm = math.sqrt(sum(x * x for x in emb))
    assert pytest.approx(norm, rel=1e-3) == 1.0


@pytest.mark.unit
def test_fast_dev_embedding_text_for_visual() -> None:
    embedder = FastDevEmbeddingService()
    text = "schema logique architecture SAN FIG-01"
    vis_emb = embedder.embed_text_for_visual([text])[0]
    text_emb = embedder.embed_text([text])[0]

    assert len(vis_emb) == 1024
    norm = math.sqrt(sum(x * x for x in vis_emb))
    assert pytest.approx(norm, rel=1e-3) == 1.0

    # Ensure separate space salts differentiate text space from visual space
    assert vis_emb != text_emb


@pytest.mark.unit
def test_fast_dev_embedding_empty_batches() -> None:
    embedder = FastDevEmbeddingService()
    assert embedder.embed_text([]) == []
    assert embedder.embed_image([]) == []
    assert embedder.embed_text_for_visual([]) == []


@pytest.mark.unit
def test_embedding_factory_profile_selection() -> None:
    from maintidoc.ingestion.embedder import (
        FastDevEmbeddingService,
        SentenceTransformerEmbeddingService,
        get_embedding_service,
    )

    dev_svc = get_embedding_service(prefer_dev=True)
    assert isinstance(dev_svc, FastDevEmbeddingService)
    assert dev_svc.profile_name == "dev"

    target_svc = get_embedding_service(prefer_dev=False)
    assert isinstance(target_svc, SentenceTransformerEmbeddingService)
    assert target_svc.profile_name == "target"


@pytest.mark.unit
def test_target_embedding_service_empty_batches() -> None:
    from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService()
    # When empty list is passed, no model calls should be made and empty list returned
    assert svc.embed_text([]) == []
    assert svc.embed_image([]) == []
    assert svc.embed_text_for_visual([]) == []


@pytest.mark.unit
def test_target_embedding_service_dimension_mismatch_raises() -> None:
    from unittest.mock import MagicMock

    import numpy as np

    from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(target_dim=1024)
    # Mock text model returning 768 dimensions instead of 1024
    mock_model = MagicMock()
    mock_model.encode.return_value = [np.ones(768, dtype=np.float32)]
    svc._text_model = mock_model

    with pytest.raises(ValueError, match="Embedding dimension mismatch: expected 1024, got 768"):
        svc.embed_text(["test text"])


@pytest.mark.unit
def test_target_embedding_service_zero_norm_raises() -> None:
    from unittest.mock import MagicMock

    import numpy as np

    from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(target_dim=1024)
    mock_model = MagicMock()
    mock_model.encode.return_value = [np.zeros(1024, dtype=np.float32)]
    svc._text_model = mock_model

    with pytest.raises(ValueError, match="Zero-norm embedding vector encountered"):
        svc.embed_text(["zero text"])


@pytest.mark.unit
def test_target_embedding_service_image_rgb_conversion() -> None:
    from io import BytesIO
    from unittest.mock import MagicMock

    import numpy as np
    from PIL import Image

    from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(target_dim=1024)
    mock_visual = MagicMock()
    # Mock returns valid 1024-dim vector
    mock_visual.encode.return_value = [np.ones(1024, dtype=np.float32)]
    svc._visual_model = mock_visual

    # Create grayscale image in memory
    buf = BytesIO()
    img = Image.new("L", (10, 10), color=128)
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    result = svc.embed_image([img_bytes])
    assert len(result) == 1
    assert len(result[0]) == 1024

    # Verify visual model received Image converted to RGB mode
    encoded_images = mock_visual.encode.call_args[0][0]
    assert len(encoded_images) == 1
    assert encoded_images[0].mode == "RGB"


@pytest.mark.unit
@requires_ml
def test_target_embedding_service_model_loading_failure_not_silent() -> None:
    from unittest.mock import patch

    from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(text_model_name="nonexistent/model")

    with (
        patch(
            "sentence_transformers.SentenceTransformer", side_effect=RuntimeError("Model not found")
        ),
        pytest.raises(RuntimeError, match="Model not found"),
    ):
        svc.embed_text(["trigger load failure"])


@pytest.mark.unit
@requires_ml
def test_target_embedding_service_visual_model_failure_not_silent() -> None:
    from io import BytesIO
    from unittest.mock import patch

    from PIL import Image

    from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(visual_model_name="nonexistent/visual_model")

    buf = BytesIO()
    Image.new("RGB", (5, 5)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    with patch(
        "sentence_transformers.SentenceTransformer",
        side_effect=RuntimeError("Visual model download failed"),
    ):
        with pytest.raises(RuntimeError, match="Visual model download failed"):
            svc.embed_image([img_bytes])

        with pytest.raises(RuntimeError, match="Visual model download failed"):
            svc.embed_text_for_visual(["trigger query"])
