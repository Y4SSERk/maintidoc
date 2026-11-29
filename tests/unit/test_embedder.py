"""Unit tests for embedding services."""

from __future__ import annotations

import pytest

from maintidoc.ingestion import embedder as embedder_mod
from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService


@pytest.mark.unit
def test_factory_returns_shared_service_for_configured_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    monkeypatch.setattr(embedder_mod, "_check_ram", lambda **_: None)
    embedder_mod._shared_service.cache_clear()
    settings = MagicMock(text_embedding_model="BAAI/bge-m3", visual_embedding_model="jina/x")
    try:
        svc = embedder_mod.get_embedding_service(settings)
        assert isinstance(svc, SentenceTransformerEmbeddingService)
        assert svc.model_id == "BAAI/bge-m3|jina/x"
        assert embedder_mod.get_embedding_service(settings) is svc  # weights loaded once
    finally:
        embedder_mod._shared_service.cache_clear()


@pytest.mark.unit
def test_embedding_service_empty_batches() -> None:
    from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService()
    # When empty list is passed, no model calls should be made and empty list returned
    assert svc.embed_text([]) == []
    assert svc.embed_image([]) == []
    assert svc.embed_text_for_visual([]) == []


@pytest.mark.unit
def test_embedding_service_dimension_mismatch_raises() -> None:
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
def test_embedding_service_zero_norm_raises() -> None:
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
def test_embedding_service_image_rgb_conversion() -> None:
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
def test_embedding_service_model_loading_failure_not_silent() -> None:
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
def test_embedding_service_visual_model_failure_not_silent() -> None:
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
