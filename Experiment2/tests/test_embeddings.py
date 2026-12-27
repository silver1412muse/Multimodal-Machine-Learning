"""Unit tests for embedding wrapper utilities and lazy loading."""

from __future__ import annotations

import math

import numpy as np

from src.embeddings import ImageTextEmbedder, TextEmbedder, l2_normalize


def test_l2_normalize_produces_unit_vectors() -> None:
    raw = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(raw)

    assert math.isclose(normed[0][0], 0.6, rel_tol=1e-5)
    assert math.isclose(normed[0][1], 0.8, rel_tol=1e-5)
    assert normed[1] == [0.0, 0.0]


def test_embedders_lazy_load_on_init() -> None:
    text_emb = TextEmbedder(model_name="dummy-model")
    img_emb = ImageTextEmbedder(image_model_name="dummy-clip", text_model_name="dummy-multi")

    assert text_emb._model is None
    assert img_emb._image_model is None
    assert img_emb._text_model is None


def test_encode_empty_lists_returns_empty_without_loading_model() -> None:
    text_emb = TextEmbedder(model_name="nonexistent-local-model")
    img_emb = ImageTextEmbedder(image_model_name="nonexistent-a", text_model_name="nonexistent-b")

    assert text_emb.encode_texts([]) == []
    assert img_emb.encode_images([]) == []
    assert text_emb._model is None
    assert img_emb._image_model is None
