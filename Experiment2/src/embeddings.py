"""Lazy-loaded CPU text and multimodal (CLIP) embedding wrappers."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from PIL import Image

from src.config import (
    DEFAULT_CLIP_IMAGE_MODEL,
    DEFAULT_CLIP_TEXT_MODEL,
    DEFAULT_TEXT_MODEL,
)


def l2_normalize(vectors: np.ndarray) -> list[list[float]]:
    """L2-normalize a 2D array of vectors safely (zero rows stay zero)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe_norms
    return normalized.tolist()


class TextEmbedder:
    """SentenceTransformers multilingual text embedding model (lazy-loaded)."""

    def __init__(self, model_name: str = DEFAULT_TEXT_MODEL, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return l2_normalize(vecs)

    def encode_query(self, query: str) -> list[float]:
        return self.encode_texts([query], batch_size=1)[0]


class ImageTextEmbedder:
    """CLIP ViT-B-32 image encoder + aligned multilingual text encoder (lazy-loaded)."""

    def __init__(
        self,
        image_model_name: str = DEFAULT_CLIP_IMAGE_MODEL,
        text_model_name: str = DEFAULT_CLIP_TEXT_MODEL,
        device: str = "cpu",
    ) -> None:
        self.image_model_name = image_model_name
        self.text_model_name = text_model_name
        self.device = device
        self._image_model = None
        self._text_model = None

    def _get_image_model(self):
        if self._image_model is None:
            from sentence_transformers import SentenceTransformer

            self._image_model = SentenceTransformer(self.image_model_name, device=self.device)
        return self._image_model

    def _get_text_model(self):
        if self._text_model is None:
            from sentence_transformers import SentenceTransformer

            if self.text_model_name == self.image_model_name:
                self._text_model = self._get_image_model()
            else:
                self._text_model = SentenceTransformer(self.text_model_name, device=self.device)
        return self._text_model

    def encode_images(self, image_paths: list[Path], batch_size: int = 16) -> list[list[float]]:
        if not image_paths:
            return []
        model = self._get_image_model()
        all_vectors: list[list[float]] = []

        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            pil_images: list[Image.Image] = []
            try:
                for p in batch_paths:
                    with Image.open(p) as im:
                        pil_images.append(im.convert("RGB"))
                vecs = model.encode(
                    pil_images,
                    batch_size=len(pil_images),
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
                all_vectors.extend(l2_normalize(vecs))
            finally:
                for im in pil_images:
                    im.close()
        return all_vectors

    def encode_text_query(self, query: str) -> list[float]:
        model = self._get_text_model()
        vecs = model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return l2_normalize(vecs)[0]
