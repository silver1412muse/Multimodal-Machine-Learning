"""Unit tests for ImageManager indexing, text-to-image search, and grid export."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

from src.image_manager import ImageManager
from src.vector_store import VectorStore


class ColorImageTextEmbedder:
    """Deterministic RGB-projection embedder for offline unit tests."""

    def encode_images(self, image_paths: list[Path]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for path in image_paths:
            with Image.open(path) as img:
                rgb = img.convert("RGB").resize((8, 8))
                pixels = list(rgb.get_flattened_data())
            r = sum(p[0] for p in pixels) / len(pixels) + 1e-4
            g = sum(p[1] for p in pixels) / len(pixels) + 1e-4
            b = sum(p[2] for p in pixels) / len(pixels) + 1e-4
            norm = math.sqrt(r * r + g * g + b * b)
            vectors.append([r / norm, g / norm, b / norm])
        return vectors

    def encode_text_query(self, query: str) -> list[float]:
        q = query.lower()
        r = 1.0 if any(k in q for k in ("red", "sunset", "红", "日落")) else 0.05
        g = 1.0 if any(k in q for k in ("green", "grass", "绿", "草地")) else 0.05
        b = 1.0 if any(k in q for k in ("blue", "ocean", "sea", "蓝", "海")) else 0.05
        norm = math.sqrt(r * r + g * g + b * b)
        return [r / norm, g / norm, b / norm]


def _save_solid_image(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color)
    img.save(path)
    return path


def test_index_images_skips_non_images_and_corrupt_files(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    _save_solid_image(img_dir / "red_sunset.jpg", (230, 30, 20))
    _save_solid_image(img_dir / "blue_ocean.png", (20, 40, 235))
    (img_dir / "corrupt.jpg").write_bytes(b"broken jpg bytes")
    (img_dir / "labels.txt").write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")

    store = VectorStore(tmp_path / "db")
    manager = ImageManager(store, ColorImageTextEmbedder())

    report = manager.index_images(img_dir)

    assert report["indexed"] == 2
    assert report["skipped"] == 1
    assert store.get_stats()["images"] == 2


def test_search_image_returns_ranked_matches_and_saves_grid(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    _save_solid_image(img_dir / "red_sunset.jpg", (240, 20, 20))
    _save_solid_image(img_dir / "green_grass.jpg", (20, 230, 20))
    _save_solid_image(img_dir / "blue_ocean.png", (20, 30, 240))

    store = VectorStore(tmp_path / "db")
    manager = ImageManager(store, ColorImageTextEmbedder())
    manager.index_images(img_dir)

    results = manager.search_image("蓝色的海", top_k=2)
    assert len(results) == 2
    assert results[0]["filename"] == "blue_ocean.png"
    assert results[0]["score"] > results[1]["score"]

    grid_out = tmp_path / "grid.png"
    manager.save_results_grid("蓝色的海", results, grid_out)
    assert grid_out.exists()
    with Image.open(grid_out) as grid_img:
        assert grid_img.width > 100 and grid_img.height > 100
