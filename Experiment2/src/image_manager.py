"""Image library indexing, text-to-image semantic retrieval, and grid visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from src.config import SUPPORTED_IMAGE_EXTENSIONS
from src.vector_store import VectorStore


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


class ImageManager:
    """High-level manager for CLIP-based local image indexing and text-to-image search."""

    def __init__(self, vector_store: VectorStore, image_embedder: Any) -> None:
        self.store = vector_store
        self.embedder = image_embedder

    def index_images(
        self,
        dir_path: str | Path,
        batch_size: int = 16,
        show_progress: bool = False,
    ) -> dict[str, Any]:
        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {root}")

        candidates = sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

        valid_paths: list[Path] = []
        skipped = 0
        errors: list[str] = []

        for img_path in candidates:
            if _is_valid_image(img_path):
                valid_paths.append(img_path)
            else:
                skipped += 1
                errors.append(f"{img_path.name}: corrupted or unreadable image")

        indexed = 0
        ranges = range(0, len(valid_paths), batch_size)
        if show_progress and valid_paths:
            from tqdm import tqdm

            ranges = tqdm(list(ranges), desc="Indexing images", unit="batch")

        for start in ranges:
            batch = valid_paths[start : start + batch_size]
            embeddings = self.embedder.encode_images(batch)
            indexed += self.store.upsert_images(batch, embeddings)

        return {
            "total_found": len(candidates),
            "indexed": indexed,
            "skipped": skipped,
            "errors": errors,
        }

    def search_image(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Image search query cannot be empty.")
        query_vec = self.embedder.encode_text_query(query.strip())
        return self.store.query_images(query_vec, n_results=top_k)

    def save_results_grid(
        self,
        query: str,
        results: list[dict[str, Any]],
        output_path: str | Path,
    ) -> Path:
        """Render top matched images with scores into a crisp summary PNG."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = max(1, len(results))
        cols = min(4, n)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows))
        if rows == 1 and cols == 1:
            axes_list = [axes]
        else:
            axes_list = list(axes.flat)

        for ax in axes_list:
            ax.axis("off")

        for idx, (ax, item) in enumerate(zip(axes_list, results), start=1):
            img_path = Path(item["file_path"])
            if img_path.exists():
                with Image.open(img_path) as im:
                    ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"#{idx} {item['filename']}\nScore: {item['score']:.4f}",
                fontsize=10,
                pad=6,
            )

        fig.suptitle(f'Text-to-Image Query: "{query}"', fontsize=13, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(str(out), dpi=160, facecolor="white")
        plt.close(fig)
        return out
