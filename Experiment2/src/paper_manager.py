"""Paper indexing, semantic search, and zero-shot topic classification/organization."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_MAX_PAGES, TOPIC_HINTS
from src.pdf_utils import PDFExtractionError, chunk_paper_pages, extract_paper_content
from src.vector_store import VectorStore


def parse_topics(topics_str: str) -> list[str]:
    """Parse comma-separated topics (supporting English and Chinese commas)."""
    raw_items = re.split(r"[,，;；]+", topics_str or "")
    topics: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            topics.append(cleaned)
            seen.add(cleaned)
    if not topics:
        raise ValueError("Topics list cannot be empty. Example: --topics 'CV,NLP,RL'")
    return topics


def expand_topic_prompt(topic: str) -> str:
    """Expand short topic acronyms into descriptive academic prompts for better alignment."""
    key = topic.strip().lower()
    if key in TOPIC_HINTS:
        return TOPIC_HINTS[key]
    return f"Academic research paper about {topic.strip()}"


def _sanitize_folder_name(topic: str) -> str:
    safe = re.sub(r'[<>:"/\\|?*]+', "_", topic.strip()).strip(" .")
    return safe or "Other"


def _dot(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


class PaperManager:
    """High-level manager for PDF paper indexing, search, classification, and organization."""

    def __init__(
        self,
        vector_store: VectorStore,
        text_embedder: Any,
        max_pages: int = DEFAULT_MAX_PAGES,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.store = vector_store
        self.embedder = text_embedder
        self.max_pages = max_pages
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _index_single_content(self, content, topic: str = "") -> int:
        chunks = chunk_paper_pages(
            content.pages,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode_texts(texts)
        chunk_tuples = [(c.page_number, c.text) for c in chunks]
        return self.store.upsert_paper_chunks(
            file_path=content.file_path,
            title=content.title,
            chunks=chunk_tuples,
            embeddings=embeddings,
            topic=topic,
        )

    def index_papers(self, dir_path: str | Path, show_progress: bool = False) -> dict[str, Any]:
        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Paper directory not found: {root}")

        pdf_files = sorted(p for p in root.rglob("*.pdf") if p.is_file())
        indexed = 0
        skipped = 0
        total_chunks = 0
        errors: list[str] = []

        iterator = pdf_files
        if show_progress:
            from tqdm import tqdm

            iterator = tqdm(pdf_files, desc="Indexing papers", unit="pdf")

        for pdf_path in iterator:
            try:
                content = extract_paper_content(pdf_path, max_pages=self.max_pages)
                if not content.pages:
                    skipped += 1
                    errors.append(f"{pdf_path.name}: no extractable text")
                    continue
                topic = ""
                if pdf_path.parent.resolve() != root.resolve():
                    topic = pdf_path.parent.name
                n_chunks = self._index_single_content(content, topic=topic)
                if n_chunks == 0:
                    skipped += 1
                    errors.append(f"{pdf_path.name}: produced zero chunks")
                else:
                    indexed += 1
                    total_chunks += n_chunks
            except PDFExtractionError as exc:
                skipped += 1
                errors.append(f"{pdf_path.name}: {exc}")

        return {
            "total_found": len(pdf_files),
            "indexed": indexed,
            "skipped": skipped,
            "total_chunks": total_chunks,
            "errors": errors,
        }

    def classify_paper(
        self,
        pdf_path: str | Path,
        topics: list[str],
        topic_vectors: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        if not topics:
            raise ValueError("At least one topic is required for classification.")

        content = extract_paper_content(pdf_path, max_pages=min(self.max_pages, 5))
        if not content.summary_text:
            raise PDFExtractionError(f"PDF contains no extractable text: {pdf_path}")

        if topic_vectors is None:
            prompts = [expand_topic_prompt(t) for t in topics]
            topic_vectors = self.embedder.encode_texts(prompts)

        paper_vec = self.embedder.encode_query(content.summary_text)
        scores = {topic: _dot(paper_vec, vec) for topic, vec in zip(topics, topic_vectors)}
        best_topic = max(scores, key=scores.get)
        return {
            "topic": best_topic,
            "score": scores[best_topic],
            "scores": scores,
            "title": content.title,
        }

    def _move_or_copy(self, src: Path, dest: Path, copy_only: bool = False) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        src_resolved = src.resolve()
        dest_resolved = dest.resolve()
        if src_resolved == dest_resolved:
            return dest_resolved

        final_dest = dest
        if final_dest.exists():
            stem, suffix = dest.stem, dest.suffix
            counter = 1
            while final_dest.exists():
                final_dest = dest.with_name(f"{stem}_{counter}{suffix}")
                counter += 1

        if copy_only:
            shutil.copy2(str(src_resolved), str(final_dest))
        else:
            shutil.move(str(src_resolved), str(final_dest))
        return final_dest.resolve()

    def add_paper(
        self,
        pdf_path: str | Path,
        topics: list[str],
        output_dir: str | Path | None = None,
        copy_only: bool = False,
        topic_vectors: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        src = Path(pdf_path)
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Paper file not found: {src}")

        src_resolved = src.resolve()
        cls_result = self.classify_paper(src_resolved, topics, topic_vectors=topic_vectors)
        best_topic = cls_result["topic"]
        folder_name = _sanitize_folder_name(best_topic)

        base_dir = Path(output_dir).resolve() if output_dir else src_resolved.parent
        dest_path = base_dir / folder_name / src_resolved.name
        final_dest = self._move_or_copy(src_resolved, dest_path, copy_only=copy_only)

        # Keep vector database synchronized with the final path on disk
        updated_chunks = 0
        if not copy_only:
            updated_chunks = self.store.update_paper_path(src_resolved, final_dest, topic=best_topic)
        if updated_chunks == 0:
            full_content = extract_paper_content(final_dest, max_pages=self.max_pages)
            if full_content.pages:
                self._index_single_content(full_content, topic=best_topic)

        return {
            "source_path": str(src_resolved),
            "dest_path": str(final_dest),
            "filename": final_dest.name,
            "title": cls_result["title"],
            "topic": best_topic,
            "score": cls_result["score"],
            "scores": cls_result["scores"],
        }

    def organize_papers(
        self,
        dir_path: str | Path,
        topics: list[str],
        copy_only: bool = False,
        show_progress: bool = False,
    ) -> dict[str, Any]:
        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Paper directory not found: {root}")
        if not topics:
            raise ValueError("At least one topic is required for organization.")

        root_resolved = root.resolve()
        target_folders = {_sanitize_folder_name(t) for t in topics}

        # Collect PDFs directly in root or in non-topic subfolders
        candidates: list[Path] = []
        for pdf in sorted(root_resolved.rglob("*.pdf")):
            if not pdf.is_file():
                continue
            rel_parts = pdf.relative_to(root_resolved).parts
            if len(rel_parts) == 2 and rel_parts[0] in target_folders:
                continue
            candidates.append(pdf)

        prompts = [expand_topic_prompt(t) for t in topics]
        topic_vectors = self.embedder.encode_texts(prompts)

        organized = 0
        failed = 0
        by_topic: dict[str, list[str]] = {t: [] for t in topics}
        items: list[dict[str, Any]] = []
        errors: list[str] = []

        iterator = candidates
        if show_progress:
            from tqdm import tqdm

            iterator = tqdm(candidates, desc="Organizing papers", unit="pdf")

        for pdf in iterator:
            try:
                res = self.add_paper(
                    pdf,
                    topics=topics,
                    output_dir=root_resolved,
                    copy_only=copy_only,
                    topic_vectors=topic_vectors,
                )
                organized += 1
                by_topic.setdefault(res["topic"], []).append(res["filename"])
                items.append(res)
            except (PDFExtractionError, OSError) as exc:
                failed += 1
                errors.append(f"{pdf.name}: {exc}")

        return {
            "total_scanned": len(candidates),
            "organized": organized,
            "failed": failed,
            "by_topic": by_topic,
            "items": items,
            "errors": errors,
        }

    def search_paper(
        self,
        query: str,
        top_k: int = 5,
        files_only: bool = False,
    ) -> list[Any]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        query_vec = self.embedder.encode_query(query.strip())
        raw_hits = self.store.query_papers(query_vec, n_results=max(top_k * 10, 40))
        if not raw_hits:
            return []

        best_by_file: dict[str, dict[str, Any]] = {}
        for hit in raw_hits:
            fp = hit["file_path"]
            if fp not in best_by_file or hit["score"] > best_by_file[fp]["score"]:
                snippet = re.sub(r"\s+", " ", hit["text"]).strip()
                if len(snippet) > 260:
                    snippet = snippet[:257].rstrip() + "..."
                best_by_file[fp] = {
                    "file_path": fp,
                    "filename": hit["filename"],
                    "title": hit["title"],
                    "topic": hit["topic"],
                    "best_page": hit["page_number"],
                    "score": hit["score"],
                    "snippet": snippet,
                }

        ranked = sorted(best_by_file.values(), key=lambda x: x["score"], reverse=True)[:top_k]
        if files_only:
            return [item["file_path"] for item in ranked]
        return ranked
