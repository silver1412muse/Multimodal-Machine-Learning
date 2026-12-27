"""PDF text extraction and page-aware chunking utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_MAX_PAGES


class PDFExtractionError(Exception):
    """Raised when a PDF file cannot be opened or parsed."""


@dataclass
class PageChunk:
    page_number: int
    chunk_index: int
    text: str


@dataclass
class PaperContent:
    file_path: Path
    title: str
    page_count: int
    pages: list[tuple[int, str]]
    summary_text: str


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


_BOILERPLATE_PREFIXES = (
    "arxiv:",
    "published",
    "preprint",
    "provided proper attribution",
    "reproduce the tables",
    "copyright",
    "permission",
    "proceedings of",
    "under review",
    "accepted at",
    "ieee",
    "©",
)


def _extract_largest_font_title(doc: pymupdf.Document) -> str:
    if len(doc) == 0:
        return ""
    page = doc[0]
    page_height = page.rect.height or 800.0
    blocks = page.get_text("dict").get("blocks", [])
    candidates: list[tuple[float, float, str]] = []

    for block in blocks:
        if block.get("type") != 0:
            continue
        bbox = block.get("bbox", (0, 0, 0, 0))
        if bbox[1] > page_height * 0.55:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(sp.get("text", "") for sp in spans)
            line_text = re.sub(r"\s+", " ", line_text).strip()
            lower = line_text.lower()
            if len(line_text) < 4:
                continue
            if lower.startswith(_BOILERPLATE_PREFIXES):
                continue
            if "hereby grants permission" in lower or "solely for use in" in lower:
                continue
            max_size = max((float(sp.get("size", 0.0)) for sp in spans), default=0.0)
            y0 = float(line.get("bbox", bbox)[1])
            candidates.append((max_size, y0, line_text))

    if not candidates:
        return ""

    top_size = max(c[0] for c in candidates)
    title_lines = [
        text
        for size, _, text in sorted(candidates, key=lambda item: item[1])
        if size >= top_size - 1.2
    ]
    combined = re.sub(r"\s+", " ", " ".join(title_lines[:3])).strip()
    return combined[:180]


def _infer_title(doc: pymupdf.Document, pages: list[tuple[int, str]], path: Path) -> str:
    meta_title = (doc.metadata or {}).get("title", "") or ""
    meta_title = re.sub(r"\s+", " ", meta_title).strip()
    if len(meta_title) >= 4 and meta_title.lower() not in {"untitled", "document", "none"}:
        if not meta_title.lower().endswith(".pdf"):
            return meta_title

    visual_title = _extract_largest_font_title(doc)
    if len(visual_title) >= 4:
        return visual_title

    if pages:
        for line in pages[0][1].splitlines():
            candidate = line.strip()
            lower = candidate.lower()
            if len(candidate) < 4:
                continue
            if lower.startswith(_BOILERPLATE_PREFIXES):
                continue
            if "hereby grants permission" in lower or "solely for use in" in lower:
                continue
            return candidate[:160]
    return path.stem


def _build_summary_text(title: str, pages: list[tuple[int, str]]) -> str:
    if not pages:
        return ""
    lead_pages = "\n".join(text for _, text in pages[:2])
    match = re.search(r"\babstract\b[\s:.\-—]*", lead_pages, flags=re.IGNORECASE)
    if match:
        abstract_body = lead_pages[match.end() :].strip()
        if len(abstract_body) >= 40:
            return f"{title}. {abstract_body}"[:1800].strip()
    return f"{title}. {lead_pages}"[:1800].strip()


def extract_paper_content(
    pdf_path: str | Path,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> PaperContent:
    """Extract cleaned per-page text, title, and summary snippet from a PDF."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise PDFExtractionError(f"PDF file not found: {path}")

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise PDFExtractionError(f"Failed to open PDF {path}: {exc}") from exc

    try:
        total_pages = len(doc)
        limit = min(total_pages, max_pages) if max_pages and max_pages > 0 else total_pages
        pages: list[tuple[int, str]] = []
        for idx in range(limit):
            raw = doc[idx].get_text("text") or ""
            cleaned = _clean_text(raw)
            if cleaned:
                pages.append((idx + 1, cleaned))

        title = _infer_title(doc, pages, path)
    except Exception as exc:
        raise PDFExtractionError(f"Failed to read pages from {path}: {exc}") from exc
    finally:
        doc.close()

    summary_text = _build_summary_text(title, pages)

    return PaperContent(
        file_path=path,
        title=title,
        page_count=total_pages,
        pages=pages,
        summary_text=summary_text,
    )


def chunk_paper_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[PageChunk]:
    """Split per-page text into overlapping chunks while preserving page numbers."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    effective_overlap = max(0, min(overlap, chunk_size - 1))

    chunks: list[PageChunk] = []
    chunk_index = 0

    for page_num, text in pages:
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            continue
        if len(normalized) <= chunk_size:
            chunks.append(PageChunk(page_number=page_num, chunk_index=chunk_index, text=normalized))
            chunk_index += 1
            continue

        start = 0
        n = len(normalized)
        while start < n:
            end = min(n, start + chunk_size)
            if end < n:
                space_pos = normalized.rfind(" ", start + chunk_size // 2, end)
                if space_pos > start:
                    end = space_pos
            piece = normalized[start:end].strip()
            if piece:
                chunks.append(PageChunk(page_number=page_num, chunk_index=chunk_index, text=piece))
                chunk_index += 1
            if end >= n:
                break
            next_start = max(start + 1, end - effective_overlap)
            if next_start < n and normalized[next_start - 1] != " ":
                space_after = normalized.find(" ", next_start, end)
                if space_after != -1:
                    next_start = space_after + 1
            start = next_start

    return chunks
