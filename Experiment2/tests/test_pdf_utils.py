"""Unit tests for PDF extraction and page-aware text chunking."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.pdf_utils import (
    PDFExtractionError,
    PageChunk,
    PaperContent,
    chunk_paper_pages,
    extract_paper_content,
)


def _create_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_extract_paper_content_reads_pages_and_title(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "transformer.pdf",
        [
            "Attention Is All You Need\nAbstract\nThe dominant sequence transduction models are based on attention.",
            "Section 2: Model Architecture\nThe Transformer follows an encoder-decoder structure with multi-head attention.",
            "Section 3: Experiments\nWe evaluate on WMT 2014 machine translation benchmarks.",
        ],
    )

    content = extract_paper_content(pdf_path)

    assert isinstance(content, PaperContent)
    assert content.page_count == 3
    assert len(content.pages) == 3
    assert "Attention Is All You Need" in content.title
    assert "encoder-decoder" in content.pages[1][1]
    assert "Attention Is All You Need" in content.summary_text


def test_extract_paper_content_respects_max_pages(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "long.pdf",
        [f"Page {i} content about neural networks." for i in range(1, 6)],
    )

    content = extract_paper_content(pdf_path, max_pages=2)

    assert content.page_count == 5
    assert [p for p, _ in content.pages] == [1, 2]


def test_chunk_paper_pages_preserves_page_numbers_and_overlap() -> None:
    page1 = " ".join(f"word{i}" for i in range(150))
    page2 = "Second page mentions diffusion probabilistic models."

    chunks = chunk_paper_pages([(1, page1), (2, page2)], chunk_size=250, overlap=50)

    assert len(chunks) >= 3
    assert all(isinstance(c, PageChunk) for c in chunks)
    page1_chunks = [c for c in chunks if c.page_number == 1]
    page2_chunks = [c for c in chunks if c.page_number == 2]
    assert len(page1_chunks) >= 2
    assert len(page2_chunks) == 1
    assert "diffusion" in page2_chunks[0].text
    # Adjacent chunks on page 1 should overlap
    tail_words = set(page1_chunks[0].text.split()[-8:])
    head_words = set(page1_chunks[1].text.split()[:15])
    assert tail_words & head_words


def test_extract_paper_content_handles_empty_pdf_gracefully(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "blank.pdf", ["", ""])

    content = extract_paper_content(pdf_path)

    assert content.pages == []
    assert content.summary_text == ""


def test_extract_paper_content_raises_on_corrupt_pdf(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf binary payload")

    with pytest.raises(PDFExtractionError):
        extract_paper_content(bad_pdf)


def test_extract_paper_content_skips_permission_banner_in_title(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 40), "Provided proper attribution is provided, Google hereby grants permission to", fontsize=8)
    page.insert_text((72, 52), "reproduce the tables and figures in this paper solely for use in scholarly works.", fontsize=8)
    page.insert_text((72, 100), "Attention Is All You Need", fontsize=18)
    page.insert_text((72, 130), "Ashish Vaswani, Noam Shazeer, Google Brain", fontsize=10)
    page.insert_text((72, 170), "Abstract\nThe dominant sequence transduction models are based on attention.", fontsize=10)
    pdf_path = tmp_path / "attn.pdf"
    doc.save(pdf_path)
    doc.close()

    content = extract_paper_content(pdf_path)

    assert content.title == "Attention Is All You Need"
    assert content.summary_text.startswith("Attention Is All You Need")
    assert "dominant sequence transduction" in content.summary_text
    assert "Ashish Vaswani" not in content.summary_text
