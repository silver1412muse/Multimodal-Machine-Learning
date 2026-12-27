"""Unit tests for PaperManager indexing, semantic search, and auto-classification."""

from __future__ import annotations

import math
from pathlib import Path

import pymupdf
import pytest

from src.paper_manager import PaperManager, parse_topics
from src.vector_store import VectorStore


class KeywordTextEmbedder:
    """Deterministic keyword-projection embedder for fast offline unit tests."""

    AXES = (
        ("vision", "image", "detection", "segmentation", "pixel", "convolutional", "residual", "cv"),
        ("language", "transformer", "attention", "bert", "translation", "nlp", "text", "token"),
        ("reinforcement", "policy", "reward", "atari", "agent", "actor", "critic", "rl"),
        ("diffusion", "generative", "gan", "variational", "flow", "synthesis", "sampling"),
    )

    def _embed_one(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [
            float(sum(1 for kw in axis if kw in lower)) + 1e-4
            for axis in self.AXES
        ]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._embed_one(query)


def _make_pdf(path: Path, pages: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_parse_topics_handles_english_chinese_commas_and_rejects_empty() -> None:
    assert parse_topics("CV, NLP，RL , CV ") == ["CV", "NLP", "RL"]
    with pytest.raises(ValueError):
        parse_topics("  , ， ")


def test_index_papers_indexes_valid_and_skips_corrupt_or_empty(tmp_path: Path) -> None:
    papers_dir = tmp_path / "papers"
    _make_pdf(papers_dir / "resnet.pdf", ["Deep Residual Learning for image recognition and vision detection."])
    _make_pdf(papers_dir / "transformer.pdf", ["Attention Is All You Need for language transformer translation."])
    _make_pdf(papers_dir / "blank.pdf", [""])
    (papers_dir / "corrupt.pdf").write_bytes(b"corrupt data")
    (papers_dir / "readme.txt").write_text("ignore me", encoding="utf-8")

    store = VectorStore(tmp_path / "db")
    manager = PaperManager(store, KeywordTextEmbedder())

    report = manager.index_papers(papers_dir)

    assert report["indexed"] == 2
    assert report["skipped"] == 2
    assert store.get_stats()["papers"] == 2


def test_search_paper_deduplicates_files_and_supports_files_only(tmp_path: Path) -> None:
    papers_dir = tmp_path / "papers"
    _make_pdf(
        papers_dir / "transformer.pdf",
        [
            "Attention Is All You Need introduces the transformer language architecture.",
            "Multi-head self-attention processes language tokens in parallel.",
        ],
    )
    _make_pdf(
        papers_dir / "resnet.pdf",
        ["Deep Residual Learning improves image recognition and visual detection."],
    )

    store = VectorStore(tmp_path / "db")
    manager = PaperManager(store, KeywordTextEmbedder())
    manager.index_papers(papers_dir)

    results = manager.search_paper("transformer attention language architecture", top_k=2)
    assert len(results) == 2
    assert results[0]["filename"] == "transformer.pdf"
    assert results[0]["best_page"] in (1, 2)
    assert results[0]["snippet"]

    file_list = manager.search_paper("transformer attention language", top_k=2, files_only=True)
    assert file_list[0].endswith("transformer.pdf")
    assert len(file_list) == 2


def test_add_paper_classifies_moves_and_indexes(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    pdf = _make_pdf(
        inbox / "bert.pdf",
        ["BERT: Pre-training Deep Bidirectional Transformers for Language Understanding and NLP text tokens."],
    )
    store = VectorStore(tmp_path / "db")
    manager = PaperManager(store, KeywordTextEmbedder())

    result = manager.add_paper(pdf, topics=["CV", "NLP", "RL"])

    assert result["topic"] == "NLP"
    dest = Path(result["dest_path"])
    assert dest.exists()
    assert dest.parent.name == "NLP"
    assert not pdf.exists()

    hits = manager.search_paper("bidirectional transformer language", top_k=1)
    assert len(hits) == 1
    assert Path(hits[0]["file_path"]).resolve() == dest.resolve()


def test_add_paper_already_in_target_folder_is_noop(tmp_path: Path) -> None:
    nlp_dir = tmp_path / "library" / "NLP"
    pdf = _make_pdf(nlp_dir / "bert.pdf", ["BERT transformer language attention NLP."])
    store = VectorStore(tmp_path / "db")
    manager = PaperManager(store, KeywordTextEmbedder())

    result = manager.add_paper(pdf, topics=["CV", "NLP"], output_dir=tmp_path / "library")

    assert result["topic"] == "NLP"
    assert Path(result["dest_path"]).resolve() == pdf.resolve()
    assert pdf.exists()


def test_organize_papers_batch_archives_and_updates_index(tmp_path: Path) -> None:
    messy = tmp_path / "messy"
    _make_pdf(messy / "p1_cv.pdf", ["Mask R-CNN object detection and image segmentation for vision."])
    _make_pdf(messy / "p2_nlp.pdf", ["Attention Is All You Need transformer language translation."])
    _make_pdf(messy / "p3_rl.pdf", ["Proximal Policy Optimization reinforcement learning agent reward."])
    (messy / "broken.pdf").write_bytes(b"not a pdf")

    store = VectorStore(tmp_path / "db")
    manager = PaperManager(store, KeywordTextEmbedder())
    manager.index_papers(messy)

    summary = manager.organize_papers(messy, topics=["CV", "NLP", "RL"])

    assert summary["organized"] == 3
    assert summary["failed"] == 1
    assert (messy / "CV" / "p1_cv.pdf").exists()
    assert (messy / "NLP" / "p2_nlp.pdf").exists()
    assert (messy / "RL" / "p3_rl.pdf").exists()
    assert (messy / "broken.pdf").exists()

    hits = manager.search_paper("policy optimization reinforcement reward", top_k=1)
    assert Path(hits[0]["file_path"]).resolve() == (messy / "RL" / "p3_rl.pdf").resolve()
