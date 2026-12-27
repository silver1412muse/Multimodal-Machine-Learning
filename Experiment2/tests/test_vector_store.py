"""Unit tests for ChromaDB persistent vector store."""

from __future__ import annotations

from pathlib import Path

from src.vector_store import VectorStore


def test_upsert_and_query_papers_returns_ranked_chunks(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "db")

    store.upsert_paper_chunks(
        file_path="/papers/cv_resnet.pdf",
        title="Deep Residual Learning",
        chunks=[(1, "Residual learning framework for image recognition.")],
        embeddings=[[1.0, 0.0, 0.0]],
        topic="CV",
    )
    store.upsert_paper_chunks(
        file_path="/papers/nlp_transformer.pdf",
        title="Attention Is All You Need",
        chunks=[
            (1, "Transformer relies entirely on self-attention."),
            (2, "Multi-head attention allows attending to different subspaces."),
        ],
        embeddings=[[0.0, 1.0, 0.0], [0.05, 0.998, 0.0]],
        topic="NLP",
    )

    hits = store.query_papers(query_embedding=[0.0, 1.0, 0.0], n_results=3)

    assert len(hits) == 3
    assert hits[0]["file_path"] == "/papers/nlp_transformer.pdf"
    assert hits[0]["page_number"] == 1
    assert hits[0]["score"] > 0.95


def test_upsert_papers_is_idempotent(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "db")

    for _ in range(2):
        store.upsert_paper_chunks(
            file_path="/papers/bert.pdf",
            title="BERT",
            chunks=[(1, "Bidirectional encoder representations."), (2, "Masked language modeling.")],
            embeddings=[[0.0, 1.0, 0.0], [0.1, 0.99, 0.0]],
        )

    stats = store.get_stats()
    assert stats["paper_chunks"] == 2
    assert stats["papers"] == 1


def test_update_paper_path_syncs_metadata(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "db")
    old_path = "/messy/bert.pdf"
    new_path = "/messy/NLP/bert.pdf"

    store.upsert_paper_chunks(
        file_path=old_path,
        title="BERT",
        chunks=[(1, "Pre-training deep bidirectional transformers.")],
        embeddings=[[0.0, 1.0, 0.0]],
    )

    updated = store.update_paper_path(old_path, new_path, topic="NLP")
    assert updated == 1

    hits = store.query_papers(query_embedding=[0.0, 1.0, 0.0], n_results=5)
    assert len(hits) == 1
    assert hits[0]["file_path"] == new_path
    assert hits[0]["topic"] == "NLP"


def test_upsert_and_query_images_idempotent_and_ranked(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "db")

    for _ in range(2):
        store.upsert_images(
            file_paths=["/imgs/sunset.jpg", "/imgs/dog.jpg"],
            embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )

    assert store.get_stats()["images"] == 2
    hits = store.query_images(query_embedding=[0.99, 0.1, 0.0], n_results=2)
    assert hits[0]["file_path"] == "/imgs/sunset.jpg"
    assert hits[0]["score"] > hits[1]["score"]


def test_vector_store_persists_and_reloads_under_unicode_directory(tmp_path: Path) -> None:
    unicode_db = tmp_path / "多模态测试目录" / "chroma_db"
    store = VectorStore(unicode_db)
    chunks = [(1, f"transformer attention chunk {i}") for i in range(150)]
    embs = [[0.0, 1.0, 0.0] for _ in range(150)]
    store.upsert_paper_chunks("/papers/attn.pdf", "Attention", chunks, embs)
    del store

    reopened = VectorStore(unicode_db)
    assert reopened.get_stats()["paper_chunks"] == 150
    hits = reopened.query_papers([0.0, 1.0, 0.0], n_results=3)
    assert len(hits) == 3
