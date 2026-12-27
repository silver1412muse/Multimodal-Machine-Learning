"""Persistent ChromaDB vector store for paper chunks and images."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings


def _chromadb_safe_path(path: Path) -> str:
    """Return an ASCII-safe path for ChromaDB's native HNSW reader on Windows."""
    raw = str(path)
    if raw.isascii():
        return raw
    try:
        rel = os.path.relpath(path)
        if rel.isascii():
            return rel
    except ValueError:
        pass
    if os.name == "nt":
        buf = ctypes.create_unicode_buffer(512)
        if ctypes.windll.kernel32.GetShortPathNameW(str(path.resolve()), buf, len(buf)):
            if buf.value and buf.value.isascii():
                return buf.value
    return raw


def _canonical_path(path: str | Path) -> str:
    raw = str(path)
    p = Path(raw)
    if p.exists():
        return str(p.resolve())
    return raw


def _make_id(prefix: str, key: str, idx: int | None = None) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
    if idx is None:
        return f"{prefix}_{digest}"
    return f"{prefix}_{digest}_{idx:04d}"


class VectorStore:
    """ChromaDB wrapper managing 'papers' and 'images' cosine-space collections."""

    def __init__(self, persist_dir: str | Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        safe_path = _chromadb_safe_path(self.persist_dir)
        self._client = chromadb.PersistentClient(
            path=safe_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self.papers = self._client.get_or_create_collection(
            name="papers",
            metadata={"hnsw:space": "cosine"},
        )
        self.images = self._client.get_or_create_collection(
            name="images",
            metadata={"hnsw:space": "cosine"},
        )

    def delete_paper_by_path(self, file_path: str | Path) -> int:
        canonical = _canonical_path(file_path)
        existing = self.papers.get(where={"file_path": canonical}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self.papers.delete(ids=ids)
        return len(ids)

    def upsert_paper_chunks(
        self,
        file_path: str | Path,
        title: str,
        chunks: list[tuple[int, str]],
        embeddings: list[list[float]],
        topic: str = "",
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not chunks:
            return 0

        canonical = _canonical_path(file_path)
        filename = Path(canonical).name
        self.delete_paper_by_path(canonical)

        ids = [_make_id("paper", canonical, i) for i in range(len(chunks))]
        documents = [text for _, text in chunks]
        metadatas = [
            {
                "file_path": canonical,
                "filename": filename,
                "title": title,
                "topic": topic,
                "page_number": int(page_num),
                "chunk_index": i,
            }
            for i, (page_num, _) in enumerate(chunks)
        ]

        self.papers.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(ids)

    def update_paper_path(
        self,
        old_path: str | Path,
        new_path: str | Path,
        topic: str | None = None,
    ) -> int:
        old_canonical = _canonical_path(old_path)
        new_canonical = _canonical_path(new_path)
        existing = self.papers.get(
            where={"file_path": old_canonical},
            include=["documents", "embeddings", "metadatas"],
        )
        old_ids = existing.get("ids") or []
        if not old_ids:
            return 0

        docs = existing["documents"]
        embs = existing["embeddings"]
        metas = existing["metadatas"]

        new_filename = Path(new_canonical).name
        new_ids: list[str] = []
        new_metas: list[dict[str, Any]] = []
        for idx, meta in enumerate(metas):
            updated_meta = dict(meta)
            updated_meta["file_path"] = new_canonical
            updated_meta["filename"] = new_filename
            if topic is not None:
                updated_meta["topic"] = topic
            chunk_idx = int(updated_meta.get("chunk_index", idx))
            new_ids.append(_make_id("paper", new_canonical, chunk_idx))
            new_metas.append(updated_meta)

        self.papers.delete(ids=old_ids)
        self.papers.upsert(
            ids=new_ids,
            documents=docs,
            embeddings=embs,
            metadatas=new_metas,
        )
        return len(new_ids)

    def query_papers(
        self,
        query_embedding: list[float],
        n_results: int = 20,
    ) -> list[dict[str, Any]]:
        count = self.papers.count()
        if count == 0:
            return []
        k = min(n_results, count)
        res = self.papers.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append(
                {
                    "file_path": meta["file_path"],
                    "filename": meta["filename"],
                    "title": meta.get("title", ""),
                    "topic": meta.get("topic", ""),
                    "page_number": int(meta.get("page_number", 1)),
                    "text": doc,
                    "score": float(1.0 - dist),
                }
            )
        return hits

    def upsert_images(
        self,
        file_paths: list[str | Path],
        embeddings: list[list[float]],
    ) -> int:
        if len(file_paths) != len(embeddings):
            raise ValueError("file_paths and embeddings length mismatch")
        if not file_paths:
            return 0

        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []
        documents: list[str] = []
        for fp in file_paths:
            canonical = _canonical_path(fp)
            fname = Path(canonical).name
            ids.append(_make_id("img", canonical))
            documents.append(fname)
            metadatas.append({"file_path": canonical, "filename": fname})

        self.images.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(ids)

    def query_images(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict[str, Any]]:
        count = self.images.count()
        if count == 0:
            return []
        k = min(n_results, count)
        res = self.images.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["metadatas", "distances"],
        )
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for meta, dist in zip(metas, dists):
            hits.append(
                {
                    "file_path": meta["file_path"],
                    "filename": meta["filename"],
                    "score": float(1.0 - dist),
                }
            )
        return hits

    def get_stats(self) -> dict[str, int]:
        chunk_count = self.papers.count()
        unique_papers: set[str] = set()
        if chunk_count > 0:
            data = self.papers.get(include=["metadatas"])
            for meta in data.get("metadatas") or []:
                if meta and "file_path" in meta:
                    unique_papers.add(meta["file_path"])
        return {
            "papers": len(unique_papers),
            "paper_chunks": chunk_count,
            "images": self.images.count(),
        }
