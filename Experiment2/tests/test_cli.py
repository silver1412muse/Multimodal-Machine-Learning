"""End-to-end CLI tests for main.py using deterministic offline embedders."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image

import main as cli_main
from tests.test_image_manager import ColorImageTextEmbedder
from tests.test_paper_manager import KeywordTextEmbedder


def _make_pdf(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _make_img(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return path


def test_cli_full_workflow_all_six_commands(tmp_path: Path, capsys) -> None:
    db_dir = tmp_path / "chroma_db"
    papers_dir = tmp_path / "papers"
    imgs_dir = tmp_path / "imgs"
    single_pdf = tmp_path / "single" / "ppo.pdf"

    _make_pdf(papers_dir / "resnet.pdf", "Deep Residual Learning for image recognition and vision detection.")
    _make_pdf(papers_dir / "transformer.pdf", "Attention Is All You Need transformer language model.")
    _make_pdf(single_pdf, "Proximal Policy Optimization reinforcement learning agent reward.")

    _make_img(imgs_dir / "sunset.jpg", (235, 30, 20))
    _make_img(imgs_dir / "grass.jpg", (20, 230, 30))

    text_emb = KeywordTextEmbedder()
    img_emb = ColorImageTextEmbedder()

    # 1. index_papers
    rc = cli_main.run_cli(
        ["--db-dir", str(db_dir), "index_papers", str(papers_dir)],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc == 0

    # 2. search_paper (unquoted multi-word query)
    rc = cli_main.run_cli(
        ["--db-dir", str(db_dir), "search_paper", "transformer", "attention", "language"],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "transformer.pdf" in out

    # 2b. search_paper --files-only
    rc = cli_main.run_cli(
        ["--db-dir", str(db_dir), "search_paper", "transformer language", "--files-only"],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "transformer.pdf" in out

    # 3. add_paper
    rc = cli_main.run_cli(
        ["--db-dir", str(db_dir), "add_paper", str(single_pdf), "--topics", "CV,NLP,RL"],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc == 0
    assert (tmp_path / "single" / "RL" / "ppo.pdf").exists()

    # 4. organize_papers
    rc = cli_main.run_cli(
        ["--db-dir", str(db_dir), "organize_papers", str(papers_dir), "--topics", "CV,NLP,RL"],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc == 0
    assert (papers_dir / "CV" / "resnet.pdf").exists()
    assert (papers_dir / "NLP" / "transformer.pdf").exists()

    # 5. index_images
    rc = cli_main.run_cli(
        ["--db-dir", str(db_dir), "index_images", str(imgs_dir)],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc == 0

    # 6. search_image
    rc = cli_main.run_cli(
        ["--db-dir", str(db_dir), "search_image", "海边的日落"],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "sunset.jpg" in out


def test_cli_returns_nonzero_on_invalid_paths_or_empty_topics(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_db"
    text_emb = KeywordTextEmbedder()
    img_emb = ColorImageTextEmbedder()

    rc1 = cli_main.run_cli(
        ["--db-dir", str(db_dir), "index_papers", str(tmp_path / "does_not_exist")],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc1 != 0

    pdf = _make_pdf(tmp_path / "a.pdf", "sample paper")
    rc2 = cli_main.run_cli(
        ["--db-dir", str(db_dir), "add_paper", str(pdf), "--topics", " , "],
        text_embedder=text_emb,
        image_embedder=img_emb,
    )
    assert rc2 != 0
