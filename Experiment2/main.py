"""Unified CLI entry point for the Local Multimodal AI Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from src.config import (
    DEFAULT_CLIP_IMAGE_MODEL,
    DEFAULT_CLIP_TEXT_MODEL,
    DEFAULT_DB_DIR,
    DEFAULT_MAX_PAGES,
    DEFAULT_TEXT_MODEL,
)
from src.embeddings import ImageTextEmbedder, TextEmbedder
from src.image_manager import ImageManager
from src.paper_manager import PaperManager, parse_topics
from src.pdf_utils import PDFExtractionError
from src.vector_store import VectorStore


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--db-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help=f"ChromaDB persistence directory (default: {DEFAULT_DB_DIR})",
    )

    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Local Multimodal AI Agent for Intelligent Paper & Image Management",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_DB_DIR,
        help=f"ChromaDB persistence directory (default: {DEFAULT_DB_DIR})",
    )
    parser.add_argument(
        "--text-model",
        type=str,
        default=DEFAULT_TEXT_MODEL,
        help="SentenceTransformers model for paper embeddings",
    )
    parser.add_argument(
        "--clip-image-model",
        type=str,
        default=DEFAULT_CLIP_IMAGE_MODEL,
        help="CLIP model for image embeddings",
    )
    parser.add_argument(
        "--clip-text-model",
        type=str,
        default=DEFAULT_CLIP_TEXT_MODEL,
        help="Aligned multilingual text model for text-to-image queries",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. index_papers
    p_idx_papers = sub.add_parser(
        "index_papers",
        parents=[common],
        help="Scan a directory of PDF papers and index them into ChromaDB",
    )
    p_idx_papers.add_argument("dir_path", type=Path, help="Directory containing PDF papers")
    p_idx_papers.add_argument(
        "--max-pages",
        type=int,
        default=DEFAULT_MAX_PAGES,
        help=f"Max pages to parse per PDF (default: {DEFAULT_MAX_PAGES})",
    )

    # 2. index_images
    p_idx_images = sub.add_parser(
        "index_images",
        parents=[common],
        help="Scan a directory of images and index CLIP embeddings into ChromaDB",
    )
    p_idx_images.add_argument("dir_path", type=Path, help="Directory containing image files")

    # 3. add_paper
    p_add = sub.add_parser(
        "add_paper",
        parents=[common],
        help="Classify a single PDF paper by topic, move it into a subfolder, and index it",
    )
    p_add.add_argument("path", type=Path, help="Path to a PDF paper")
    p_add.add_argument(
        "--topics",
        type=str,
        required=True,
        help='Comma-separated topic labels, e.g. "CV,NLP,RL"',
    )
    p_add.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base output directory for topic subfolders (default: paper's parent directory)",
    )
    p_add.add_argument(
        "--copy",
        action="store_true",
        help="Copy file instead of moving it",
    )

    # 4. organize_papers
    p_org = sub.add_parser(
        "organize_papers",
        parents=[common],
        help="Batch-classify all PDFs in a folder and organize them into topic subfolders",
    )
    p_org.add_argument("dir_path", type=Path, help="Folder containing PDF papers to organize")
    p_org.add_argument(
        "--topics",
        type=str,
        required=True,
        help='Comma-separated topic labels, e.g. "CV,NLP,Multimodal,Generative,RL,Embodied"',
    )
    p_org.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of moving them",
    )

    # 5. search_paper
    p_sp = sub.add_parser(
        "search_paper",
        parents=[common],
        help="Semantic search across indexed PDF papers",
    )
    p_sp.add_argument("query", nargs="+", help="Natural language question or keywords")
    p_sp.add_argument("--top-k", type=int, default=5, help="Number of papers to return (default: 5)")
    p_sp.add_argument(
        "--files-only",
        action="store_true",
        help="Print only matching file paths",
    )

    # 6. search_image
    p_si = sub.add_parser(
        "search_image",
        parents=[common],
        help="Text-to-image semantic search across indexed local images",
    )
    p_si.add_argument("query", nargs="+", help="Natural language description of target image")
    p_si.add_argument("--top-k", type=int, default=5, help="Number of images to return (default: 5)")
    p_si.add_argument(
        "--save-grid",
        type=Path,
        default=None,
        help="Optional PNG path to save a visual grid of matched images",
    )

    # 7. stats (utility)
    sub.add_parser("stats", parents=[common], help="Display vector database statistics")

    return parser


def run_cli(
    argv: list[str] | None = None,
    text_embedder: Any = None,
    image_embedder: Any = None,
) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    db_dir = args.db_dir if args.db_dir is not None else DEFAULT_DB_DIR
    store = VectorStore(db_dir)

    t_emb = text_embedder or TextEmbedder(model_name=args.text_model)
    i_emb = image_embedder or ImageTextEmbedder(
        image_model_name=args.clip_image_model,
        text_model_name=args.clip_text_model,
    )

    try:
        if args.command == "index_papers":
            pm = PaperManager(store, t_emb, max_pages=args.max_pages)
            report = pm.index_papers(args.dir_path, show_progress=True)
            print(
                f"[index_papers] Found {report['total_found']} PDFs | "
                f"Indexed: {report['indexed']} | Skipped: {report['skipped']} | "
                f"Chunks stored: {report['total_chunks']}"
            )
            for err in report["errors"]:
                print(f"  [WARN] {err}", file=sys.stderr)
            return 0

        if args.command == "index_images":
            im = ImageManager(store, i_emb)
            report = im.index_images(args.dir_path, show_progress=True)
            print(
                f"[index_images] Found {report['total_found']} images | "
                f"Indexed: {report['indexed']} | Skipped: {report['skipped']}"
            )
            for err in report["errors"]:
                print(f"  [WARN] {err}", file=sys.stderr)
            return 0

        if args.command == "add_paper":
            topics = parse_topics(args.topics)
            pm = PaperManager(store, t_emb)
            res = pm.add_paper(
                args.path,
                topics=topics,
                output_dir=args.output_dir,
                copy_only=args.copy,
            )
            action = "Copied" if args.copy else "Moved"
            print(f"[add_paper] Paper: {res['filename']}")
            print(f"  Title : {res['title']}")
            print(f"  Topic : {res['topic']} (score={res['score']:.4f})")
            print(f"  {action} : {res['dest_path']}")
            return 0

        if args.command == "organize_papers":
            topics = parse_topics(args.topics)
            pm = PaperManager(store, t_emb)
            summary = pm.organize_papers(
                args.dir_path,
                topics=topics,
                copy_only=args.copy,
                show_progress=True,
            )
            print(
                f"[organize_papers] Scanned: {summary['total_scanned']} | "
                f"Organized: {summary['organized']} | Failed: {summary['failed']}"
            )
            for topic, files in summary["by_topic"].items():
                print(f"  - {topic}: {len(files)} paper(s)")
            for err in summary["errors"]:
                print(f"  [WARN] {err}", file=sys.stderr)
            return 0

        if args.command == "search_paper":
            query = " ".join(args.query).strip()
            pm = PaperManager(store, t_emb)
            results = pm.search_paper(query, top_k=args.top_k, files_only=args.files_only)
            if not results:
                print("[search_paper] No indexed papers found. Run 'index_papers' first.")
                return 0
            if args.files_only:
                for path_str in results:
                    print(path_str)
                return 0
            print(f'[search_paper] Query: "{query}" (Top {len(results)})')
            print("-" * 80)
            for rank, item in enumerate(results, start=1):
                topic_tag = f" [{item['topic']}]" if item["topic"] else ""
                print(f"{rank}. {item['filename']}{topic_tag}  (score={item['score']:.4f}, page={item['best_page']})")
                print(f"   Title  : {item['title']}")
                print(f"   Path   : {item['file_path']}")
                print(f"   Snippet: {item['snippet']}")
            return 0

        if args.command == "search_image":
            query = " ".join(args.query).strip()
            im = ImageManager(store, i_emb)
            results = im.search_image(query, top_k=args.top_k)
            if not results:
                print("[search_image] No indexed images found. Run 'index_images' first.")
                return 0
            print(f'[search_image] Query: "{query}" (Top {len(results)})')
            print("-" * 80)
            for rank, item in enumerate(results, start=1):
                print(f"{rank}. {item['filename']}  (score={item['score']:.4f})")
                print(f"   Path: {item['file_path']}")
            if args.save_grid:
                saved = im.save_results_grid(query, results, args.save_grid)
                print(f"[search_image] Saved result grid to: {saved}")
            return 0

        if args.command == "stats":
            stats = store.get_stats()
            print(
                f"[stats] DB: {Path(db_dir).resolve()} | "
                f"Papers: {stats['papers']} ({stats['paper_chunks']} chunks) | "
                f"Images: {stats['images']}"
            )
            return 0

        return 1
    except (FileNotFoundError, ValueError, PDFExtractionError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


def main() -> int:
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
