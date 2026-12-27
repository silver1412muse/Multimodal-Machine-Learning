"""Download the 50 reference arXiv papers and COCO128 image dataset for Experiment 2."""

from __future__ import annotations

import argparse
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"

# 50 reference papers from Experiment2.md Appendix A
PAPERS: list[tuple[str, str]] = [
    # Computer Vision (10)
    ("1512.03385", "Deep Residual Learning for Image Recognition"),
    ("2010.11929", "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"),
    ("1506.02640", "You Only Look Once: Unified, Real-Time Object Detection"),
    ("2005.12872", "End-to-End Object Detection with Transformers"),
    ("1703.06870", "Mask R-CNN"),
    ("2111.06377", "Masked Autoencoders Are Scalable Vision Learners"),
    ("2304.07193", "DINOv2: Learning Robust Visual Features without Supervision"),
    ("2508.10104", "DINOv3"),
    ("2304.02643", "Segment Anything"),
    ("2511.16719", "SAM 3: Segment Anything with Concepts"),
    # NLP (10)
    ("1706.03762", "Attention Is All You Need"),
    ("1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"),
    ("2005.14165", "Language Models are Few-Shot Learners"),
    ("1908.10084", "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"),
    ("2004.04906", "Dense Passage Retrieval for Open-Domain Question Answering"),
    ("2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
    ("2407.21783", "The Llama 3 Herd of Models"),
    ("2501.12948", "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"),
    ("2505.09388", "Qwen3 Technical Report"),
    ("2606.19348", "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence"),
    # Multimodal Learning (10)
    ("2103.00020", "Learning Transferable Visual Models From Natural Language Supervision"),
    ("2201.12086", "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation"),
    ("2301.12597", "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models"),
    ("2204.14198", "Flamingo: a Visual Language Model for Few-Shot Learning"),
    ("2304.08485", "Visual Instruction Tuning"),
    ("2303.15343", "Sigmoid Loss for Language Image Pre-Training"),
    ("2311.06242", "Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks"),
    ("2303.08774", "GPT-4 Technical Report"),
    ("2502.14786", "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features"),
    ("2511.21631", "Qwen3-VL Technical Report"),
    # Generative Models (10)
    ("1312.6114", "Auto-Encoding Variational Bayes"),
    ("1406.2661", "Generative Adversarial Networks"),
    ("2006.11239", "Denoising Diffusion Probabilistic Models"),
    ("2010.02502", "Denoising Diffusion Implicit Models"),
    ("2112.10752", "High-Resolution Image Synthesis with Latent Diffusion Models"),
    ("2212.09748", "Scalable Diffusion Models with Transformers"),
    ("2210.02747", "Flow Matching for Generative Modeling"),
    ("2209.03003", "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"),
    ("2503.20314", "Wan: Open and Advanced Large-Scale Video Generative Models"),
    ("2607.19064", "Mage-Flow: An Efficient Native-Resolution Foundation Model for Image Generation and Editing"),
    # Reinforcement Learning & Embodied Intelligence (10)
    ("1312.5602", "Playing Atari with Deep Reinforcement Learning"),
    ("1707.06347", "Proximal Policy Optimization Algorithms"),
    ("1801.01290", "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor"),
    ("1803.10122", "World Models"),
    ("2307.15818", "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control"),
    ("2406.09246", "OpenVLA: An Open-Source Vision-Language-Action Model"),
    ("2410.24164", "Pi0: A Vision-Language-Action Flow Model for General Robot Control"),
    ("2506.09985", "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"),
    ("2603.14482", "V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning"),
    ("2605.30280", "Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments"),
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LocalMultimodalAIAgent/1.0"
}


def slugify_title(title: str, max_len: int = 60) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    return cleaned[:max_len].rstrip("_")


def is_valid_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as f:
        return f.read(5) == b"%PDF-"


def download_one_paper(
    arxiv_id: str,
    title: str,
    out_dir: Path,
    retries: int = 3,
    timeout: int = 45,
) -> tuple[str, str, str]:
    filename = f"{arxiv_id}_{slugify_title(title)}.pdf"
    dest = out_dir / filename
    if is_valid_pdf(dest):
        return arxiv_id, "skipped", filename

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    ctx = ssl.create_default_context()
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                data = resp.read()
            if data[:5] != b"%PDF-":
                last_err = f"Non-PDF response (HTTP {resp.status}, {len(data)} bytes)"
            else:
                tmp = dest.with_suffix(".pdf.part")
                tmp.write_bytes(data)
                tmp.replace(dest)
                return arxiv_id, "downloaded", f"{filename} ({len(data) / 1024:.0f} KB)"
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            last_err = str(exc)
        if attempt < retries:
            time.sleep(1.5 * attempt)

    return arxiv_id, "failed", f"{filename}: {last_err}"


def download_papers(out_dir: Path, workers: int = 4) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    failed_items: list[tuple[str, str]] = []

    print(f"[Papers] Downloading {len(PAPERS)} arXiv papers into {out_dir} (workers={workers})...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_one_paper, arxiv_id, title, out_dir): (arxiv_id, title)
            for arxiv_id, title in PAPERS
        }
        for idx, fut in enumerate(as_completed(futures), start=1):
            arxiv_id, status, detail = fut.result()
            counts[status] += 1
            if status == "failed":
                failed_items.append((arxiv_id, detail))
            print(f"  [{idx:02d}/{len(PAPERS)}] {status.upper():10s} {arxiv_id} -> {detail}", flush=True)

    print(
        f"[Papers] Done: downloaded={counts['downloaded']}, "
        f"skipped={counts['skipped']}, failed={counts['failed']}"
    )
    if failed_items:
        print("[Papers] Failed items:")
        for arxiv_id, detail in failed_items:
            print(f"  - {arxiv_id}: {detail}")
    return counts


def download_coco128(out_dir: Path, timeout: int = 90) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "coco128" / "images" / "train2017"
    if images_dir.exists() and len(list(images_dir.glob("*.jpg"))) >= 128:
        print(f"[COCO128] Already ready ({len(list(images_dir.glob('*.jpg')))} images) at {images_dir}")
        return images_dir

    zip_path = out_dir / "coco128.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
        print(f"[COCO128] Downloading {COCO128_URL} -> {zip_path} ...", flush=True)
        req = urllib.request.Request(COCO128_URL, headers=HEADERS)
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            data = resp.read()
        zip_path.write_bytes(data)
        print(f"[COCO128] Downloaded {len(data) / (1024 * 1024):.2f} MB")

    print(f"[COCO128] Extracting to {out_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    img_count = len(list(images_dir.glob("*.jpg")))
    print(f"[COCO128] Ready: {img_count} images in {images_dir}")
    return images_dir


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Download Experiment 2 reference datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Base data directory")
    parser.add_argument("--skip-papers", action="store_true", help="Skip downloading arXiv papers")
    parser.add_argument("--skip-images", action="store_true", help="Skip downloading COCO128 images")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent arXiv downloads")
    args = parser.parse_args()

    if not args.skip_papers:
        download_papers(args.data_dir / "papers", workers=args.workers)
    if not args.skip_images:
        download_coco128(args.data_dir / "coco128")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
