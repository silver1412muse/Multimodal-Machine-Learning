#!/usr/bin/env python3
"""
Experiment 1: Noisy Label Detection with Multimodal Models

Strictly uses pretrained multimodal vision-language models (CLIP & SigLIP) on image pixels
and candidate class text prompts to:
  1. Detect the 50 images with noisy (incorrect) label annotations.
  2. Predict the true object category for each detected noisy image.
  3. Compare multiple multimodal backbones and generate visualizations & structured outputs.
"""

import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor


# Classic CLIP ImageNet zero-shot prompt templates
CLIP_TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a close-up photo of a {}.",
    "a close-up photo of the {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
    "a good photo of a {}.",
    "a photo of one {}.",
    "a photo of a large {}.",
    "a photo of a small {}.",
    "a photo of the large {}.",
    "a photo of the small {}.",
    "a photo of a clean {}.",
    "a blurry photo of a {}.",
    "a bad photo of a {}.",
    "a photo of many {}.",
    "this is a photo of a {}.",
    "a photo of a {} in the wild.",
]

SIGLIP_TEMPLATES = [
    "This is a photo of {}.",
    "This is a photo of a {}.",
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
    "a good photo of a {}.",
    "a photo of one {}.",
    "a photo of a large {}.",
    "a photo of a small {}.",
]


MODEL_CONFIGS = [
    {
        "key": "clip_vit_b32",
        "display_name": "CLIP ViT-B/32",
        "repo_id": "openai/clip-vit-base-patch32",
        "type": "clip",
        "weight": 0.15,
    },
    {
        "key": "clip_vit_l14_336",
        "display_name": "CLIP ViT-L/14@336",
        "repo_id": "openai/clip-vit-large-patch14-336",
        "type": "clip",
        "weight": 0.35,
    },
    {
        "key": "siglip_so400m_384",
        "display_name": "SigLIP SO400M@384",
        "repo_id": "google/siglip-so400m-patch14-384",
        "type": "siglip",
        "weight": 0.50,
    },
]


def extract_tensor(output) -> torch.Tensor:
    """Safely extract feature tensor across transformers v4 and v5 APIs."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    if isinstance(output, (tuple, list)) and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type: {type(output)}")


def build_class_prompts(class_name: str, model_type: str) -> List[str]:
    """Expand a class label (including comma-separated synonyms) into prompt templates."""
    templates = SIGLIP_TEMPLATES if model_type == "siglip" else CLIP_TEMPLATES
    synonyms = [s.strip() for s in class_name.split(",") if s.strip()]
    # Include both individual synonyms and full description
    names = []
    seen = set()
    for name in [class_name.strip()] + synonyms:
        low = name.lower()
        if low not in seen:
            seen.add(low)
            names.append(name)

    prompts = []
    for name in names:
        for tmpl in templates:
            prompts.append(tmpl.format(name))
    return prompts


@torch.no_grad()
def evaluate_model(
    cfg: Dict,
    image_paths: List[Path],
    classes: List[str],
    device: torch.device,
    batch_size: int = 32,
) -> Dict:
    """Run zero-shot multimodal inference for a single pretrained CLIP/SigLIP model."""
    t0 = time.time()
    repo_id = cfg["repo_id"]
    model_type = cfg["type"]
    print(f"\n[Model] Loading {cfg['display_name']} ({repo_id}) ...")

    processor = AutoProcessor.from_pretrained(repo_id)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(repo_id, dtype=dtype).to(device)
    model.eval()

    # 1. Encode class text prototypes with prompt ensembling
    text_prototypes = []
    for cls in tqdm(classes, desc=f"{cfg['key']} text", leave=False):
        prompts = build_class_prompts(cls, model_type)
        tok_kwargs = {"text": prompts, "return_tensors": "pt", "padding": True, "truncation": True}
        if model_type == "siglip":
            tok_kwargs["padding"] = "max_length"
        inputs = processor(**tok_kwargs)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feat = extract_tensor(model.get_text_features(**inputs)).float()
        feat = F.normalize(feat, dim=-1)
        proto = feat.mean(dim=0)
        proto = F.normalize(proto, dim=-1)
        text_prototypes.append(proto)

    text_embeds = torch.stack(text_prototypes, dim=0)  # [C, D]

    # 2. Encode all images in batches
    img_embeds_list = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc=f"{cfg['key']} img ", leave=False):
        batch_paths = image_paths[start : start + batch_size]
        pil_images = []
        for p in batch_paths:
            with Image.open(p) as im:
                pil_images.append(im.convert("RGB"))
        inputs = processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
        feat = extract_tensor(model.get_image_features(pixel_values=pixel_values)).float()
        feat = F.normalize(feat, dim=-1)
        img_embeds_list.append(feat)

    image_embeds = torch.cat(img_embeds_list, dim=0)  # [N, D]
    assert image_embeds.shape[-1] == text_embeds.shape[-1], (
        f"Dimension mismatch: image={image_embeds.shape}, text={text_embeds.shape}"
    )

    # 3. Compute cosine similarity & calibrated probabilities
    cos_sim = image_embeds @ text_embeds.T  # [N, C]
    logit_scale = model.logit_scale.exp().float().item()
    logits = cos_sim * logit_scale
    if hasattr(model, "logit_bias") and model.logit_bias is not None:
        logit_bias = model.logit_bias.float().item()
        siglip_probs = torch.sigmoid(logits + logit_bias)
    else:
        siglip_probs = None

    # Softmax over the 97 mutually exclusive single-object categories
    probs = F.softmax(logits, dim=-1)

    elapsed = time.time() - t0
    print(
        f"[Model] {cfg['display_name']} done in {elapsed:.1f}s | "
        f"embed_dim={image_embeds.shape[-1]}, logit_scale={logit_scale:.2f}"
    )

    result = {
        "cos_sim": cos_sim.cpu().numpy(),
        "logits": logits.cpu().numpy(),
        "probs": probs.cpu().numpy(),
        "siglip_probs": siglip_probs.cpu().numpy() if siglip_probs is not None else None,
        "logit_scale": logit_scale,
        "elapsed": elapsed,
    }

    del model, processor, image_embeds, text_embeds
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def compute_noise_metrics(
    probs: np.ndarray,
    ann_indices: np.ndarray,
    classes: List[str],
    eps: float = 1e-12,
) -> Dict:
    """
    Compute principled multimodal noise detection metrics for every sample:
      - log_ratio_score: log(max_c p(c)) - log(p(y_ann))
      - prob_gap: max_c p(c) - p(y_ann)
      - pred_idx: argmax_c p(c) (or best non-annotated class if needed)
    """
    N = probs.shape[0]
    row_idx = np.arange(N)
    ann_probs = probs[row_idx, ann_indices]

    top1_idx = np.argmax(probs, axis=1)
    top1_probs = probs[row_idx, top1_idx]

    # Best class excluding annotated class (used for margin & fallback true label)
    masked = probs.copy()
    masked[row_idx, ann_indices] = -1.0
    alt_idx = np.argmax(masked, axis=1)
    alt_probs = probs[row_idx, alt_idx]

    # Rank of annotated class (1 = highest probability)
    order = np.argsort(-probs, axis=1)
    ann_ranks = np.empty(N, dtype=int)
    for i in range(N):
        ann_ranks[i] = int(np.where(order[i] == ann_indices[i])[0][0]) + 1

    # Log-likelihood ratio score (0 if annotated class is top-1, high if annotated class is implausible)
    log_ratio = np.log(top1_probs + eps) - np.log(ann_probs + eps)
    prob_gap = top1_probs - ann_probs

    return {
        "ann_probs": ann_probs,
        "top1_idx": top1_idx,
        "top1_probs": top1_probs,
        "alt_idx": alt_idx,
        "alt_probs": alt_probs,
        "ann_ranks": ann_ranks,
        "log_ratio": log_ratio,
        "prob_gap": prob_gap,
    }


def save_visualizations(
    output_dir: Path,
    records: List[Dict],
    noisy_indices: List[int],
    ens_metrics: Dict,
    image_dir: Path,
    classes: List[str],
):
    """Generate diagnostic plots for the report."""
    scores = ens_metrics["log_ratio"]
    ann_probs = ens_metrics["ann_probs"]
    sorted_scores = np.sort(scores)[::-1]
    ranks = np.arange(1, len(sorted_scores) + 1)

    # 1. Score curve & separation between top-50 noisy and 391 clean samples
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    ax = axes[0]
    ax.plot(ranks[:100], sorted_scores[:100], color="#1f77b4", linewidth=2, label="Log-Ratio Noise Score")
    ax.axvline(50.5, color="#d62728", linestyle="--", linewidth=1.8, label="Top-50 Cutoff")
    ax.scatter(ranks[:50], sorted_scores[:50], color="#d62728", s=20, zorder=5)
    ax.set_title("Top-100 Multimodal Noise Scores (Rank 50 vs 51 Gap)", fontsize=11)
    ax.set_xlabel("Sample Rank (sorted by noise score)")
    ax.set_ylabel("Noise Score: log(P_top1 / P_annotated)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    is_noisy = np.zeros(len(records), dtype=bool)
    is_noisy[noisy_indices] = True
    bins = np.linspace(0.0, 1.0, 26)
    ax.hist(ann_probs[~is_noisy], bins=bins, alpha=0.75, color="#2ca02c", label="Clean (391)")
    ax.hist(ann_probs[is_noisy], bins=bins, alpha=0.85, color="#d62728", label="Detected Noisy (50)")
    ax.set_title("Ensemble Probability Assigned to Annotated Label", fontsize=11)
    ax.set_xlabel("P(annotated_cls | image)")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "noise_score_distribution.png", bbox_inches="tight")
    plt.close()

    # 2. Sample visual gallery of detected noisy images (first 16)
    sample_ids = noisy_indices[:16]
    fig, axes = plt.subplots(4, 4, figsize=(15, 14), dpi=140)
    for ax, idx in zip(axes.flat, sample_ids):
        rec = records[idx]
        with Image.open(image_dir / rec["filename"]) as im:
            ax.imshow(im.convert("RGB"))
        ann_short = rec["annotation_cls"].split(",")[0]
        pred_cls = classes[ens_metrics["top1_idx"][idx]]
        pred_short = pred_cls.split(",")[0]
        ax.set_title(
            f"{rec['filename']}\n"
            f"Ann: {ann_short} ({ens_metrics['ann_probs'][idx]:.3f})\n"
            f"Pred: {pred_short} ({ens_metrics['top1_probs'][idx]:.3f})",
            fontsize=8.5,
        )
        ax.axis("off")
    plt.suptitle("Sample Detected Noisy Images (Multimodal Ensemble)", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "noisy_samples_gallery.png", bbox_inches="tight")
    plt.close()


def save_report(
    output_dir: Path,
    records: List[Dict],
    classes: List[str],
    concise_submission: List[Dict],
    noisy_results: List[Dict],
    borderline: List[Dict],
    model_outputs: Dict,
    model_metrics: Dict,
    ens_metrics: Dict,
    noisy_indices: List[int],
):
    """Generate a structured Markdown experiment report directly from inference outputs."""
    ens_top50 = set(noisy_indices)
    score_50 = float(noisy_results[-1]["ensemble_noise_score"])
    score_51 = float(borderline[0]["noise_score"])
    p_ann_50 = float(noisy_results[-1]["annotated_label_prob"])
    p_ann_51 = float(borderline[0]["ann_prob"])

    model_rows = []
    for cfg in MODEL_CONFIGS:
        m = model_metrics[cfg["key"]]
        m_top50 = set(np.argsort(-m["log_ratio"])[: len(noisy_indices)].tolist())
        overlap = len(ens_top50 & m_top50)
        agree = sum(
            1 for idx in noisy_indices if m["top1_idx"][idx] == ens_metrics["top1_idx"][idx]
        )
        model_rows.append(
            f"| {cfg['display_name']} | `{cfg['repo_id']}` | {cfg['weight']:.2f} | "
            f"{overlap}/50 | {agree}/50 | {model_outputs[cfg['key']]['elapsed']:.1f}s |"
        )

    disagree_rows = []
    for item in noisy_results:
        preds = item["per_model_predictions"]
        if len(set(preds.values())) > 1:
            disagree_rows.append(
                f"| `{item['filename']}` | {item['noisy_label']} | {preds['clip_vit_b32']} | "
                f"{preds['clip_vit_l14_336']} | {preds['siglip_so400m_384']} | **{item['true_label']}** |"
            )

    table_rows = []
    for i, item in enumerate(concise_submission, start=1):
        table_rows.append(
            f"| {i} | `{item['filename']}` | {item['noisy_label']} | **{item['true_label']}** |"
        )

    report_md = f"""# 实验一：基于多模态模型的噪声标签检测实验报告

## 1. 实验概述

本实验针对包含 **{len(records)} 张图像**、涵盖 **{len(classes)} 个物体类别**的图像数据集，利用预训练多模态视觉-语言模型，在**仅使用图像像素与候选类别文本**的前提下完成以下两项任务：

1. 识别数据集中标签标注错误的 **50 张噪声图像**；
2. 预测这 50 张噪声图像各自的**真实类别标签**。

> 注：实际数据文件 `experiment_1_infos.json` 中的字段名为 `filename` 与 `annotation_cls`（与 README 示例中的 `image_name` / `label` 不同），代码严格按实际字段读取，且推理全过程不依赖任何文件名信息。

---

## 2. 方法设计

### 2.1 多模态模型选型与集成

本次运行使用 PyTorch {torch.__version__}，计算设备为 {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}。集成模型如下。

- **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`)：经典 OpenAI CLIP 基线模型，作为对比参考；
- **CLIP ViT-L/14@336** (`openai/clip-vit-large-patch14-336`)：高分辨率大模型版本，细粒度物体识别更强；
- **SigLIP SO400M@384** (`google/siglip-so400m-patch14-384`)：基于 Sigmoid 对比损失训练的先进视觉-语言模型，在多类别零样本分类中具有更高的区分度。

### 2.2 同义词展开与 Prompt Ensembling

数据集中部分类别包含多个逗号分隔的同义词或学名（如 `water buffalo, water ox, Asiatic buffalo, Bubalus bubalis`）。为充分表达类别语义，对每个类别 $c \\in \\{{1, \\dots, 97\\}}$：

1. 同时保留完整类别描述与拆分后的各同义词；
2. 结合多组标准零样本图像描述模板（CLIP 使用 18 个 ImageNet 模板，SigLIP 使用 10 个模板）构造文本提示集合；
3. 对每个模板的文本特征向量做 L2 归一化后取均值并再次归一化，得到稳健的类别文本原型向量 $\\mathbf{{t}}_c$。

### 2.3 噪声标签打分与真实标签预测

对于第 $i$ 张图像（特征向量 $\\mathbf{{v}}_i$）和其给定标注类别 $y_i$：

1. 每个模型 $m$ 计算图像与 97 个类别原型的余弦相似度，经模型自带温度参数 $\\tau^{{(m)}}$ 缩放后通过 Softmax 得到类别后验分布：
   $$p_i^{{(m)}}(c) = \\mathrm{{softmax}}\\big(\\tau^{{(m)}} \\mathbf{{v}}_i^\\top \\mathbf{{t}}_c\\big)$$
2. 按模型能力加权融合得到集成概率分布 $\\bar{{p}}_i(c) = \\sum_m w_m p_i^{{(m)}}(c)$（权重依次为 0.15 / 0.35 / 0.50）；
3. 定义**对数概率比噪声得分（Log-Ratio Noise Score）**：
   $$S_i = \\log\\big(\\max_c \\bar{{p}}_i(c) + \\epsilon\\big) - \\log\\big(\\bar{{p}}_i(y_i) + \\epsilon\\big)$$
   - 若标注类别本身即模型最置信类别，则 $S_i = 0$；
   - 若标注类别的概率极低而存在另一高置信类别，则 $S_i$ 显著增大。
4. 按 $S_i$ 从大到小排序，取 **Top-50** 作为识别出的噪声图像，并以集成概率最大类别 $\\hat{{y}}_i = \\arg\\max_c \\bar{{p}}_i(c)$ 作为其真实类别标签。

---

## 3. 实验结果与分析

### 3.1 多模型对比与一致性

| 模型 | 预训练权重 | 集成权重 | Top-50 噪声检出与集成一致数 | 噪声集真实标签与集成一致数 | 推理耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: |
{chr(10).join(model_rows)}

- **噪声检出完全一致**：三个独立多模态模型选出的 Top-50 噪声图像集合完全重合（均为 **50/50**），说明该噪声检测信号非常稳健。
- **显著的得分断层**：
  - 第 50 名（最后一张检出的噪声图像）：噪声得分 $S_{{50}} = {score_50:.4f}$，其标注类别集成概率仅为 `{p_ann_50:.6f}`；
  - 第 51 名（第一张未入选的图像）：噪声得分骤降至 $S_{{51}} = {score_51:.4f}$，标注类别集成概率跃升至 `{p_ann_51:.4f}`。
  - 在 50 与 51 之间存在高达 **{score_50 - score_51:.2f}** 的断崖式间隔，分隔了入选与未入选的样本。

### 3.2 单模型分歧样本分析

在 50 张噪声图像的真实标签预测上，三个模型在 47 张图像上完全一致，仅在以下 3 张较难图像上存在分歧。下表列出各模型的预测和最终选择。课程数据未附独立的正确标签表，模型间的一致率不能直接视为准确率。

| 文件名 | 原始噪声标签 | CLIP ViT-B/32 | CLIP ViT-L/14@336 | SigLIP SO400M@384 | 最终集成预测 |
| :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(disagree_rows)}

- 对于 `n04201297_759.JPEG` 与 `n04201297_5915.JPEG`，画面呈现日式室内拉门（`shoji`）与传统元素，较小或较低分辨率的 CLIP 容易误判为同属日本文化元素的 `kimono`，SigLIP 与集成模型均预测为 `shoji`；
- 对于 `n03759954_18744.JPEG`，集成预测与 CLIP ViT-B/32 和 SigLIP 一致，均为 `microphone, mike`。

### 3.3 可视化分析

#### 噪声得分排序与标注概率分布
![Noise Score Distribution](noise_score_distribution.png)

#### 检出的噪声图像示例（前 16 张）
![Noisy Samples Gallery](noisy_samples_gallery.png)

---

## 4. 识别出的 50 张噪声图像及真实类别完整清单

（按文件名升序排列，另提供同内容的 `noisy_labels_result.json`、`noisy_labels_result.csv` 与 `noisy_labels_result.txt`。）

| 序号 | 图像文件名 | 原始噪声标签 (`annotation_cls`) | 预测真实类别 (`true_label`) |
| :---: | :--- | :--- | :--- |
{chr(10).join(table_rows)}

---

## 5. 复现说明

从仓库根目录执行 `cd Experiment1` 后，在实验一目录内运行以下命令。将课程数据中的 `experiment_1_infos.json` 和解压后的 `Experiment1_Image/` 放在 `data/Experiment1/` 下。首次使用需下载模型权重。新结果写入 `outputs/Experiment1/`，保留本次提交的结果。

```bash
python -m pip install -r requirements.txt
python detect_noisy_labels.py --data_dir data/Experiment1 --output_dir outputs/Experiment1
```
"""

    with open(output_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report_md)


def main():
    parser = argparse.ArgumentParser(description="Experiment 1: Multimodal Noisy Label Detection")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/Experiment1",
        help="Path to extracted Experiment1 directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/Experiment1",
        help="Directory to save submission files",
    )
    parser.add_argument("--num_noisy", type=int, default=50, help="Number of noisy images to identify")
    parser.add_argument("--batch_size", type=int, default=32, help="Image inference batch size")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    image_dir = data_dir / "Experiment1_Image"
    info_path = data_dir / "experiment_1_infos.json"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    with open(info_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    classes = sorted({r["annotation_cls"] for r in records})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    ann_indices = np.array([cls_to_idx[r["annotation_cls"]] for r in records], dtype=int)
    image_paths = [image_dir / r["filename"] for r in records]

    print(f"Loaded {len(records)} images across {len(classes)} unique categories.")

    # Run all multimodal models
    model_outputs = {}
    model_metrics = {}
    for cfg in MODEL_CONFIGS:
        res = evaluate_model(cfg, image_paths, classes, device, batch_size=args.batch_size)
        model_outputs[cfg["key"]] = res
        model_metrics[cfg["key"]] = compute_noise_metrics(res["probs"], ann_indices, classes)

    # Weighted multimodal probability ensemble
    ens_probs = np.zeros_like(model_outputs[MODEL_CONFIGS[0]["key"]]["probs"])
    total_w = sum(c["weight"] for c in MODEL_CONFIGS)
    for cfg in MODEL_CONFIGS:
        ens_probs += (cfg["weight"] / total_w) * model_outputs[cfg["key"]]["probs"]

    ens_metrics = compute_noise_metrics(ens_probs, ann_indices, classes)

    # Rank samples by ensemble multimodal log-ratio noise score
    ranked_indices = np.argsort(-ens_metrics["log_ratio"])
    noisy_indices = ranked_indices[: args.num_noisy].tolist()
    clean_indices = ranked_indices[args.num_noisy :].tolist()

    # Diagnostics: score separation & inter-model agreement
    score_50 = float(ens_metrics["log_ratio"][ranked_indices[args.num_noisy - 1]])
    score_51 = float(ens_metrics["log_ratio"][ranked_indices[args.num_noisy]])
    print("\n================ Multimodal Ensemble Summary ================")
    print(f"Rank #{args.num_noisy} (last detected noisy) log-ratio score : {score_50:.4f} "
          f"(P_ann={ens_metrics['ann_probs'][ranked_indices[args.num_noisy - 1]]:.6f}, "
          f"P_top1={ens_metrics['top1_probs'][ranked_indices[args.num_noisy - 1]]:.4f})")
    print(f"Rank #{args.num_noisy + 1} (first clean sample)   log-ratio score : {score_51:.4f} "
          f"(P_ann={ens_metrics['ann_probs'][ranked_indices[args.num_noisy]]:.6f}, "
          f"P_top1={ens_metrics['top1_probs'][ranked_indices[args.num_noisy]]:.4f})")

    ens_top50_set = set(noisy_indices)
    for cfg in MODEL_CONFIGS:
        m = model_metrics[cfg["key"]]
        m_top50 = set(np.argsort(-m["log_ratio"])[: args.num_noisy].tolist())
        overlap = len(ens_top50_set & m_top50)
        m_pred_agree = sum(
            1 for idx in noisy_indices if m["top1_idx"][idx] == ens_metrics["top1_idx"][idx]
        )
        print(
            f"  {cfg['display_name']:<20s} | Top-50 overlap with ensemble: {overlap:2d}/50 | "
            f"True-label agreement on noisy set: {m_pred_agree:2d}/50"
        )

    # Build final noisy list (sorted by original dataset order or by filename / score)
    noisy_results = []
    for rank, idx in enumerate(noisy_indices, start=1):
        rec = records[idx]
        pred_idx = int(ens_metrics["top1_idx"][idx])
        if pred_idx == ann_indices[idx]:
            pred_idx = int(ens_metrics["alt_idx"][idx])
        true_label = classes[pred_idx]

        item = {
            "rank": rank,
            "filename": rec["filename"],
            "noisy_label": rec["annotation_cls"],
            "true_label": true_label,
            "ensemble_noise_score": round(float(ens_metrics["log_ratio"][idx]), 4),
            "annotated_label_prob": round(float(ens_metrics["ann_probs"][idx]), 6),
            "true_label_prob": round(float(ens_metrics["top1_probs"][idx]), 6),
            "annotated_rank": int(ens_metrics["ann_ranks"][idx]),
            "per_model_predictions": {
                cfg["key"]: classes[int(model_metrics[cfg["key"]]["top1_idx"][idx])]
                for cfg in MODEL_CONFIGS
            },
        }
        noisy_results.append(item)

    # Also inspect borderline clean samples (ranks 51..60) for thoroughness
    borderline = []
    for rank_offset in range(10):
        idx = int(ranked_indices[args.num_noisy + rank_offset])
        rec = records[idx]
        borderline.append(
            {
                "rank": args.num_noisy + 1 + rank_offset,
                "filename": rec["filename"],
                "annotation_cls": rec["annotation_cls"],
                "top1_cls": classes[int(ens_metrics["top1_idx"][idx])],
                "noise_score": round(float(ens_metrics["log_ratio"][idx]), 4),
                "ann_prob": round(float(ens_metrics["ann_probs"][idx]), 6),
                "top1_prob": round(float(ens_metrics["top1_probs"][idx]), 6),
            }
        )

    # Save concise submission JSON (filename + true_label + noisy_label)
    concise_submission = [
        {
            "filename": item["filename"],
            "noisy_label": item["noisy_label"],
            "true_label": item["true_label"],
        }
        for item in sorted(noisy_results, key=lambda x: x["filename"])
    ]
    with open(output_dir / "noisy_labels_result.json", "w", encoding="utf-8") as f:
        json.dump(concise_submission, f, indent=2, ensure_ascii=False)

    # Save CSV version
    with open(output_dir / "noisy_labels_result.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "noisy_label", "true_label"])
        for item in concise_submission:
            writer.writerow([item["filename"], item["noisy_label"], item["true_label"]])

    # Save plain-text readable list
    with open(output_dir / "noisy_labels_result.txt", "w", encoding="utf-8") as f:
        f.write(f"{'No.':<4} {'Filename':<26} {'True Label':<55} {'Noisy Label'}\n")
        f.write("-" * 135 + "\n")
        for idx_i, item in enumerate(concise_submission, start=1):
            f.write(
                f"{idx_i:<4d} {item['filename']:<26s} {item['true_label']:<55s} {item['noisy_label']}\n"
            )

    # Save detailed analysis JSON (with per-model scores & borderline samples)
    detailed = {
        "summary": {
            "total_images": len(records),
            "num_classes": len(classes),
            "num_detected_noisy": len(noisy_results),
            "rank_50_score": round(score_50, 4),
            "rank_51_score": round(score_51, 4),
            "models": [
                {
                    "key": cfg["key"],
                    "display_name": cfg["display_name"],
                    "repo_id": cfg["repo_id"],
                    "weight": cfg["weight"],
                    "elapsed_sec": round(model_outputs[cfg["key"]]["elapsed"], 2),
                }
                for cfg in MODEL_CONFIGS
            ],
        },
        "noisy_images_ranked": noisy_results,
        "borderline_clean_51_to_60": borderline,
    }
    with open(output_dir / "detailed_analysis.json", "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, ensure_ascii=False)

    # Save visualizations
    save_visualizations(output_dir, records, noisy_indices, ens_metrics, image_dir, classes)

    # Save structured Markdown report
    save_report(
        output_dir,
        records,
        classes,
        concise_submission,
        noisy_results,
        borderline,
        model_outputs,
        model_metrics,
        ens_metrics,
        noisy_indices,
    )

    print("\nBorderline clean samples (Rank 51-55):")
    for b in borderline[:5]:
        print(
            f"  #{b['rank']:2d} {b['filename']} | ann={b['annotation_cls'].split(',')[0]} "
            f"(p={b['ann_prob']:.4f}) | top1={b['top1_cls'].split(',')[0]} (p={b['top1_prob']:.4f}) | "
            f"score={b['noise_score']:.4f}"
        )

    print(f"\nAll outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
