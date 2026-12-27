# 实验一 · 图像噪声标签检测

[实验报告](report.md) · [噪声得分分布](noise_score_distribution.png) · [样本示例](noisy_samples_gallery.png)

对 441 张图像和 97 个候选类别，分别用 CLIP ViT-B/32、CLIP ViT-L/14@336 和 SigLIP SO400M@384 计算图文相似度。将三个模型的类别概率按 0.15、0.35、0.50 加权，按最高类别概率和原标注概率的对数差排序，选出前 50 张。

[CSV](noisy_labels_result.csv)、[JSON](noisy_labels_result.json) 和 [TXT](noisy_labels_result.txt) 均列出图片文件名、原标注和预测的真实类别。`true_label` 为模型预测值。可在[详细分析](detailed_analysis.json)中查看逐图得分和各模型的预测。

## 复现方法

从仓库根目录执行 `cd Experiment1`，再按以下步骤操作。

1. 准备 Python 3.10 或 3.11 环境。将课程提供的 `Experiment1.zip` 解压到 `data/`，再将其中的 `Experiment1_Image.zip` 解压到同级目录。
2. 确认标注路径为 `data/Experiment1/experiment_1_infos.json`，图片直接位于 `data/Experiment1/Experiment1_Image/` 下。
3. 安装依赖并运行检测。首次运行需要下载三个模型，程序优先使用 CUDA，也可在 CPU 上运行。显存不足时可追加 `--batch_size 4`。

```bash
python -m pip install -r requirements.txt
python detect_noisy_labels.py --data_dir data/Experiment1 --output_dir outputs/Experiment1
```

新的结果、图表和报告保存在 `outputs/Experiment1/`，本次提交的结果保留在当前目录。
