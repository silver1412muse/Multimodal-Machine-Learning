# 本地 AI 智能文献与图像管理助手 (Local Multimodal AI Agent)

基于 Python 的轻量级本地多模态 AI 智能助手，模型缓存后可在 CPU 上离线运行（无需 GPU），利用多模态嵌入模型与嵌入式向量数据库，实现本地 PDF 学术文献的**语义搜索**、**自动主题分类与一键整理**，以及本地图片库的**中英文以文搜图**。

> 演示报告 PDF：[demo_report.pdf](demo_report.pdf)

---

## 核心功能

### 1. 智能文献管理（PDF）
* **批量建库索引 (`index_papers`)**：自动递归扫描本地 PDF 论文目录，使用 PyMuPDF 按页提取文本、识别首页标题与核心摘要、按滑动窗口切分带页码元数据的语义块并存入 ChromaDB；支持幂等重复索引，自动跳过损坏或无文本 PDF。
* **中英文语义搜索 (`search_paper`)**：支持使用自然语言（中文或英文）提问，返回按语义相似度排序的去重论文列表，同时精确展示**最佳匹配页码**与**原文片段**；提供 `--files-only` 参数仅输出相关文件路径列表。
* **单篇添加与自动分类 (`add_paper`)**：根据用户指定的主题标签（如 `"CV,NLP,RL"`，兼容中英文逗号），基于论文标题与摘要的零样本语义匹配自动判断主题，移动到对应子文件夹，并同步更新向量数据库中的路径与主题元数据。
* **混乱目录一键批量整理 (`organize_papers`)**：自动扫描目录中的所有 PDF 论文，按给定主题批量归档到对应子目录，并保持 ChromaDB 检索索引实时同步。

### 2. 智能图像管理（以文搜图）
* **图像库建库 (`index_images`)**：扫描本地图像目录（支持 `.jpg` / `.jpeg` / `.png` / `.webp` / `.bmp`，自动过滤非图片及损坏文件），利用 CLIP ViT-B-32 提取 512 维视觉向量并持久化存储。
* **中英文以文搜图 (`search_image`)**：支持使用中文或英文自然语言描述（如“海边的日落”“长颈鹿和斑马”“an airplane flying in the sky”）检索本地图片库中最匹配的图像，并支持 `--save-grid` 一键导出检索结果可视化网格图。

---

## 技术选型

| 模块 | 选型方案 | 选型理由 |
| :--- | :--- | :--- |
| **文本嵌入模型** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 维) | 轻量高效、纯 CPU 流畅运行，支持中英文跨语言检索（可直接用中文提问检索英文 arXiv 论文） |
| **图像嵌入模型** | `sentence-transformers/clip-ViT-B-32` (512 维) | OpenAI 经典开源视觉-语言模型，128 张 COCO128 图像纯 CPU 建库仅需约 34 秒 |
| **图文查询文本模型** | `sentence-transformers/clip-ViT-B-32-multilingual-v1` (512 维) | 与 CLIP ViT-B-32 图像空间严格对齐的多语言文本编码器，原生支持中英文以文搜图 |
| **向量数据库** | `ChromaDB`（本地持久化模式，余弦距离空间） | 无需独立服务器、开箱即用；针对 Windows 中文路径做了 ASCII 安全路径兼容处理 |
| **PDF 解析** | `PyMuPDF (pymupdf)` | 文本提取速度快、排版还原准确，支持按字体字号提取真实论文标题与按页定位 |

---

## 项目目录结构

```text
.
├── main.py                      # 统一命令行入口（全部 6 个核心子命令 + stats）
├── requirements.txt             # Python 依赖清单
├── pytest.ini                   # Pytest 配置
├── README.md                    # 项目说明文档
├── demo_report.pdf              # 功能演示与实测报告（PDF）
├── assets/                      # 终端运行结果、分类统计图与检索结果拼图
├── scripts/
│   └── download_data.py         # 一键下载官方 50 篇 arXiv 论文与 COCO128 数据集
├── src/
│   ├── config.py                # 模型名称、切片参数与通用领域主题扩展配置
│   ├── pdf_utils.py             # PDF 解析、标题/摘要提取与页级重叠切片
│   ├── embeddings.py            # 懒加载 CPU 文本与 CLIP 图文向量编码器
│   ├── vector_store.py          # ChromaDB 持久化封装（幂等写入、路径同步、检索）
│   ├── paper_manager.py         # 文献建库、语义搜索、单篇归类与批量整理
│   └── image_manager.py         # 图像建库、以文搜图与结果网格图导出
└── tests/                       # 24 项 pytest 单元测试（离线快速运行）
```

---

## 环境配置与安装

从仓库根目录执行 `cd Experiment2`，再运行下文命令。建库和检索时请保持相同的工作目录，或使用 `--db-dir` 指定同一个向量库。

### 环境要求
* 操作系统：Windows / macOS / Linux
* Python 版本：建议 Python 3.10 ~ 3.12（实测环境：Windows 11 + Python 3.11.8，纯 CPU）
* 内存：8GB 及以上

### 1. 创建虚拟环境并安装依赖

```bash
python -m venv .venv

# Windows PowerShell 激活
.\.venv\Scripts\Activate.ps1
# Linux / macOS 激活
# source .venv/bin/activate

# 安装 CPU 版 PyTorch（轻量省空间，无需 CUDA）
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 安装其余依赖
pip install -r requirements.txt
```

> **提示（国内网络环境）**：首次运行将从 HuggingFace 自动下载并缓存预训练模型。如默认源较慢，可先设置镜像环境变量：
> ```powershell
> $env:HF_ENDPOINT = "https://hf-mirror.com"
> $env:HF_HUB_DISABLE_XET = "1"
> ```
> 模型下载缓存完成后，可设置 `HF_HUB_OFFLINE=1` 完全离线运行。

### 2. 一键下载测试数据（50 篇论文 + COCO128 图片集）

```bash
python scripts/download_data.py --data-dir data
```

下载完成后数据位于：
* 论文目录：`data/papers/`（50 篇 arXiv PDF）
* 图像目录：`data/coco128/coco128/images/train2017/`（128 张场景图片）

---

## 使用说明（命令行示例）

在实验二目录中执行 `python main.py --help` 可查看全部命令。默认向量库路径为 `./chroma_db`。

### 1. 导入论文库
```bash
python main.py index_papers data/papers
```

### 2. 导入图片库
```bash
python main.py index_images data/coco128/coco128/images/train2017
```

### 3. 查看知识库统计信息
```bash
python main.py stats
```

### 4. 语义搜索论文
```bash
# 中文自然语言提问（返回 Top-K 论文、相似度、最佳页码与原文片段）
python main.py search_paper "Transformer 的核心架构是什么？" --top-k 5

# 英文自然语言提问
python main.py search_paper "How do denoising diffusion models generate images?" --top-k 5

# 仅返回匹配的文件路径列表（文件索引模式）
python main.py search_paper "Vision-Language-Action robot control" --top-k 5 --files-only
```

### 5. 单篇添加并自动分类论文
```bash
# 分析论文内容，自动归类并移动到对应子文件夹（如 NLP/），同时同步索引
python main.py add_paper data/papers/1706.03762_Attention_Is_All_You_Need.pdf --topics "CV,NLP,RL"

# 如需保留原文件不移动，可附加 --copy
python main.py add_paper path/to/paper.pdf --topics "CV,NLP,RL" --copy
```

### 6. 批量一键整理论文目录
```bash
# 扫描目录下所有 PDF，自动识别所属方向并归档到各主题子文件夹
python main.py organize_papers data/papers --topics "CV,NLP,Multimodal,Generative,RL,Embodied"
```

### 7. 以文搜图
```bash
# 中文以文搜图，并导出 Top-4 匹配结果可视化网格图
python main.py search_image "海边的日落" --top-k 4 --save-grid outputs/04_search_image_sunset.png
python main.py search_image "长颈鹿和斑马" --top-k 4 --save-grid outputs/05_search_image_giraffe.png
python main.py search_image "餐桌上的披萨" --top-k 4 --save-grid outputs/06_search_image_pizza.png

# 英文以文搜图
python main.py search_image "an airplane flying in the sky" --top-k 4 --save-grid outputs/07_search_image_airplane.png
```

---

## 实测运行效果展示

### 1. 论文库与图像库建库索引
![建库索引与统计](assets/01_index_and_stats.png)

### 2. 文献中英文语义检索与文件列表模式
![文献语义检索](assets/02_search_paper.png)

### 3. 单篇自动分类与 50 篇论文批量一键整理
![论文自动分类与目录结构](assets/03_organize_and_tree.png)

![50篇论文分类分布](assets/03b_topic_distribution.png)

### 4. 中英文以文搜图（COCO128 实测）
![以文搜图终端输出](assets/08_search_image_cli.png)

| 查询示例 | Top-4 检索结果 |
| :--- | :---: |
| 中文查询：**“海边的日落”** | ![海边的日落](assets/04_search_image_sunset.png) |
| 中文查询：**“长颈鹿和斑马”** | ![长颈鹿和斑马](assets/05_search_image_giraffe.png) |
| 中文查询：**“餐桌上的披萨”** | ![餐桌上的披萨](assets/06_search_image_pizza.png) |
| 英文查询：**“an airplane flying in the sky”** | ![airplane](assets/07_search_image_airplane.png) |

---

## 自动化测试

项目内置 24 项 pytest 单元测试，离线快速覆盖 PDF 解析容错、ChromaDB 幂等写入与中文路径持久化、主题解析、单篇/批量归档、损坏图片跳过以及全部 6 个 CLI 子命令：

```bash
pytest -v
```
