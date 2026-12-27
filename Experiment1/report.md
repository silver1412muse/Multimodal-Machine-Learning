# 实验一：基于多模态模型的噪声标签检测实验报告

## 1. 实验概述

本实验针对包含 **441 张图像**、涵盖 **97 个物体类别**的图像数据集，利用预训练多模态视觉-语言模型，在**仅使用图像像素与候选类别文本**的前提下完成以下两项任务：

1. 识别数据集中标签标注错误的 **50 张噪声图像**；
2. 预测这 50 张噪声图像各自的**真实类别标签**。

> 注：实际数据文件 `experiment_1_infos.json` 中的字段名为 `filename` 与 `annotation_cls`（与 README 示例中的 `image_name` / `label` 不同），代码严格按实际字段读取，且推理全过程不依赖任何文件名信息。

---

## 2. 方法设计

### 2.1 多模态模型选型与集成

为提升零样本图文对齐精度与细粒度类别判别能力，实验在独立新建的 Conda 环境（`.conda_env`，Python 3.10 + PyTorch 2.7.1+cu118 + Transformers 5.20.2）中，基于 4 号 GPU（NVIDIA GeForce RTX 4090）构建了三模型多模态集成方案：

- **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`)：经典 OpenAI CLIP 基线模型，作为对比参考；
- **CLIP ViT-L/14@336** (`openai/clip-vit-large-patch14-336`)：高分辨率大模型版本，细粒度物体识别更强；
- **SigLIP SO400M@384** (`google/siglip-so400m-patch14-384`)：基于 Sigmoid 对比损失训练的先进视觉-语言模型，在多类别零样本分类中具有更高的区分度。

### 2.2 同义词展开与 Prompt Ensembling

数据集中部分类别包含多个逗号分隔的同义词或学名（如 `water buffalo, water ox, Asiatic buffalo, Bubalus bubalis`）。为充分表达类别语义，对每个类别 $c \in \{1, \dots, 97\}$：

1. 同时保留完整类别描述与拆分后的各同义词；
2. 结合多组标准零样本图像描述模板（CLIP 使用 18 个 ImageNet 模板，SigLIP 使用 10 个模板）构造文本提示集合；
3. 对每个模板的文本特征向量做 L2 归一化后取均值并再次归一化，得到稳健的类别文本原型向量 $\mathbf{t}_c$。

### 2.3 噪声标签打分与真实标签预测

对于第 $i$ 张图像（特征向量 $\mathbf{v}_i$）和其给定标注类别 $y_i$：

1. 每个模型 $m$ 计算图像与 97 个类别原型的余弦相似度，经模型自带温度参数 $\tau^{(m)}$ 缩放后通过 Softmax 得到类别后验分布：
   $$p_i^{(m)}(c) = \mathrm{softmax}\big(\tau^{(m)} \mathbf{v}_i^\top \mathbf{t}_c\big)$$
2. 按模型能力加权融合得到集成概率分布 $\bar{p}_i(c) = \sum_m w_m p_i^{(m)}(c)$（权重依次为 0.15 / 0.35 / 0.50）；
3. 定义**对数概率比噪声得分（Log-Ratio Noise Score）**：
   $$S_i = \log\big(\max_c \bar{p}_i(c) + \epsilon\big) - \log\big(\bar{p}_i(y_i) + \epsilon\big)$$
   - 若标注类别本身即模型最置信类别，则 $S_i = 0$；
   - 若标注类别的概率极低而存在另一高置信类别，则 $S_i$ 显著增大。
4. 按 $S_i$ 从大到小排序，取 **Top-50** 作为识别出的噪声图像，并以集成概率最大类别 $\hat{y}_i = \arg\max_c \bar{p}_i(c)$ 作为其真实类别标签。

---

## 3. 实验结果与分析

### 3.1 多模型对比与一致性

| 模型 | 预训练权重 | 集成权重 | Top-50 噪声检出与集成一致数 | 噪声集真实标签与集成一致数 | 推理耗时（RTX 4090） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | 0.15 | 50/50 | 48/50 | 129.8s |
| CLIP ViT-L/14@336 | `openai/clip-vit-large-patch14-336` | 0.35 | 50/50 | 48/50 | 9.5s |
| SigLIP SO400M@384 | `google/siglip-so400m-patch14-384` | 0.50 | 50/50 | 50/50 | 10.6s |

- **噪声检出完全一致**：三个独立多模态模型选出的 Top-50 噪声图像集合完全重合（均为 **50/50**），说明该噪声检测信号非常稳健。
- **显著的得分断层**：
  - 第 50 名（最后一张检出的噪声图像）：噪声得分 $S_{50} = 10.9902$，其标注类别集成概率仅为 `0.000010`；
  - 第 51 名（第一张未入选的图像）：噪声得分骤降至 $S_{51} = 1.7473$，标注类别集成概率跃升至 `0.1270`。
  - 在 50 与 51 之间存在高达 **9.24** 的断崖式间隔，分隔了入选与未入选的样本。

### 3.2 单模型分歧样本分析

在 50 张噪声图像的真实标签预测上，三个模型在 47 张图像上完全一致，仅在以下 3 张较难图像上存在分歧。下表列出各模型的预测和最终选择。课程数据未附独立的正确标签表，模型间的一致率不能直接视为准确率。

| 文件名 | 原始噪声标签 | CLIP ViT-B/32 | CLIP ViT-L/14@336 | SigLIP SO400M@384 | 最终集成预测 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `n04201297_759.JPEG` | warthog | kimono | shoji | shoji | **shoji** |
| `n04201297_5915.JPEG` | amphibian, amphibious vehicle | kimono | kimono | shoji | **shoji** |
| `n03759954_18744.JPEG` | English springer, English springer spaniel | microphone, mike | horned viper, cerastes, sand viper, horned asp, Cerastes cornutus | microphone, mike | **microphone, mike** |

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
| 1 | `n01498041_7801.JPEG` | Ibizan hound, Ibizan Podenco | **stingray** |
| 2 | `n01753488_6703.JPEG` | Newfoundland, Newfoundland dog | **horned viper, cerastes, sand viper, horned asp, Cerastes cornutus** |
| 3 | `n01753488_7741.JPEG` | Ibizan hound, Ibizan Podenco | **horned viper, cerastes, sand viper, horned asp, Cerastes cornutus** |
| 4 | `n01773157_1520.JPEG` | container ship, containership, container vessel | **black and gold garden spider, Argiope aurantia** |
| 5 | `n01774384_3946.JPEG` | scale, weighing machine | **black widow, Latrodectus mactans** |
| 6 | `n01796340_20055.JPEG` | container ship, containership, container vessel | **ptarmigan** |
| 7 | `n01818515_8964.JPEG` | harvestman, daddy longlegs, Phalangium opilio | **macaw** |
| 8 | `n01843383_6585.JPEG` | ptarmigan | **toucan** |
| 9 | `n02105641_12123.JPEG` | European fire salamander, Salamandra salamandra | **Old English sheepdog, bobtail** |
| 10 | `n02106030_7554.JPEG` | stingray | **collie** |
| 11 | `n02111277_6971.JPEG` | organ, pipe organ | **Newfoundland, Newfoundland dog** |
| 12 | `n02112137_18078.JPEG` | black and gold garden spider, Argiope aurantia | **chow, chow chow** |
| 13 | `n02167151_11226.JPEG` | barn | **ground beetle, carabid beetle** |
| 14 | `n02328150_15419.JPEG` | chiton, coat-of-mail shell, sea cradle, polyplacophore | **Angora, Angora rabbit** |
| 15 | `n02397096_923.JPEG` | container ship, containership, container vessel | **warthog** |
| 16 | `n02486261_7715.JPEG` | parachute, chute | **patas, hussar monkey, Erythrocebus patas** |
| 17 | `n02490219_6536.JPEG` | ground beetle, carabid beetle | **marmoset** |
| 18 | `n02497673_3518.JPEG` | Blenheim spaniel | **Madagascar cat, ring-tailed lemur, Lemur catta** |
| 19 | `n02951358_11450.JPEG` | marmoset | **canoe** |
| 20 | `n02965783_3501.JPEG` | black widow, Latrodectus mactans | **car mirror** |
| 21 | `n03095699_26813.JPEG` | chiton, coat-of-mail shell, sea cradle, polyplacophore | **container ship, containership, container vessel** |
| 22 | `n03208938_5977.JPEG` | castle | **disk brake, disc brake** |
| 23 | `n03218198_598.JPEG` | container ship, containership, container vessel | **dogsled, dog sled, dog sleigh** |
| 24 | `n03325584_10680.JPEG` | ptarmigan | **feather boa, boa** |
| 25 | `n03444034_5021.JPEG` | stingray | **go-kart** |
| 26 | `n03444034_8415.JPEG` | Ibizan hound, Ibizan Podenco | **go-kart** |
| 27 | `n03633091_5578.JPEG` | Angora, Angora rabbit | **ladle** |
| 28 | `n03759954_18744.JPEG` | English springer, English springer spaniel | **microphone, mike** |
| 29 | `n03763968_12741.JPEG` | black and gold garden spider, Argiope aurantia | **military uniform** |
| 30 | `n03854065_64701.JPEG` | wok | **organ, pipe organ** |
| 31 | `n03930630_19004.JPEG` | Old English sheepdog, bobtail | **pickup, pickup truck** |
| 32 | `n04141076_42138.JPEG` | Blenheim spaniel | **sax, saxophone** |
| 33 | `n04141076_42764.JPEG` | ptarmigan | **sax, saxophone** |
| 34 | `n04200800_13215.JPEG` | black and gold garden spider, Argiope aurantia | **shoe shop, shoe-shop, shoe store** |
| 35 | `n04201297_5915.JPEG` | amphibian, amphibious vehicle | **shoji** |
| 36 | `n04201297_759.JPEG` | warthog | **shoji** |
| 37 | `n04344873_14045.JPEG` | siamang, Hylobates syndactylus, Symphalangus syndactylus | **studio couch, day bed** |
| 38 | `n04371774_5827.JPEG` | English springer, English springer spaniel | **swing** |
| 39 | `n04372370_15845.JPEG` | ground beetle, carabid beetle | **switch, electric switch, electrical switch** |
| 40 | `n04398044_6461.JPEG` | black widow, Latrodectus mactans | **teapot** |
| 41 | `n04493381_7677.JPEG` | black and gold garden spider, Argiope aurantia | **tub, vat** |
| 42 | `n04505470_1694.JPEG` | black and gold garden spider, Argiope aurantia | **typewriter keyboard** |
| 43 | `n04548362_37677.JPEG` | bolete | **wallet, billfold, notecase, pocketbook** |
| 44 | `n04596742_11751.JPEG` | harvestman, daddy longlegs, Phalangium opilio | **wok** |
| 45 | `n07584110_3022.JPEG` | black and gold garden spider, Argiope aurantia | **consomme** |
| 46 | `n07584110_7415.JPEG` | container ship, containership, container vessel | **consomme** |
| 47 | `n07753275_1559.JPEG` | swing | **pineapple, ananas** |
| 48 | `n07754684_18594.JPEG` | container ship, containership, container vessel | **jackfruit, jak, jack** |
| 49 | `n07754684_33567.JPEG` | European fire salamander, Salamandra salamandra | **jackfruit, jak, jack** |
| 50 | `n07880968_6174.JPEG` | black and gold garden spider, Argiope aurantia | **burrito** |

---

## 5. 复现说明

从仓库根目录执行 `cd Experiment1` 后，在实验一目录内运行以下命令。将课程数据中的 `experiment_1_infos.json` 和解压后的 `Experiment1_Image/` 放在 `data/Experiment1/` 下。首次使用需下载模型权重。新结果写入 `outputs/Experiment1/`，保留本次提交的结果。

```bash
python -m pip install -r requirements.txt
python detect_noisy_labels.py --data_dir data/Experiment1 --output_dir outputs/Experiment1
```
