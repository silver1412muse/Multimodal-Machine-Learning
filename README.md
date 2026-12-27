# 多模态机器学习实验

两个实验分别使用多模态模型检测图像标注错误、管理本地文献与图像。各实验的代码、依赖、运行说明和结果均保存在对应目录中。

| 实验 | 任务 | 运行说明 | 报告与结果 |
| --- | --- | --- | --- |
| [实验一](Experiment1/) | 结合 CLIP 与 SigLIP，从 441 张图片中识别 50 张疑似错标图片并预测类别 | [数据准备与复现](Experiment1/README.md) | [实验报告](Experiment1/report.md) · [预测结果](Experiment1/noisy_labels_result.csv) |
| [实验二](Experiment2/) | 使用多语言 MiniLM、CLIP 和 ChromaDB 实现论文语义检索、自动归档与以文搜图 | [安装与命令行示例](Experiment2/README.md) | [演示报告](Experiment2/demo_report.pdf) · [运行结果](Experiment2/assets/) |

## 运行方式

从仓库根目录进入所选实验的文件夹，按照该目录中的 `README.md` 准备数据、安装依赖并运行。建议为两个实验分别创建 Python 虚拟环境。原始数据集和模型权重未随仓库提交。
