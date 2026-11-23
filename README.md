# UP 模型精度验证

使用模型作者的公开配方，对比改版 UP 在 NVIDIA A100/A800 和沐曦 C500 上训练所得的精度，并记录作者源码复跑结果。覆盖四个模型家族、五项任务。

## 精度对比

结果快照为 **2026-11-24（北京时间）**。分类评估使用 ImageNet-1K val 的 50,000 张图，检测评估使用 COCO val2017 的 5,000 张图。已完成的任务采用训练选中的最佳 checkpoint 独立复验。DETR 作者源码采用 150 轮末次发布式 checkpoint。

<!-- accuracy:start -->

| 模型 | 数据集与指标 | 官方配置 | 官方精度 | 改版 UP · NVIDIA A100/A800 | 改版 UP · 沐曦 C500 | 作者源码复跑 |
| --- | --- | --- | --- | --- | --- | --- |
| **ResNet50** | ImageNet-1K · Top-1 | BS 256，SGD / 0.1，224 中心裁剪，最多 600,000 步 | **75.3%** | 训练中 | 训练中 | 原训练源码未公开 |
| **YOLOX-S** | COCO · AP50:95 | BS 64，Nesterov SGD / 0.01，300 轮，AMP | **40.5 AP** | 40.434 AP（-0.066 AP / -0.16%，通过） | 训练中 | 已暂停，待续跑 |
| **YOLO26s 检测** | COCO · 端到端 AP50:95 | BS 128，MuSGD / 0.00038，Objects365v1 权重经 COCO 微调 70 轮，AMP | **47.8 AP** | 47.310 AP（-0.490 AP / -1.03%，通过） | 47.037 AP（-0.763 AP / -1.60%，通过） | 47.308 AP（-0.492 AP / -1.03%，通过） |
| **YOLO26s 分类** | ImageNet-1K · Top-1 | BS 256，MuSGD / 0.1，200 轮，AMP | **76.0%** | 75.232%（-0.768 个百分点 / -1.01%，通过） | 75.172%（-0.828 个百分点 / -1.09%，通过） | 75.222%（-0.778 个百分点 / -1.02%，通过） |
| **DETR R50** | COCO · AP50:95 | BS 32，AdamW / 1e-4（骨干 1e-5），150 轮，FP32 | **39.5 AP** | 39.514 AP（+0.014 AP / +0.04%，通过） | 39.628 AP（+0.128 AP / +0.32%，通过） | 39.819 AP（+0.319 AP / +0.81%，通过） |

<!-- accuracy:end -->

单元格依次给出精度、绝对差和相对差。相对差 = `(实测 − 官方) / 官方 × 100%`，验收阈值为绝对相对差 ≤ 5%。[完整官方配置、出处和实跑差异](results/recipes.md)

YOLOX-S NVIDIA 所选最佳权重为 **40.434 AP**，末轮权重为 **40.441 AP**。YOLO26s 检测作者源码的 **47.308 AP** 来自同一份完整预测的双评估器复核。两条记录均附有 checkpoint 指纹和原始读数。[NVIDIA 记录](cuda/results.json) · [作者源码记录](author-source/results.json)

## 评估环境

| 平台 | GPU | 运行环境 |
| --- | --- | --- |
| NVIDIA | A100-SXM4-40GB、A800-SXM4-80GB | Python 3.12.3，PyTorch 2.10.0+cu126 |
| 沐曦 | MetaX C500 64 GB | Python 3.12.11，PyTorch 2.10.0+metax3.8.1.0，MACA 3.8.1.3 |

## 验证与复现

- [运行验证](verification/README.md) 提供五项任务的权重复验命令，也支持用归档预测离线重算 COCO AP。
- [NVIDIA](cuda/results.json)、[C500](mx-c500/results.json) 和[作者源码](author-source/results.json) 的记录包含评估范围、原始指标与 checkpoint SHA-256。[归档路径与取件方法](results/artifacts.md)

在不加载模型的情况下，可以重建或校验首页的精度表。

```sh
python generate_summary.py
python generate_summary.py --check
```

首页汇总与分平台目录的组织方式参考 [model-verify](https://github.com/xumy1995/model-verify/tree/120d9af31fb022ccec71f1060eee892491341ca1)。
