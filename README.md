# UP 模型精度验证

使用模型作者的公开配方，对比改版 UP 在 NVIDIA A100/A800 和沐曦 C500 上训练所得的精度，并记录作者源码复跑结果。覆盖四个模型家族、五项任务。

## 精度对比

下表汇总截至 **2026-11-29（北京时间）** 的 10 组已完训改版 UP 主结果和 5 项作者源码复跑结果。分类评估使用 ImageNet-1K val 的 50,000 张图，检测评估使用 COCO val2017 的 5,000 张图。ResNet50（FAIR）按训练验证的最高 Top-1 选取 checkpoint。YOLOX-S、YOLO26s 和改版 UP 的 DETR 采用训练选中的最佳 checkpoint。DETR 作者源码采用 150 轮的末轮 checkpoint。

<!-- accuracy:start -->

| 模型 | 数据集与指标 | 官方配置 | 官方精度 | 改版 UP · NVIDIA A100/A800 | 改版 UP · 沐曦 C500 | 作者源码复跑 |
| --- | --- | --- | --- | --- | --- | --- |
| **ResNet50（FAIR）** | ImageNet-1K · 单中心裁剪 Top-1 | BS 256，Nesterov SGD / 0.1（第 30、60 轮后 ×0.1），90 轮，FP32，seed 0，224 单中心裁剪 | **75.5%** | 75.448%（-0.052 个百分点 / -0.07%，通过） | 75.432%（-0.068 个百分点 / -0.09%，通过） | 75.746%（+0.246 个百分点 / +0.33%，通过） |
| **YOLOX-S** | COCO · AP50:95 | BS 64，Nesterov SGD / 0.01，300 轮，AMP | **40.5 AP** | 39.345 AP（-1.155 AP / -2.85%，通过） | 39.406 AP（-1.094 AP / -2.70%，通过） | 40.630 AP（+0.130 AP / +0.32%，通过） |
| **YOLO26s 检测** | COCO · 端到端 AP50:95 | BS 128，MuSGD / 0.00038，Objects365v1 权重经 COCO 微调 70 轮，AMP | **47.8 AP** | 47.310 AP（-0.490 AP / -1.03%，通过） | 47.037 AP（-0.763 AP / -1.60%，通过） | 47.308 AP（-0.492 AP / -1.03%，通过） |
| **YOLO26s 分类** | ImageNet-1K · Top-1 | BS 256，MuSGD / 0.1，200 轮，AMP | **76.0%** | 75.232%（-0.768 个百分点 / -1.01%，通过） | 75.172%（-0.828 个百分点 / -1.09%，通过） | 75.222%（-0.778 个百分点 / -1.02%，通过） |
| **DETR R50** | COCO · AP50:95 | BS 32，AdamW / 1e-4（骨干 1e-5），150 轮，FP32 | **39.5 AP** | 39.514 AP（+0.014 AP / +0.04%，通过） | 39.628 AP（+0.128 AP / +0.32%，通过） | 39.819 AP（+0.319 AP / +0.81%，通过） |

<!-- accuracy:end -->

单元格依次给出精度、绝对差和相对差。相对差 = `(实测 − 官方) / 官方 × 100%`，验收阈值为绝对相对差 ≤ 5%。[完整官方配置、出处和实跑差异](results/recipes.md)

YOLOX-S 的 NVIDIA 主结果取修复配方在 A800（8×8）从头训练的最佳权重，达到 **39.345 AP**；C500 修复配方使用 4×16 从头训练，最佳权重为第 292 轮的 **39.406 AP**。两组均达到官方精度 5% 误差要求。上一版 A100 的 37.615 AP 和旧 C500 的 37.717 AP 仍保留于平台历史记录。YOLOX-S 作者源码对最佳权重独立验证后，用 pycocotools 对同一份 COCO 预测重算得到 **40.630 AP**。YOLO26s 检测作者源码的 **47.308 AP** 来自同一份完整预测的双评估器复核。ResNet50 的历史 MSRA 配方和复验见[历史结果](results/recipes.md#resnet50-msra-历史复验)。

## 训练效率

每格列出四张 GPU 每轮合计的计算卡秒，取十轮平均。括号内是相对同任务改版 UP A800 的速度比。三组实现使用相同的训练精度和全局 batch。

<!-- efficiency:start -->

| 模型 | 全局 BS / 训练精度 | 改版 UP · NVIDIA | 改版 UP · 沐曦 C500 | 作者源码复跑 · NVIDIA |
| --- | --- | --- | --- | --- |
| ResNet50（FAIR） | 256 / FP32 | A800 [2,655.6](results/epoch-efficiency-fair-a800.json)（1.000×） | C500 [2,360.3](results/epoch-efficiency-fair-c500.json)（1.125×） | A800 [3,063.9](results/epoch-efficiency-fair-author.json)（0.867×） |
| YOLOX-S | 64 / AMP | A800 [584.3](results/epoch-efficiency-yolox-a800.json)（1.000×） | C500 [903.0](results/epoch-efficiency-yolox-c500.json)（0.647×） | A800 [571.7](results/epoch-efficiency-yolox-author.json)（1.022×） |
| YOLO26s 检测 | 128 / AMP | A800 [627.9](results/epoch-efficiency-detect-a800.json)（1.000×） | C500 [790.1](results/epoch-efficiency-detect-c500.json)（0.795×） | A100 [657.8](results/epoch-efficiency-detect-author.json)（0.955×） |
| YOLO26s 分类 | 256 / AMP | A800 [547.9](results/epoch-efficiency-classify-a800.json)（1.000×） | C500 [646.9](results/epoch-efficiency-classify-c500.json)（0.847×） | A100 [564.6](results/epoch-efficiency-classify-author.json)（0.970×） |
| DETR R50 | 32 / FP32 | A800 [5,602.3](results/epoch-efficiency-detr-a800.json)（1.000×） | C500 [4,768.1](results/epoch-efficiency-detr-c500.json)（1.175×） | A800 [3,307.2](results/epoch-efficiency-detr-author.json)（1.694×） |

<!-- efficiency:end -->

**表中速度比怎么算？** 每张卡先合并重叠的训练计算内核时间，再将四张卡的时间相加。读文件、CPU 解码和预处理、等数据、多卡通信、单独的内存复制、验证和存盘都排除在外。以 FAIR ResNet50 为例，C500 的速度比为 `2,655.6 ÷ 2,360.3 ≈ 1.125×`。A800 与自己的实测时间相除得到 `1.000×`，即使训练中有损耗，这个比值也仍然为 1。

**怎样按各卡算力比较？** 用同任务的原始速度比除以两卡在同一精度、同一运算下的吞吐比。FAIR 的 C500 原始速度为 A800 的 **1.125×**。按正睿列出的 FP32 矩阵 30 与 NVIDIA 的 19.5 计算，相对效率为 **73.1%**；按两台实卡的严格 FP32 矩阵乘校准则为 **72.7%**。三项 AMP 训练按两台实卡的 FP32 矩阵乘速度折算，YOLOX-S、YOLO26s 检测和分类分别为 **41.8%、51.4%、54.7%**。表 3 同列 FP32 和 FP16 规格口径。实跑 C500 料号的原厂逐精度峰值仍待核实。[原始实验、硬件算力与五项训练效率三表](results/epoch-efficiency.md)

## FAIR 与 Megvii 复跑进度

**截至 2026-11-29（北京时间）**。YOLOX-S 修复配方使用全局 batch 64、AMP，共 300 轮。A800 四卡复跑使用 UP-MultiVendor `ef2cdfc`，从头训练，首次 COCO 验证在第 10 轮结束时进行。

| 任务 | 实现与平台 | 当前轮次 | 阶段最佳 | 预计完成（北京时间） |
| --- | --- | --- | --- | --- |
| YOLOX-S · 修复配方 | 原生 UP · A800（8×8） | 300 / 300 | 39.345 AP（第 300 轮） | 已完成，11 月 28 日 20:22 |
| YOLOX-S · 修复配方 | 原生 UP · A800（4×16） | 82 / 300（27.1%） | 29.404 AP（第 80 轮） | 约 11 月 30 日 15:48 |
| YOLOX-S · 修复配方 | 原生 UP · 沐曦 C500（4×16） | 300 / 300 | 39.406 AP（第 292 轮） | 已完成，11 月 29 日 09:12 |
| ResNet50 · FAIR | 改版 UP · A800（4×64） | 90 / 90 | 75.448% Top-1（第 90 轮） | 已完成 |
| ResNet50 · FAIR | 改版 UP · 沐曦 C500（4×64） | 90 / 90 | 75.432% Top-1（第 85 轮） | 已完成 |
| ResNet50 · FAIR | Torch7 源码 · A800（4×64） | 90 / 90 | 75.746% Top-1（第 88 轮） | 已完成，11 月 26 日 00:15 |
| YOLOX-S · Megvii 配方 | 原生 UP · A100（4×16） | 300 / 300 | 37.615 AP（第 299 轮） | 已完成，11 月 26 日 22:40 |
| YOLOX-S · Megvii 配方 | 原生 UP · 沐曦 C500（4×16） | 300 / 300 | 37.717 AP（第 300 轮） | 已完成，11 月 26 日 23:36 |
| YOLOX-S · Megvii 配方 | Megvii 源码 · A800（4×16） | 300 / 300 | 40.630 AP（第 293 轮） | 已完成，11 月 25 日 20:33 |

三份旧 YOLOX-S 最佳权重在同一 Megvii 评估器上分别得到 **37.793 AP**（A100 训练）、**37.908 AP**（C500 训练）和 **40.636 AP**（源码训练）。[逐轮差距与修复内容](results/recipes.md#yolox-s-统一评测与修复) · [训练与验证归档](results/artifacts.md#yolox-s-统一评测与修复)

## 评估环境

| 平台 | GPU | 运行环境 |
| --- | --- | --- |
| NVIDIA | A100-SXM4-40GB、A800-SXM4-80GB | Python 3.12.3，PyTorch 2.10.0+cu126 |
| 沐曦 | MetaX C500 64 GB | Python 3.12.11，PyTorch 2.10.0+metax3.8.1.0，MACA 3.8.1.3 |

## 验证与复现

- [运行验证](verification/README.md) 提供五项任务的权重复验命令，也支持用归档预测离线重算 COCO AP。
- [NVIDIA](cuda/results.json)、[C500](mx-c500/results.json) 和[作者源码](author-source/results.json) 的记录包含评估范围、原始指标与 checkpoint SHA-256。[归档路径与取件方法](results/artifacts.md)
- ResNet50（FAIR）的单批 GPU 计算、卷积反向和 BN 反向耗时已在 A100、A800 和 C500 上测量。[训练效率与源码对照](results/resnet50-fair-efficiency.md)

在不加载模型的情况下，可以重建或校验首页的精度表。

```sh
python generate_summary.py
python generate_summary.py --check
```

首页汇总与分平台目录的组织方式参考 [model-verify](https://github.com/xumy1995/model-verify/tree/120d9af31fb022ccec71f1060eee892491341ca1)。
