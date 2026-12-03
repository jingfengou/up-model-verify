# 实验设置

本页汇总首页结果所用的环境、配置和评估方式。模型训练在 [UP-MultiVendor](https://github.com/jingfengou/UP-MultiVendor) 中完成，本仓库保存验证脚本、结果和归档索引。

## 环境

| 平台 | 设备 | Python | PyTorch |
| --- | --- | --- | --- |
| NVIDIA | A100-SXM4-40GB、A800-SXM4-80GB | 3.12.3 | 2.10.0+cu126 |
| 沐曦 | C500 64 GB | 3.12.11 | 2.10.0+metax3.8.1.0，MACA 3.8.1.3 |

五项 UP 训练计时使用 TorchVision `0.25.0+cu126`（A800）和 `0.25.0+metax3.8.1.0`（C500）。作者源码使用各自的固定版本与依赖，见[验证命令](../verification/README.md)和[训练计时环境](epoch-efficiency.md)。

## 数据集与配置

每份 UP YAML 包含 `runtime`、`dataset`、`net`、`trainer` 和 `saver`，分别指定运行平台、数据集、模型、训练参数和输出目录。下表链接到公开配置；归档中的有效运行配置记录实际路径与覆盖参数。

| 任务 / UP 配置 | 数据集 | 全局 batch | 训练精度 | 训练轮数 |
| --- | --- | ---: | --- | ---: |
| [ResNet50 FAIR](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K | 256 | FP32 | 90 |
| [YOLOX-S](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 | 64 | AMP | 300 |
| [YOLO26s 检测](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | Objects365v1 预训练后在 COCO 微调 | 128 | AMP | 70 轮 COCO 微调 |
| [YOLO26s 分类](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K | 256 | AMP | 200 |
| [DETR R50](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 | 32 | FP32 | 150 |

优化器、学习率、增强、初始化权重、外部源码版本和各组实跑差异见[配方对照](recipes.md)。YOLOX-S 首页 NVIDIA 精度来自 A800 的 8×8 训练，C500 为 4×16；效率实验统一使用四卡、每卡 batch 16。

## 精度评估

| 项目 | 设置 |
| --- | --- |
| 分类数据 | ImageNet-1K val 全部 50,000 张图 |
| 检测数据 | COCO val2017 全部 5,000 张图 |
| 分类指标 | Top-1，首页以百分比表示 |
| 检测指标 | bbox AP50:95，首页以 AP 点数表示 |
| checkpoint 选择 | ResNet50、YOLOX-S、YOLO26s 与 UP DETR 取训练内最佳验证结果；作者 DETR 取第 150 轮权重 |
| 对照基准 | 模型作者发布的指标，来源见 [official.json](official.json) 和[配方对照](recipes.md) |

相对差按 `(实测精度 − 官方精度) / 官方精度 × 100%` 计算，既有实验采用绝对相对差不超过 5% 的验收规则。原始分数、Top-5、AP50、评估日志和权重摘要保存在各平台的结果 JSON 中。

YOLOX-S 的独立对照使用 Megvii `419778480`、FP32、640×640、单卡 batch 16、置信度阈值 0.001、NMS IoU 阈值 0.65。YOLO26s 检测作者结果由同一份预测通过两种评估器复核。DETR 的 UP 验证 batch 为每卡 2，作者源码为每卡 8。完整运行参数见[验证说明](../verification/README.md)。

## 训练效率评估

五项任务、UP A800、UP C500 和作者源码共 15 组实验，每组运行十轮。每卡先合并重叠的计算内核区间，再把四卡时间相加，最后取十轮均值。四张卡各计算 1 秒，合计为 4 卡秒。

计时包含前向、损失、反向和优化器计算；不计 CPU 数据处理、等待、通信、单独内存复制、验证与保存。首页速度比为 `UP A800 卡秒 / 当前卡秒`。

[跨平台训练效率](epoch-efficiency.md)提供逐卡原始记录、硬件信息、FP32 / FP16 算力口径下的相对效率，以及 UP 和作者源码的计时命令。[ResNet50 单批效率](resnet50-fair-efficiency.md)另记录相同输入和初始权重下的单批训练、卷积反向、BN 反向对照。

## 运行与取件

1. 从下表选择平台，在 `results.json` 中找到任务的 `archive_root`、`run`、`checkpoint`、`evaluation_config` 及 SHA-256。
2. 按[归档索引](artifacts.md)取得源码、权重和配置，映射到本机数据路径。
3. 在对应平台环境中按[验证说明](../verification/README.md)运行该模型。重新测训练效率时使用[计时命令](epoch-efficiency.md#运行代码与输入)。
4. 保存日志与指标，更新平台结果 JSON，运行 `python generate_summary.py --update` 和 `python generate_summary.py --check`。

| 记录 | 内容 |
| --- | --- |
| [NVIDIA](../cuda/results.json) | UP 在 A100/A800 上的精度与归档位置 |
| [沐曦 C500](../mx-c500/results.json) | UP 在 C500 上的精度与归档位置 |
| [作者源码](../author-source/results.json) | 作者实现的复跑结果、源码版本与预测文件 |
| [官方基准](official.json) | 任务、指标、验证集规模和公开配方摘要 |
| [训练效率](epoch-efficiency.md) | 十轮逐卡计时与效率对照 |

## 历史实验

[配方对照](recipes.md)保留 ResNet50 MSRA 的 BN 重估、YOLOX-S 的旧配方结果、统一评测和修复过程；[归档索引](artifacts.md)保留对应源码、权重和日志。旧版首页的运行进度保存在 [2026-11-29 运行快照](https://github.com/jingfengou/up-model-verify/blob/2f3f845ff336ea9e95bc51391bf7c3ed33e0f587/README.md#fair-与-megvii-复跑进度)。
