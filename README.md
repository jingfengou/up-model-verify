# UP 模型精度验证

这个仓库只负责一件事：**把 UP-MultiVendor 的训练结果、模型作者源码结果和硬件平台结果放在同一套可复核的评测协议下比较**。

- 训练、模型注册、设备后端和推理入口在 [UP-MultiVendor](https://github.com/jingfengou/UP-MultiVendor)。
- 本仓库保存跨平台精度表、权重与配置归档、独立验证脚本、冻结预测和离线评分结果。
- 结果表由 `cuda/results.json`、`mx-c500/results.json`、`author-source/results.json` 和 `results/official.json` 驱动；不要手工改表格后跳过生成检查。

## 1. 先看结果，再看复现路径

<!-- accuracy:start -->

| 模型 | 数据集与指标 | 官方配置 | 官方精度 | 改版 UP · NVIDIA A100/A800 | 改版 UP · 沐曦 C500 | 作者源码复跑 |
| --- | --- | --- | --- | --- | --- | --- |
| **ResNet50（FAIR）** | ImageNet-1K · 单中心裁剪 Top-1 | BS 256，Nesterov SGD / 0.1（第 30、60 轮后 ×0.1），90 轮，FP32，seed 0，224 单中心裁剪 | **75.5%** | 75.448%（-0.052 个百分点 / -0.07%，通过） | 75.432%（-0.068 个百分点 / -0.09%，通过） | 75.746%（+0.246 个百分点 / +0.33%，通过） |
| **YOLOX-S** | COCO · AP50:95 | BS 64，Nesterov SGD / 0.01，300 轮，AMP | **40.5 AP** | 39.345 AP（-1.155 AP / -2.85%，通过） | 39.406 AP（-1.094 AP / -2.70%，通过） | 40.630 AP（+0.130 AP / +0.32%，通过） |
| **YOLO26s 检测** | COCO · 端到端 AP50:95 | BS 128，MuSGD / 0.00038，Objects365v1 权重经 COCO 微调 70 轮，AMP | **47.8 AP** | 47.310 AP（-0.490 AP / -1.03%，通过） | 47.037 AP（-0.763 AP / -1.60%，通过） | 47.308 AP（-0.492 AP / -1.03%，通过） |
| **YOLO26s 分类** | ImageNet-1K · Top-1 | BS 256，MuSGD / 0.1，200 轮，AMP | **76.0%** | 75.232%（-0.768 个百分点 / -1.01%，通过） | 75.172%（-0.828 个百分点 / -1.09%，通过） | 75.222%（-0.778 个百分点 / -1.02%，通过） |
| **DETR R50** | COCO · AP50:95 | BS 32，AdamW / 1e-4（骨干 1e-5），150 轮，FP32 | **39.5 AP** | 39.514 AP（+0.014 AP / +0.04%，通过） | 39.628 AP（+0.128 AP / +0.32%，通过） | 39.819 AP（+0.319 AP / +0.81%，通过） |

<!-- accuracy:end -->

表格单元格依次给出精度、绝对差和相对差；相对差 = `(实测 − 官方) / 官方 × 100%`。当前验收阈值为绝对相对差不超过 5%。完整配方、数据集、checkpoint 选择和历史实验见 [results/recipes.md](results/recipes.md)，权重和运行目录见 [results/artifacts.md](results/artifacts.md)。

## 2. 快速检查仓库是否一致

无需加载模型即可重建或检查首页结果表：

```sh
python generate_summary.py
python generate_summary.py --check
```

`--check` 失败时先检查四份 JSON 是否完整、字段是否符合归档格式，再提交结果文档。脚本生成的首页表格是结果 JSON 的视图，不是新的数据源。

## 3. 验证工作流

每次新增平台或新 checkpoint 都按同一顺序执行：

1. 固定源码 commit、YAML、数据集版本、环境版本和 checkpoint SHA-256。
2. 用对应平台的推理脚本跑完整验证集，输出逐图预测或验证日志。
3. 用统一评估器计分；COCO 预测可用 `verification/score_coco.py` 离线重算。
4. 保存评估命令、实际配置、设备/驱动/Torch/SDK 版本和原始指标。
5. 将结果写入对应平台目录的 `results.json`，再运行 `generate_summary.py --check`。
6. 只有完整验证集、权重和配置都可追溯时，才更新首页主表。

## 4. 最短验证命令

下面的命令都需要把变量替换成当前机器上的路径；脚本不会替你下载数据、权重或厂商环境。

### 4.1 改版 UP 的 ResNet50、YOLO26s、DETR

```sh
python verification/eval_up.py \
  --source "$UP_SOURCE" --config "$EVAL_CONFIG" \
  --weights "$WEIGHTS" --output "$OUT" --gpus "$GPUS"
```

`EVAL_CONFIG` 应从归档配置复制，并只调整本机数据根目录、清单和输出路径；不要改变模型、预处理、精度或评估集。

### 4.2 YOLOX-S

```sh
PYTHONPATH="$UP_SOURCE:$MEGVII_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
  python verification/eval_yolox.py --format up \
  --up-config "$UP_CONFIG" --trust-up-checkpoint \
  --weights "$UP_WEIGHTS" --coco "$COCO" --batch 16
```

统一口径是 COCO val2017 全部 5,000 张图、FP32、640 输入、置信度阈值 0.001、NMS IoU 阈值 0.65。Megvii 源码和 EMA 同步复验命令见 [verification/README.md](verification/README.md)。

### 4.3 离线重算 COCO AP

```sh
python verification/score_coco.py \
  --annotations "$COCO/annotations/instances_val2017.json" \
  --predictions "$PREDICTIONS"
```

预测文件必须覆盖完整验证集；没有检测框的图片也要保留。该脚本用于冻结预测后的独立计分，不会替代模型推理或权重验收。

## 5. 目录和文件职责

| 路径 | 职责 |
|---|---|
| `verification/` | 可复跑的评估、评分、短训和一致性检查脚本 |
| `cuda/results.json` | NVIDIA 运行环境和结果记录 |
| `mx-c500/results.json` | 沐曦 C500 运行环境和结果记录 |
| `author-source/results.json` | 模型作者源码复跑记录 |
| `results/official.json` | 官方发布指标与来源 |
| `results/recipes.md` | 官方配方、实际配方和历史差异说明 |
| `results/artifacts.md` | checkpoint、日志、源码和 SHA-256 的归档索引 |
| `results/resnet50-fair-efficiency.md` | ResNet50 训练/算子效率对照 |
| `generate_summary.py` | 从 JSON 生成首页结果表并检查一致性 |

## 6. 归档规范

一条正式结果至少要能回答：使用了哪份源码、哪份 YAML、哪份权重、哪套数据、哪台设备、哪个环境、哪条命令，以及评估输出是否覆盖完整验证集。请同时记录：

- Git commit、外部源码 commit 和配置文件 SHA-256；
- checkpoint、预测文件和标注文件的 SHA-256；
- 设备型号、驱动、Python、PyTorch、TorchVision、厂商 SDK 和评估器版本；
- global batch、每卡 batch、精度模式、随机种子、输入尺寸、阈值和 NMS 设置；
- 输出目录、日志位置、最佳 checkpoint 的选择规则和原始指标。

只保留“通过”而不保存失败尝试会让结果无法审计；历史实验应放进 `results/` 归档，并在说明中标记是否属于主表。

## 7. 详细入口

- [验证脚本说明](verification/README.md)
- [官方配方与实跑对齐](results/recipes.md)
- [权重、日志和数据归档](results/artifacts.md)
- [训练与算子效率](results/resnet50-fair-efficiency.md)
- [主框架平台接入接口](https://github.com/jingfengou/UP-MultiVendor/blob/main/docs/platform/ADDING_VENDOR.md)
