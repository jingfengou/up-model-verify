# UP Model Verify

本项目记录 [UP-MultiVendor](https://github.com/jingfengou/UP-MultiVendor) 在不同显卡上的模型精度和训练效率，提供权重复验、COCO 离线评分和训练计时脚本。目前包含 ResNet50、YOLOX-S、YOLO26s 和 DETR 的五项任务，以及模型作者源码的对照结果。

[实验设置](results/README.md) · [验证命令](verification/README.md) · [训练框架与显卡适配](https://github.com/jingfengou/UP-MultiVendor)

## 结果

### 精度

分类使用 ImageNet-1K 验证集的 50,000 张图，检测使用 COCO val2017 的 5,000 张图。

<!-- accuracy:start -->

| 模型 | 数据集与指标 | 官方精度 | UP · NVIDIA A100/A800 | UP · 沐曦 C500 | 作者源码 |
| --- | --- | ---: | ---: | ---: | ---: |
| **ResNet50（FAIR）** | ImageNet-1K · 单中心裁剪 Top-1 | **75.5%** | 75.448% | 75.432% | 75.746% |
| **YOLOX-S** | COCO · AP50:95 | **40.5 AP** | 39.345 AP | 39.406 AP | 40.630 AP |
| **YOLO26s 检测** | COCO · 端到端 AP50:95 | **47.8 AP** | 47.310 AP | 47.037 AP | 47.308 AP |
| **YOLO26s 分类** | ImageNet-1K · Top-1 | **76.0%** | 75.232% | 75.172% | 75.222% |
| **DETR R50** | COCO · AP50:95 | **39.5 AP** | 39.514 AP | 39.628 AP | 39.819 AP |

<!-- accuracy:end -->

### 训练效率

下表为四卡每轮 GPU 计算时间之和，取十轮平均，单位为**卡秒/轮**。括号为相对 UP A800 的速度比，计算方法是 `A800 卡秒 ÷ 当前卡秒`。

<!-- efficiency:start -->

| 模型 | 全局 BS / 训练精度 | 改版 UP · NVIDIA | 改版 UP · 沐曦 C500 | 作者源码复跑 · NVIDIA |
| --- | --- | --- | --- | --- |
| ResNet50（FAIR） | 256 / FP32 | A800 [2,655.6](results/epoch-efficiency-fair-a800.json)（1.000×） | C500 [2,360.3](results/epoch-efficiency-fair-c500.json)（1.125×） | A800 [3,063.9](results/epoch-efficiency-fair-author.json)（0.867×） |
| YOLOX-S | 64 / AMP | A800 [584.3](results/epoch-efficiency-yolox-a800.json)（1.000×） | C500 [903.0](results/epoch-efficiency-yolox-c500.json)（0.647×） | A800 [571.7](results/epoch-efficiency-yolox-author.json)（1.022×） |
| YOLO26s 检测 | 128 / AMP | A800 [627.9](results/epoch-efficiency-detect-a800.json)（1.000×） | C500 [790.1](results/epoch-efficiency-detect-c500.json)（0.795×） | A100 [657.8](results/epoch-efficiency-detect-author.json)（0.955×） |
| YOLO26s 分类 | 256 / AMP | A800 [547.9](results/epoch-efficiency-classify-a800.json)（1.000×） | C500 [646.9](results/epoch-efficiency-classify-c500.json)（0.847×） | A100 [564.6](results/epoch-efficiency-classify-author.json)（0.970×） |
| DETR R50 | 32 / FP32 | A800 [5,602.3](results/epoch-efficiency-detr-a800.json)（1.000×） | C500 [4,768.1](results/epoch-efficiency-detr-c500.json)（1.175×） | A800 [3,307.2](results/epoch-efficiency-detr-author.json)（1.694×） |

<!-- efficiency:end -->

环境、配置、checkpoint 选择和运行命令见[实验设置](results/README.md)；计时范围与原始逐卡记录见[训练效率](results/epoch-efficiency.md)。

## Quickstart

### 1. 获取项目

```bash
git clone https://github.com/jingfengou/up-model-verify.git
cd up-model-verify
python generate_summary.py --check
```

结果表检查只需要 Python。复跑模型使用对应平台的 [UP-MultiVendor 环境](https://github.com/jingfengou/UP-MultiVendor#quickstart)，数据集、权重和配置从[归档索引](results/artifacts.md)定位。

### 2. 从权重复跑

以四卡 ResNet50 为例，将下面路径改为归档文件在本机的位置。`--config` 使用记录中的 `evaluation_config`，`--output` 指向新的结果目录。

```bash
python verification/eval_up.py \
  --source /data/UP-MultiVendor \
  --config /data/runs/resnet50/checkpoints/running_config.json \
  --weights /data/runs/resnet50/checkpoints/ckpt_best.pth \
  --output /data/verify/resnet50 \
  --gpus 4
```

运行后查看 `/data/verify/resnet50/validation.log`。YOLOX-S、作者源码和 COCO 离线评分的命令见[验证说明](verification/README.md)。

### 3. 更新结果表

把新结果写入对应平台的 `results.json`，再生成首页表格：

```bash
python generate_summary.py --update
python generate_summary.py --check
```

## 文档

| 内容 | 入口 |
| --- | --- |
| 环境、数据集、配置与评估规则 | [实验设置](results/README.md) |
| 各模型的权重复验命令 | [验证说明](verification/README.md) |
| 官方配方、来源和历史实验 | [配方对照](results/recipes.md) |
| checkpoint、日志、源码和 SHA-256 | [归档索引](results/artifacts.md) |
| 五项任务的训练计时 | [跨平台训练效率](results/epoch-efficiency.md) |
| ResNet50 单批训练与算子计时 | [ResNet50 效率](results/resnet50-fair-efficiency.md) |

提交结果和代码的约定见[贡献指南](CONTRIBUTING.md)。

## Citation

引用结果时，请注明模型、平台和所用结果的 Git commit，并引用对应模型的[原始论文或官方实现](results/recipes.md)。本仓库可按以下方式引用：

```bibtex
@misc{up_model_verify,
  title = {UP Model Verify},
  howpublished = {\url{https://github.com/jingfengou/up-model-verify}}
}
```
