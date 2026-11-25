# 从权重重跑验证

从[归档索引](../results/artifacts.md)定位源码、权重和运行配置。命令使用相应平台的 Linux Python 环境，变量均指向该机器上的文件。验证从可信归档读取 checkpoint。输出写到新的本地目录。

## ResNet50 · MSRA 历史结果

从已重估 BN 的权重计算 Top-1 和 Top-5。ImageNet 目录包含 `val.txt` 和 `images/`。`val.txt` 每行为相对图像路径加从 0 开始的类别编号，使用训练记录中的类标映射。

```sh
python verification/eval_resnet50.py \
  --weights "$WEIGHTS" --imagenet "$IMAGENET" --device cuda:0
```

统一重估 BN 时，将归档内的 `msra.py` 所在目录设为 `MSRA_CODE`。`IMAGENET` 还需包含 `train.txt`，`CACHE` 为新的本地目录。准备步骤固定数据顺序和增强随机数，缓存约 47 GiB 的 FP32 输入。计分进程复用缓存，单进程需独占一张显存足够的 GPU。本次两组均在 64 GB C500 上复验。

```sh
export PYTHONPATH="$MSRA_CODE${PYTHONPATH:+:$PYTHONPATH}"
python verification/sweep_resnet50.py --cache "$CACHE" prepare "$IMAGENET" --workers 16
CUDA_VISIBLE_DEVICES="$GPU" python verification/sweep_resnet50.py \
  --cache "$CACHE" score "$OUT" "$WEIGHTS_DIR"/epoch-*.pth
```

每份权重使用相同的 32,768 张训练图重估 BN，组大小为 32。验证用完整的 50,000 张 ImageNet-1K val，短边 256、224 单中心裁剪，按正确样本数计算 Top-1 和 Top-5。输出包含逐轮 JSON 和该进程的 `best-recalibrated.pth`。分卡运行时，每个进程使用单独的输出目录，合并记录后取 Top-1 最高值。

## YOLOX-S

改版 UP 在匹配平台的 Megvii `98e6a207` 环境中运行。COCO 根目录包含 `val2017/` 和 `annotations/instances_val2017.json`。评估读取 EMA，使用 Megvii 的 640 验证和 FP32，置信度阈值 0.001。

```sh
python verification/eval_yolox.py \
  --weights "$WEIGHTS" --coco "$COCO" --format up --batch 16
```

Megvii 源码 checkpoint 则使用 `--format megvii`，安装对应的 `419778480` 源码。这里提供单卡复查入口，归档的 NVIDIA 改版成绩由训练后四卡评估给出。

## ResNet50（FAIR）、YOLO26s、DETR · 改版 UP

将记录中的 `evaluation_config` 复制到工作目录，按本机挂载调整数据根目录、清单和标注路径。保持模型、数据预处理、精度、每卡验证 batch 与原评估一致。`UP_SOURCE` 指向包含 `up/` 的实际运行源码根目录。对照归档配置选择 `CUDA_VISIBLE_DEVICES` 和 `--gpus`，沐曦运行使用 `metax_cuda` 环境。

```sh
python verification/eval_up.py \
  --source "$UP_SOURCE" --config "$EVAL_CONFIG" \
  --weights "$WEIGHTS" --output "$OUT" --gpus "$GPUS"
```

评估日志保存至 `$OUT/validation.log`。原生入口按归档配置选择模型架构、EMA、数据集和评估器。

## YOLO26s · Ultralytics 源码

检测安装归档版本 `557e95b99c24c5b0d4eb5973d5d54a20a799566a`、`faster-coco-eval==1.6.7` 和 `pycocotools`。COCO 数据 YAML 指向本机完整验证图像和对应的标签。Ultralytics 识别 COCO 数据后生成端到端预测，评估脚本随后核对图像 ID 并用官方 COCO 标注计分。

```sh
python verification/eval_ultralytics.py --task detect \
  --weights "$WEIGHTS" --data "$COCO_YAML" \
  --annotations "$COCO/annotations/instances_val2017.json" --output "$OUT"
```

分类使用 `v8.4.0` 环境，`$IMAGENET_CLASS_FOLDERS` 下的 `val/` 按 ImageNet 类目录组织。验证为单卡 FP16、224、batch 128。

```sh
python verification/eval_ultralytics.py --task classify \
  --weights "$WEIGHTS" --data "$IMAGENET_CLASS_FOLDERS" --output "$OUT"
```

## DETR R50 · Meta 源码

使用归档的 `actual-meta-detr-source.tar.gz` 和其中的 PyTorch 兼容改动。运行 Meta 的原生 `main.py --eval`，采用 4 卡、FP32、每卡 batch 8。`OUT` 为新的本地输出目录。

```sh
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  "$DETR_SOURCE/main.py" --eval --resume "$WEIGHTS" \
  --coco_path "$COCO" --batch_size 8 --num_workers 2 --output_dir "$OUT"
```

## 离线重算 COCO AP

适用于已保存的 COCO bbox 预测 JSON。按原始标注的全部 5,000 张图片计分，包括没有预测框的图片。

```sh
python verification/score_coco.py \
  --annotations "$COCO/annotations/instances_val2017.json" \
  --predictions "$PREDICTIONS"
```

YOLO26s 检测源码的最佳权重预测应得到 `47.30835722015356 AP`。预测和标注的 SHA-256 见[作者源码记录](../author-source/results.json)。
