# 验证脚本说明

本目录的脚本只负责复跑和计分，不负责训练，也不自动下载数据、权重或外部源码。请先读根目录 [README](../README.md) 的“验证工作流”和 [results/artifacts.md](../results/artifacts.md) 的归档索引，再选择下面的任务。

## 入口选择

| 目标 | 脚本 |
|---|---|
| 改版 UP 的分类/检测验证 | eval_up.py |
| YOLOX-S 统一口径评估 | eval_yolox.py |
| YOLO26s 作者源码评估 | eval_ultralytics.py |
| DETR 作者源码评估 | 直接运行归档的 Meta main.py |
| 冻结 COCO 预测离线计分 | score_coco.py |
| ResNet50 BN 重估和 checkpoint sweep | sweep_resnet50.py |

所有输出写入新的本地目录。运行时应保存命令、源码 commit、配置、设备和环境版本，结果回填到平台 JSON 前先运行 `python generate_summary.py --check`。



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

2026-11-27 的统一复验使用 Megvii `419778480`、`pycocotools==2.0.11`，FP32、640×640、单卡 batch 16、置信度阈值 0.001、NMS IoU 阈值 0.65。`COCO` 含 `val2017/` 和 `annotations/instances_val2017.json`。对原生 UP 权重，`UP_SOURCE` 和 `UP_CONFIG` 分别指向训练时的源码和 `running_config.json`。先按平台记录核对权重和配置的 SHA-256。以下旧检查点含完整训练状态，完整 pickle 加载仅用于这些来源已核实的文件。[归档索引](../results/artifacts.md#yolox-s-统一评测与修复)

```sh
PYTHONPATH="$UP_SOURCE:$MEGVII_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
  python verification/eval_yolox.py --format up --up-config "$UP_CONFIG" \
  --trust-up-checkpoint --weights "$UP_WEIGHTS" --coco "$COCO" --batch 16
PYTHONPATH="$MEGVII_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
  python verification/eval_yolox.py --format megvii \
  --weights "$MEGVII_WEIGHTS" --coco "$COCO" --batch 16
```

脚本严格加载原网络，只将原生 UP 检测头的三个尺度预测交给 Megvii 解码和评估，末行 JSON 输出 `images`、`ap`、`ap50`。更早的 Megvii Exp 适配权重复验使用其归档的 `98e6a207` 环境和 `--format up`，省略 `--up-config`。

**复验一次 EMA 的 BN 同步。** 使用旧原生 UP 源码和原训练 YAML。`UP_CONFIG` 提供原启动参数，`E285` 必须是包含优化器、调度器和 EMA 的可信第 285 轮完整权重。`OUT` 指向尚不存在的个人 AFS 子目录。脚本用原 BaseRunner 从原调度器游标推进恰好一轮，在最后一次验证时截取同一 rank 的 EMA 同步前后权重。

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$UP_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
  python verification/replay_yolox_ema_sync.py --recipe "$ORIGINAL_YAML" \
  --config "$UP_CONFIG" --checkpoint "$E285" --epoch 285 --coco "$COCO" --output "$OUT"
for tag in before after; do
  PYTHONPATH="$UP_SOURCE:$MEGVII_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
    python verification/eval_yolox.py --format up --up-config "$UP_CONFIG" \
    --weights "$OUT/ema-$tag-sync.pth" --coco "$COCO" --batch 16
done
```

`capture.json` 列出发生变化的张量、实际迭代数和 L1 状态。两份快照只包含 EMA 张量，可用默认的 `weights_only` 路径读取。另可用 `python verification/compare_yolox_losses.py --up-config "$UP_CONFIG"` 对相同原始预测检查损失和输入梯度；该测试使用 CPU FP32。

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
