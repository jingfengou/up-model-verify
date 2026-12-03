# 验证命令

从[实验设置](../results/README.md)选择环境，再按[归档索引](../results/artifacts.md)定位源码、权重和运行配置。以下命令从本仓库根目录执行，变量指向文件在本机的路径。

## 脚本入口

| 任务 | 脚本 | 配置 / 输入 |
| --- | --- | --- |
| UP ResNet50 FAIR、YOLO26s、DETR | [eval_up.py](eval_up.py) | `evaluation_config`、UP 源码与 checkpoint |
| YOLOX-S，UP / Megvii | [eval_yolox.py](eval_yolox.py) | UP `running_config.json` 或 Megvii 权重、COCO |
| YOLO26s，Ultralytics | [eval_ultralytics.py](eval_ultralytics.py) | 对应版本 Ultralytics、数据集与权重 |
| 冻结预测的 COCO AP | [score_coco.py](score_coco.py) | 标准 COCO bbox JSON 和 val2017 标注 |
| 训练计时 | [计时运行说明](../results/epoch-efficiency.md#运行代码与输入) | 归档源码、有效配置和数据集 |
| 历史 ResNet50 MSRA | [eval_resnet50.py](eval_resnet50.py)、[sweep_resnet50.py](sweep_resnet50.py) | MSRA 权重、ImageNet 清单 |

## ResNet50（FAIR）、YOLO26s、DETR · 改版 UP

将记录中的 `evaluation_config` 复制到工作目录，按本机挂载调整数据根目录、清单和标注路径。保持模型、数据预处理、精度、每卡验证 batch 与原评估一致。`UP_SOURCE` 指向包含 `up/` 的实际运行源码根目录。对照归档配置选择 `CUDA_VISIBLE_DEVICES` 和 `--gpus`，沐曦运行使用 `metax_cuda` 环境。

```sh
python verification/eval_up.py \
  --source "$UP_SOURCE" --config "$EVAL_CONFIG" \
  --weights "$WEIGHTS" --output "$OUT" --gpus "$GPUS"
```

评估日志保存至 `$OUT/validation.log`。原生入口按归档配置选择模型架构、EMA、数据集和评估器。

## YOLOX-S

2026-11-27 的统一复验使用 Megvii `419778480`、`pycocotools==2.0.11`，FP32、640×640、单卡 batch 16、置信度阈值 0.001、NMS IoU 阈值 0.65。`COCO` 含 `val2017/` 和 `annotations/instances_val2017.json`。对原生 UP 权重，`UP_SOURCE` 和 `UP_CONFIG` 分别指向训练时的源码和 `running_config.json`。归档的完整训练状态使用 `--trust-up-checkpoint` 加载。[归档索引](../results/artifacts.md#yolox-s-统一评测与修复)

```sh
PYTHONPATH="$UP_SOURCE:$MEGVII_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
  python verification/eval_yolox.py --format up --up-config "$UP_CONFIG" \
  --trust-up-checkpoint --weights "$UP_WEIGHTS" --coco "$COCO" --batch 16
PYTHONPATH="$MEGVII_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
  python verification/eval_yolox.py --format megvii \
  --weights "$MEGVII_WEIGHTS" --coco "$COCO" --batch 16
```

脚本严格加载原网络，只将原生 UP 检测头的三个尺度预测交给 Megvii 解码和评估，末行 JSON 输出 `images`、`ap`、`ap50`。更早的 Megvii Exp 适配权重复验使用其归档的 `98e6a207` 环境和 `--format up`，省略 `--up-config`。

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

输入为标准 COCO bbox JSON 数组。按原始标注的全部 5,000 张图片计分，包括没有预测框的图片。

```sh
python verification/score_coco.py \
  --annotations "$COCO/annotations/instances_val2017.json" \
  --predictions "$PREDICTIONS"
```

YOLO26s 检测源码的最佳权重预测应得到 `47.30835722015356 AP`。预测和标注的 SHA-256 见[作者源码记录](../author-source/results.json)。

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

## YOLOX-S · EMA 与损失检查

使用旧原生 UP 源码和原训练 YAML。`UP_CONFIG` 提供原启动参数，`E285` 必须是包含优化器、调度器和 EMA 的可信第 285 轮完整权重。`OUT` 指向新的结果目录。脚本用原 BaseRunner 从原调度器游标推进恰好一轮，在最后一次验证时截取同一 rank 的 EMA 同步前后权重。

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
