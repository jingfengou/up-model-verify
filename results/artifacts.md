# 权重、配置和评估归档

各平台的 `results.json` 包含 `archive_root`、`run`、`checkpoint`、`evaluation` 和 SHA-256。路径读法为 `根目录/run/字段路径`。正式归档的 `archive.json` 还记录了全部文件大小与 SHA-256。

| 根目录 ID | 路径 |
| --- | --- |
| `a100-aoss` | `/mnt/data1/up` |
| `a100-afs` | `/mnt/data/oujingfeng/up`（A100） |
| `a800-aoss` | `/mnt/oujingfeng-aoss-rwd/up` |
| `a800-afs` | `/mnt/data/oujingfeng/up`（A800） |
| `c500-afs` | `/mnt/afs/oujingfeng/up` |

对照当前仓库记录检查权重和预测文件。

```sh
sha256sum "$WEIGHTS" "$PREDICTIONS"
```

准备复验环境时按任务取出对应的源代码快照。下表路径均相对于相应平台的 `up` 根目录。

| 任务和实现 | 源码快照 |
| --- | --- |
| ResNet50 / YOLOX-S · NVIDIA 改版 UP | `code/nvidia-author-recipe/20261123-01`（A100）或 `code/a800-author-recipe/20261123-01`（A800） |
| ResNet50 / YOLOX-S · C500 改版 UP | `code/c500-handoff/20261123-01` 与 `code/c500-yolo26-and-msra/20261123-01` |
| YOLO26s 分类 · NVIDIA 改版 UP | `code/nvidia-up-yolo26-classify/20261123-01/actual-up-yolo26-classify-source.tar.gz` |
| YOLO26s 检测 · NVIDIA 改版 UP | `code/nvidia-up-yolo26-detect/20261123-01/actual-up-yolo26-detect-source.tar.gz` |
| YOLO26s 检测 / 分类、DETR · C500 改版 UP | `code/c500-up-recipe-source/20261123-01/actual-up-c500-source.tar.gz`，检测配置见对应运行归档 |
| DETR · NVIDIA 改版 UP | `code/nvidia-up-detr/20261123-01/actual-up-detr-source.tar.gz` |
| DETR · Meta 源码 | `code/meta-detr/20261123-01/actual-meta-detr-source.tar.gz` |
| YOLOX-S · Megvii 源码续跑 | A800 AFS `code/official-yolox-resume/20261124-02/yolox-source.tar.gz`，基于 `419778480`，含 [COCO 扩展加载补丁](../author-source/compat/yolox-cocoeval-rank-local.patch) |
| YOLO26s 检测 · Ultralytics 源码 | 对应运行的 `ultralytics-source.zip`、`source-sha256.json` 与 `compat/sitecustomize.py` |
| YOLO26s 分类 · Ultralytics 源码 | [v8.4.0](https://github.com/ultralytics/ultralytics/tree/v8.4.0)，原验证入口见对应运行的 `entry.py` |

此前使用 Megvii Exp 的两组 YOLOX-S 结果仍归档于 A800 个人 AOSS 的 `runs/yolox-s/nvidia-up-a800-35803/20261124-01` 和 C500 AFS 的 `runs/yolox-s/c500-up/20261124-01`。本轮原生 UP BaseRunner 续训已完成，A100 和 C500 的训练日志、配置、最佳权重及末轮权重分别归档于下表的 `yolox-a100-4gpu-resume-e110` 和 `yolox-c500-4gpu-resume-e110`。早期 `35438` 的 YOLO26s 检测日志显示 47.3 AP。主表采用带权重和完整预测的新复跑结果 47.308 AP。

两端 ResNet50 的末轮 BN 重估权重、可续训权重、日志和评估分别归档于 A100 个人 AOSS 的 `runs/resnet50/nvidia-up-a100-35441/20261124-01` 和 C500 个人 AFS 的 `runs/resnet50/c500-up/20261124-01`。C500 YOLOX-S 的第 293 轮最佳权重、第 300 轮权重和评估归档于 `runs/yolox-s/c500-up/20261124-01`。三个目录均附训练配置、执行记录和已回读校验的 `archive.json` 文件清单。

历史 MSRA ResNet50 的统一 BN 复验归档位于 A100 个人 AOSS 的 `runs/resnet50/nvidia-up-a100-35441/20261124-02` 和 C500 个人 AFS 的 `runs/resnet50/c500-up/20261124-02`。每个目录包含 92 条逐轮结果、最佳 BN 重估权重、对应的可续训权重、训练配置和复验源码。`evaluation.json` 记录共同的 BN 和验证设置，`archive.json` 可用于回读校验。此前发布的权重哈希见 [NVIDIA 历史记录](https://github.com/jingfengou/up-model-verify/blob/0d0968750a107f5c2ff12f18b6941f501d7abce5/cuda/results.json) 和 [C500 历史记录](https://github.com/jingfengou/up-model-verify/blob/0d0968750a107f5c2ff12f18b6941f501d7abce5/mx-c500/results.json)。

后续 Megvii 多卡续跑将上表的源码快照解包到独立工作目录，将 `datasets/COCO` 绑定到当前节点的数据目录，再通过原生 `tools/train.py` 使用原运行的实验配置和恢复 checkpoint。输出写到新的 AFS 目录。快照中的 COCO C++ 扩展由 rank 0 独立加载，预编译扩展缺失时可在该 rank 的本地缓存中编译。

在解包后的 Megvii 源码根目录运行 [COCO 扩展回归脚本](../author-source/compat/check_yolox_cocoeval.py)。`VERIFY` 指向本仓库根目录，`EMPTY_CACHE` 指向本机新建的空目录。回归从单图 COCO 评估进入一次分布式反传和优化器更新。使用两张已分配的 NVIDIA GPU 时，将 `--backend gloo` 改为 `--backend nccl` 并按分配设置 `CUDA_VISIBLE_DEVICES`。检测已安装到 `yolox.layers` 的扩展时追加 `--preinstalled`。

```sh
CUDA_VISIBLE_DEVICES="" TORCH_EXTENSIONS_DIR="$EMPTY_CACHE" \
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  "$VERIFY/author-source/compat/check_yolox_cocoeval.py" --backend gloo
```

历史配方、完整验证日志和阶段结果见各平台 `up/INDEX.md`。A100 AOSS 的 `reports/20261123-01/results-and-reproduction-20261123-01.tar.gz` 保存首批对比报告、配置差异和原版 UP 实验记录。

## FAIR 与 Megvii 复跑

| 实验 | 根目录 ID | 相对路径 |
| --- | --- | --- |
| ResNet50 · 原生 UP NVIDIA | `a800-afs` | `runs/native-author-recipes-20261124-01/fair-a800` |
| ResNet50 · 原生 UP C500 | `c500-afs` | `runs/native-author-recipes-20261124-01/fair-c500` |
| YOLOX-S · 原生 UP NVIDIA | `a100-afs` | `runs/native-author-recipes-20261124-01/yolox-a100-4gpu-resume-e110` |
| YOLOX-S · 原生 UP C500 | `c500-afs` | `runs/native-author-recipes-20261124-01/yolox-c500-4gpu-resume-e110` |
| ResNet50 · FAIR Torch7 源码 | `a800-afs` | `runs/fair-resnet50-20261124-01/fair-source-a800-35803-02` |
| YOLOX-S · Megvii 源码 | `a800-afs` | `live/yolox-s/megvii-source-a800-35807-20261124-01/yolox-01` |

原生 UP 目录内的 `launch.txt`、`train.log` 和 `checkpoints/running_config.json` 保存启动参数、日志及生效配置。父目录的 `source-v2.tar.gz` 保存源代码和配方，SHA-256 为 `d91a4268f613d46a59d6b237e65f606e528eeabb9d26e32fa19976880965c399`。

FAIR Torch7 源码的 `comparison.json` 记录完整验证集最高单裁剪 Top-1 及对应的模型、优化器权重。Megvii 源码的 `yolox-best-validation.log` 记录最佳权重的独立验证，`verification-20261126-01/` 保存复算用的预测和 COCO 标注。文件路径及 SHA-256 见[作者源码结果](../author-source/results.json)。

上表的两组 FAIR ResNet50 和上一版原生 UP YOLOX-S 均已完训。各自 AFS 目录下的 `checkpoints/ckpt_best.pth` 对应 `results/metrics.json` 的最高验证成绩。最佳权重、评估记录和配置的 SHA-256 见 [NVIDIA 结果](../cuda/results.json) 和 [C500 结果](../mx-c500/results.json)。

## YOLOX-S 统一评测与修复

| 实验 | 根目录 ID | 相对路径 |
| --- | --- | --- |
| NVIDIA 主结果 · A800 8×8 · 39.345 AP | `a800-afs` | `runs/yolox-s-up-official-20261127-02-a8008/`，最佳权重 `outputs/checkpoints/ckpt_best.pth`，逐轮验证 `outputs/results/metrics.json` |
| 同配方四卡复跑 · A800 4×16 | `a800-afs` | `runs/yolox-s-megvii-a8004-20261128-01/`，源码 `main-ef2cdfc.tar`，日志 `logs/train.log`，权重 `outputs/checkpoints/` |
| C500 主结果 · 4×16 · 39.406 AP | `c500-afs` | `runs/yolox-s-up-repair-20261127-01/yolox-s-up-official-20261127-02-c500/`，最佳权重 `outputs/checkpoints/ckpt_best.pth`，末轮权重 `outputs/checkpoints/ckpt_e300.pth`，完整验证 `outputs/results/metrics.json`，日志 `logs/train.log` |
| 旧 A100 最佳权重与 Megvii 源码最佳权重的统一复验 | `a800-afs` | `benchmarks/yolox-megvii-up-recheck-20261127-01/`，结果分别为 `native-model-e299.log`、`validation-megvii-positive.log` |
| 旧 C500 最佳权重的同口径复验 | `a800-afs` | `benchmarks/yolox-megvii-up-recheck-20261127-01/native-c500-e300/`，含 `eval.log`、原始 `ckpt_best.pth` 和 `running_config.json` |
| 第 280、285 轮统一复验及 EMA 的 BN 同步前后对照 | `a100-afs` | `benchmarks/yolox-e286-ema-sync-replay-20261127-01/`，`pair-03/` 保存前后权重及 `capture.json`，`unified-fp32/` 保存六份完整评估日志和 [paired-metrics.json 的副本](yolox-s-noaug-ema.json) |
| 修复后从头训练 · NVIDIA A800 | `a800-afs` | `runs/yolox-s-up-repair-20261127-03/` |
| 修复后从头训练 · 沐曦 C500 | `c500-afs` | `runs/yolox-s-up-repair-20261127-01/` |

统一复验沿用上表三份归档权重。A100 和 C500 的训练配置分别与平台 `results.json` 的 `evaluation_config_sha256` 一致。修复后的 A800、C500 目录均保存 `source-a23b415/`、`preflight.log`、`train.log` 和 `outputs/checkpoints/running_config.json`。两端生效配置均核对为 4×16、全局 batch 64、FP16 AMP、300 轮，`random_seed: null`；仅平台选择与启动时的绝对路径不同。两端源快照中的配方 YAML 和 YOLOX 增强、骨干、PAFPN、BaseRunner、COCO 数据集及 hook 文件哈希一致；该实现已由 PR #1 合并至 [UP-MultiVendor main，提交 `e90ccc`](https://github.com/jingfengou/UP-MultiVendor/commit/e90cccdd45e62493b8584665f5b0e0245ee2dd6c)。配方 YAML SHA-256 为 `5cbc82abfb5544be518ba3a9773e89c2a28c59a696b22eae94c6fc1e64a63daa`。训练按配置将后续权重写入 `outputs/checkpoints/`，完整 COCO 验证结果写入 `outputs/results/metrics.json`。[官方增强和残差对齐说明](recipes.md#yolox-s-统一评测与修复)

两端首份完整权重 `outputs/checkpoints/ckpt_e5.pth` 已从宿主机 AFS 回读。A800 的 SHA-256 为 `ac76da9a6873e7b84edaf9a33161a8cd5f0559aeed287540875ca201b8ba683a`，C500 为 `82cba0467bdb426b4d3cc56c5f44729c4c76f26e47c2324c94c274ff20924f85`。C500 容器内部挂载点是 `/task`，跨容器请按 `ckpt_e*.pth` 实际文件名取权重；本次运行的 `ckpt_latest.pth` 是使用容器内路径的软链接。A800 统一评测目录内的 `fixed-input-loss-parity.log` 记录 6 组固定输入的损失和梯度检查。

源码前四次 COCO 验证分属四段训练。以下路径相对 A800 个人 AFS 的 `/mnt/data/oujingfeng/`：第 10 轮在 `up-restart-checkpoints-20261120/35803-yolox/yolox-training.log`，第 20 轮在 `a800-resume-20261120-01/35803/yolox-02/from-scratch/train_log.txt`，第 30 轮在 `a800-resume-20261122-01/35803/yolox-01/from-scratch/train_log.txt`，第 40 轮在 `a800-resume-20261123-01/35807/yolox-01/from-scratch/train_log.txt`。第 50 轮起见上表 Megvii 源码目录的 `from-scratch/train_log.txt`。
