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
| YOLO26s 检测 · Ultralytics 源码 | 对应运行的 `ultralytics-source.zip`、`source-sha256.json` 与 `compat/sitecustomize.py` |
| YOLO26s 分类 · Ultralytics 源码 | [v8.4.0](https://github.com/ultralytics/ultralytics/tree/v8.4.0)，原验证入口见对应运行的 `entry.py` |

已完训 NVIDIA YOLOX-S 的评估、训练日志及第 292 和 300 轮权重归档于 A800 个人 AOSS 的 `runs/yolox-s/nvidia-up-a800-35803/20261124-01`。原始运行保存在 A800 AFS。早期 `35438` 的 YOLO26s 检测日志显示 47.3 AP。主表采用带权重和完整预测的新复跑结果 47.308 AP。

历史配方、完整验证日志和阶段结果见各平台 `up/INDEX.md`。A100 AOSS 的 `reports/20261123-01/results-and-reproduction-20261123-01.tar.gz` 保存首批对比报告、配置差异和原版 UP 实验记录。
