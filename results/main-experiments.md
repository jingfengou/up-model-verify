# 主实验复现指南

| 模型（官方源码） · 训练 YAML | 数据集 / 指标 | 卡数 × 每卡 batch · 训练配置 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · C500 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [FAIR ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [`resnet50`](../configs/recipes/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 4×64 · 90 轮，FP32，Nesterov SGD，LR 0.1 | 75.5% | 75.448%（A800） | 75.432%（−0.021%） | 75.746% |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [`yolox-s`](../configs/recipes/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 | 40.5 AP | 39.336 AP（A800） | 39.406 AP（+0.177%） | 40.630 AP |
| [YOLO26s 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [`yolo26-det`](../configs/recipes/yolo26s_detect.yaml) | COCO 2017 / 端到端 AP50:95 | 4×32 · Objects365v1 微调 70 轮，AMP，MuSGD，LR 0.00038 | 47.8 AP | 47.310 AP（A100） | 47.037 AP（−0.576%） | 47.308 AP |
| [YOLO26s 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [`yolo26-cls`](../configs/recipes/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1 | 76.0% | 75.232%（A100） | 75.172%（−0.080%） | 75.222% |
| [DETR R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [`detr`](../configs/recipes/detr_r50.yaml) | COCO 2017 / AP50:95 | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） | 39.5 AP | 39.514 AP（A800） | 39.628 AP（+0.288%） | 39.819 AP |

C500 括号内的相对精度差 = `(C500 − 改版 UP NVIDIA) / 改版 UP NVIDIA × 100%`。

## 训练效率

### 当前结果 · C500 相对作者源码

相对效率（%）= 65 × 同窗口作者源码 NVIDIA 每步 GPU 计算耗时 ÷ UP C500 每步 GPU 计算耗时。折算采用 NVIDIA 19.5、C500 30 TFLOP/s 的 FP32 矩阵峰值。低于 60% 记为效率预警。

| 任务 | 作者源码参照 | 每卡 GPU ms/步（作者 / C500） | C500 相对效率 | 四卡计时窗口 |
| --- | --- | ---: | ---: | --- |
| FAIR ResNet50 | A800 | 153.04 / 117.90 | 84.38% | 前十轮 |
| YOLOX-S | A800 | 77.29 / 122.09 | 41.15% | 前十轮 |
| YOLO26s 检测 | A100 | 177.77 / 213.54 | 54.11% | 优化前十轮 |
| YOLO26s 分类 | A100 | 28.20 / 32.31 | 56.72% | 前十轮 |
| DETR R50 | A800 | 223.437 / 222.643 | **65.23%** | 修复后首轮计时，3,696 步 |

DETR 使用 FP32 张量，AMP 关闭，仅允许卷积 TF32。旧版关闭卷积 TF32，C500 同窗口为 323.521 ms/步。修复版 150 轮 AP 待复评，页首精度来自原版完整训练。YOLO26s 检测另以官方 A800 同一首轮的 187.145 ms 为参照，八项改写使 C500 从 213.296 降至 182.474 ms，效率从 57.03% 升至 66.66%。[DETR 复测](https://app.notion.com/p/42da6486ce2d81d8b7f7e4dee4092c8e) · [YOLO26s 复测](https://app.notion.com/p/42da6486ce2d81b690b0e783eefbb045)

### 表 1　原始实验记录（GPU 卡秒/轮）

每轮累加四张卡的训练计算时间，取前十轮均值。计时排除 CPU 读盘与预处理、卡间通信、独立内存复制、验证和保存。

| 任务 | 数据集 / 输入 | 每卡 batch / 精度 | 步/卡/轮 | UP · A800 | UP · C500 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | ImageNet-1K，224 | 64 / FP32 | 5,005 | 2,655.6 | 2,360.3 | 3,063.9（A800） |
| YOLOX-S | COCO，UP 448–832，作者 480–800 | 16 / AMP | 1,849 | 584.3 | 903.0 | 571.7（A800） |
| YOLO26s 检测 | COCO，640 | 32 / AMP | 925 | 627.9 | 790.1 | 657.8（A100） |
| YOLO26s 分类 | ImageNet-1K，224 | 64 / AMP | 5,005 | 547.9 | 646.9 | 564.6（A100） |
| DETR R50 | COCO，多尺度 | 8 / FP32 | 3,696 | 5,602.3 | 4,768.1 | 3,307.2（A800） |

### 表 2　不同口径的单卡峰值（TFLOP/s）

| 计算口径 | A100 SXM4 40 GB | A800 SXM4 80 GB | C500 | C500 / A800 |
| --- | ---: | ---: | ---: | ---: |
| FP32 矩阵（严格 FP32） | 19.5 | 19.5 | 30 | 1.538× |
| FP32 矢量 | 19.5 | 19.5 | 15 | 0.769× |
| FP16 矩阵 | 312 | 312 | 240 | 0.769× |
| BF16 矩阵 | 312 | 312 | 240 | 0.769× |
| TF32 矩阵 | 156 | 156 | 120 | 0.769× |
| FP16 通用算术 | 78 | — | — | — |
| BF16 通用算术 | 39 | — | — | — |
| 结构化稀疏矩阵（TF32 / FP16 / BF16） | 312 / 624 / 624 | 312 / 624 / 624 | — | — |

NVIDIA 的 19.5 是 CUDA Core FP32 峰值，严格 FP32 矩阵乘也用这条路径。C500 取正睿整机规格，实测板型的分项峰值待沐曦确认。FP16、BF16、TF32 矩阵按稠密规格比较，正睿未注明稀疏性和累加精度。[A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [A800 规格](https://www.deepbaytech.com/images/nvidia-a800-datasheet-nvidia-a4-2521686-zhCN.pdf) · [正睿 C500 规格](https://www.zrway.com/api/product/getFeatureModule/?sku=1004895)

### 表 3　历史对照 · 相同 UP 实现在两平台的前十轮效率（UP A800 = 100%）

| 任务 | 训练精度 | 速度比 C500/A800 | 按 FP32 矩阵 | 按 FP32 矢量 | 按 FP16 矩阵 |
| --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | FP32 | 1.125× | 73.1% | 146.3% | — |
| YOLOX-S | AMP | 0.647× | 42.1% | 84.1% | 84.1% |
| YOLO26s 检测 | AMP | 0.795× | 51.7% | 103.3% | 103.3% |
| YOLO26s 分类 | AMP | 0.847× | 55.0% | 110.1% | 110.1% |
| DETR R50 | FP32 | 1.175× | 76.4% | 152.7% | — |

速度比 = 表 1 的 UP A800 卡秒 ÷ UP C500 卡秒。相对效率 = 速度比 ÷ 表 2 的同口径峰值比。三项 AMP 的各列共用同一次训练计时。

## 安装与运行

在 Linux 机器下载本仓库和固定版本的 UP、DETR、Ultralytics。子模块使用 Git 中的原始换行，供模型适配器校验源码摘要。

```bash
git -c core.autocrlf=false clone --recurse-submodules https://github.com/jingfengou/up-model-verify.git
cd up-model-verify
```

**NVIDIA A800 / A100**

```bash
docker run --rm -it --gpus all --shm-size=16g -v "$PWD:/work" -w /work \
  -e PLATFORM=nvidia -e CUDA_HOME=/usr/local/cuda -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  nvidia/cuda:12.6.3-devel-ubuntu24.04 bash
```

**沐曦 C500**　镜像登录与驱动要求见 [C500 安装指南](https://github.com/jingfengou/UP-MultiVendor/blob/main/docs/platform/METAX_C500.md)。

```bash
docker run --rm -it --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  -v "$PWD:/work" -w /work -e PLATFORM=metax_cuda -e CUDA_HOME=/opt/maca/tools/cu-bridge \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 bash
```

在容器内选择页首表中的任务名。两个 YOLO26 任务使用不同版本的 Ultralytics，每个任务单独建环境。

```bash
apt-get update && apt-get install -y git curl unzip util-linux build-essential libgl1 libglib2.0-0t64 python3.12-dev python3.12-venv ca-certificates
TASK=yolox-s  # resnet50 / yolox-s / yolo26-det / yolo26-cls / detr
if [[ "$PLATFORM" == metax_cuda ]]; then
  /opt/conda/bin/python3 -m venv --system-site-packages ".venv-$PLATFORM-$TASK"
else
  python3.12 -m venv ".venv-$PLATFORM-$TASK"
fi
source ".venv-$PLATFORM-$TASK/bin/activate"
bash scripts/main_experiment.sh install "$TASK"
```

### 准备数据和权重

```bash
# resnet50 和 yolo26-cls 首次下载前，用有 ImageNet-1K 访问权限的账号执行 hf auth login
bash scripts/main_experiment.sh prepare "$TASK"
```

默认将数据、权重和 Torch 缓存分别写入 `data/`、`weights/`、`torch/`。可在准备和运行前导出 `UP_BENCH_ROOT` 指向同一数据盘。检测任务使用 COCO 2017，分类使用 ImageNet-1K。DETR 训练使用 TorchVision 的 ResNet50 ImageNet-1K V1 骨干。YOLO26 检测从 Objects365v1 权重微调，两项 YOLO26 训练均使用 `yolo11n.pt` 做 AMP 检查。[各任务输入](../configs/README.md)

### 训练、独立评分与计时

```bash
bash scripts/main_experiment.sh run "$TASK" accuracy --ng 4
RUN=/path/to/run  # 填上一步输出的 Run directory
bash scripts/main_experiment.sh evaluate "$TASK" "$RUN/outputs/checkpoints/ckpt_best.pth" --ng 1
bash scripts/main_experiment.sh run "$TASK" efficiency --ng 4
```

每次运行在 `runs/<平台>/` 下创建新目录，并记录 UP 和本仓库的提交号。`evaluate` 分批预测整个验证集，写出 `predictions.jsonl`，再调用 `up eval`。效率实验保留原训练日程，测量前十轮，`efficiency.json` 中的 `mean_card_s` 对应表 1。[原始计时记录](epoch-efficiency.md) · [计时配置](../configs/recipes/efficiency.yaml)

| 任务 | 文件 | 与主表对照的指标 |
| --- | --- | --- |
| `resnet50` | `outputs/results/metrics.json` | 最大 `top1`（%） |
| `yolox-s` | `outputs/results/metrics.json` | 最大 `bbox.AP` × 100 |
| `yolo26-det` | NVIDIA 用 `offline-ap.log`，C500 用 `eval.log` | NVIDIA 用 `ap`，C500 用 `metrics/mAP50-95(B)` × 100 |
| `yolo26-cls` | `eval.log` | `metrics/accuracy_top1` × 100 |
| `detr` | `eval.log` | `bbox.AP` × 100 |

YOLOX-S 主表取训练期间最佳 EMA 验证成绩。用各平台最佳权重独立复测，A800 为 39.331 AP，C500 为 39.401 AP。

验证仓库原有 A800 归档使用 8×8，YOLOX-S 为 39.345 AP。上表使用 4×16。[八卡记录](../cuda/results.json)
