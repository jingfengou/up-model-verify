# 跨平台训练效率

## 表 1　原始实验与 GPU 时间

截至 2026 年 12 月 2 日 18:32:48（北京时间），五项任务、三组实现共 15 组计时均已完成。每格为前十轮的平均 GPU 计算卡秒。每轮把四张卡各自的计算时间相加，点击数字可以查看十轮 × 四卡的原始记录。

| 任务 / 公开配方 | 训练数据 / 输入 | 每卡 BS / 精度 | 步/卡/轮 | UP A800 | UP C500 | 作者源码 NVIDIA |
| --- | --- | --- | --- | --- | --- | --- |
| [FAIR ResNet50](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K，224 | 64 / FP32 | 5005 | [2,655.6](epoch-efficiency-fair-a800.json) | [2,360.3](epoch-efficiency-fair-c500.json) | A800 [3,063.9](epoch-efficiency-fair-author.json) |
| [YOLOX-S](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO，UP 448–832，Megvii 480–800 | 16 / AMP | 1849 | [584.3](epoch-efficiency-yolox-a800.json) | [903.0](epoch-efficiency-yolox-c500.json) | A800 [571.7](epoch-efficiency-yolox-author.json) |
| [YOLO26s 检测](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO，640，Objects365 微调 | 32 / AMP | 925 | [627.9](epoch-efficiency-detect-a800.json) | [790.1](epoch-efficiency-detect-c500.json) | A100 [657.8](epoch-efficiency-detect-author.json) |
| [YOLO26s 分类](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K，224 | 64 / AMP | 5005 | [547.9](epoch-efficiency-classify-a800.json) | [646.9](epoch-efficiency-classify-c500.json) | A100 [564.6](epoch-efficiency-classify-author.json) |
| [DETR R50](https://github.com/jingfengou/UP-MultiVendor/blob/51b81251e7fb9551158c3a7c81cbc5df2e12d570/configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO，预训练 R50 | 8 / FP32 | 3696 | [5,602.3](epoch-efficiency-detr-a800.json) | [4,768.1](epoch-efficiency-detr-c500.json) | A800 [3,307.2](epoch-efficiency-detr-author.json) |

计时覆盖训练前向、损失、反向、优化器及窗口内其他训练计算内核。每卡先按名称过滤通信内核，再合并剩余内核的重叠区间，最后跨卡求和。CPU 读文件、解码、预处理和等待、集合通信、独立内存复制、验证和保存均排除。四卡同时各计算 1 秒，合计为 4 卡秒。端到端训练时长需另看墙钟时间。

改版 UP 的五项任务使用同一组平台环境。A800 使用 Python 3.12.3、PyTorch 2.10.0+cu126、TorchVision 0.25.0+cu126。C500 使用 Python 3.12.11、PyTorch 2.10.0+metax3.8.1.0、TorchVision 0.25.0+metax3.8.1.0，平台 SDK 为 MACA 3.8.1.3。YOLOX-S 的两组 UP 使用 `[14,26] × 32` 多尺度。Megvii 源码使用 640 基准和 ±5 个 32 像素步长，作者列的计算工作量随之有差异。作者 FAIR 用 Torch7、cuDNN 9、Nsight Systems，关闭 TF32。作者 YOLOX 使用 Megvii `419778480`，YOLO26 检测使用 Ultralytics `557e95b99`，分类使用 `v8.4.0`，DETR 使用 Meta 训练入口。作者各组的完整依赖锁定清单尚未取得。

## 表 2　各卡算力与速度比

实跑 C500 的板卡料号为 `702-M01301`，64 GB HBM2e、350 W。沐曦产品页确认 PCIe、容量和功耗。所查原厂资料未提供可对应到该料号的分精度峰值。下表 NVIDIA 取原厂，C500 取正睿整机规格另标来源。清华采购型号为 `MXP-C50001`，公告中的 ≥ 表示要求下限，未建立与实跑料号的一一映射。

| 单卡吞吐（TFLOP/s） | A100 SXM4 40GB | A800 SXM4 80GB | C500 | C500 / A800 | C500 数值来源与限制 |
| --- | --- | --- | --- | --- | --- |
| FP32 通用算术 / 矢量 | 19.5 | 19.5 | 15 | 0.769× | 正睿；清华采购下限 ≥15 |
| 严格 FP32 稠密矩阵乘 | 19.5¹ | 19.5¹ | 30 | 1.538× | 正睿矩阵项；清华采购下限 ≥30 |
| TF32 矩阵（NVIDIA 稠密） | 156 | 156 | 120 | 0.769×² | 正睿 TF32 |
| FP16 通用算术（非 Tensor） | 78 | 未单列 | 未单列 | — | A100 白皮书单列此项 |
| FP16 矩阵（NVIDIA 稠密） | 312 | 312 | 240 | 0.769×² | 正睿 FP16 |
| BF16 矩阵（NVIDIA 稠密） | 312 | 312 | 240 | 0.769×² | 正睿 BF16；清华下限 ≥240 |
| BF16 通用算术（非 Tensor） | 39 | 未单列 | 未单列 | — | A100 白皮书单列此项 |
| TF32 / FP16 / BF16 结构化稀疏 | 312 / 624 / 624 | 312 / 624 / 624 | 未核实 | — | 现有训练没有 2:4 稀疏证据 |
| FP32 矩阵 / 矢量（36/18 假设） | 19.5¹ / 19.5 | 19.5¹ / 19.5 | 36 / 18 | 1.846× / 0.923× | [54 的公开出处](https://www.mirrorfrog.com/docs/cards/others/metax-c500/)为第三方汇编，待核对原厂板型 |
| FP32 矩阵 + 矢量合计 | 无对应项 | 无对应项 | 54（36+18 假设） | — | 跨单元算术和，没有单次 GEMM 分母 |
| 实测严格 FP32 稠密 SGEMM | 19.1221 | 19.1698 | 29.6618 | 1.547× | 同一脚本和矩阵形状，关闭 TF32 |

¹ A100 的 19.5 是常规 CUDA Core 的 FP32 峰值。严格 FP32 的稠密矩阵乘可以用这条执行路径，表中在两个比较维度引用同一数值。TF32 Tensor Core 对乘数使用较短尾数，不能用 156 代表严格 FP32。

² 正睿列出 TF32、FP16、BF16 各档，未写明稀疏性和累加精度。0.769× 和由此得出的训练比值，以这些数值适用于同一稠密运算为条件。FP16 和 BF16 在规格表分列，训练时的精度比例由实际算子决定。

[NVIDIA A100 架构白皮书，表 1、表 3](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [NVIDIA A800 原厂规格，第 1 页](https://www.deepbaytech.com/images/nvidia-a800-datasheet-nvidia-a4-2521686-zhCN.pdf) · [沐曦 C500 产品页](https://www.metax-tech.com/prod.html?cid=107&id=21) · [正睿 C500 整机](https://www.zrway.com/shop/item/1004895.html)及[该机的规格正文](https://www.zrway.com/api/product/getFeatureModule/?sku=1004895) · [清华采购要求](https://sbgysfw.sysc.tsinghua.edu.cn/#/publish/1A215B1D1CB22CB760B2DF6E084A1580)与[成交型号](https://sbgysfw.sysc.tsinghua.edu.cn/#/publish/1A22A071E9522CB77370123FF7923851)。

上述原厂峰值中两款 NVIDIA 的共同项目均为 1.000×，因此这些项目的 C500/A100 和 C500/A800 相同。实测 SGEMM 则分别为 **1.551×** 和 **1.547×**。

严格 FP32 实测使用相同的 8192 × 8192 稠密矩阵，预热 10 次后取 21 次用时的中位数，以一次乘加计两次运算。三份回执含逐次计时与误差校验。[脚本](../verification/calibrate_dense_fp32.py) · [A100](fp32-sgemm-a100.json) · [A800](fp32-sgemm-a800.json) · [C500](fp32-sgemm-c500.json)

## 表 3　按算力口径归一的训练效率比

以同一任务的改版 UP A800 为 100%。原始计算速度比 `S = A800 卡秒 / C500 卡秒`。设两卡在同一口径下的单卡吞吐为 `P_A`、`P_C`，则相对效率 `R = S ÷ (P_C / P_A)`。只有每轮有效工作量可比时，R 才能解释成两卡相对各自算力基准的利用程度。A800 自比恒等于 100%；测绝对利用率还需要实际 FLOPs，AMP 还需各精度的工作量。

| 任务 / 训练精度 | 原始计算速度比 | FP32 矩阵 30（正睿） | FP32 实测 SGEMM | FP32 矩阵 36（假设） | FP32 矢量 15 / 18（参考 / 假设） | AMP 按 FP16 240² |
| --- | --- | --- | --- | --- | --- | --- |
| FAIR ResNet50 / FP32 | 1.125× | 73.1% | 72.7% | 60.9% | 146.3% / 121.9% | — |
| YOLOX-S / AMP | 0.647× | 42.1% | 41.8% | 35.1% | 84.1% / 70.1% | 84.1% |
| YOLO26s 检测 / AMP | 0.795× | 51.7% | 51.4% | 43.0% | 103.3% / 86.1% | 103.3% |
| YOLO26s 分类 / AMP | 0.847× | 55.0% | 54.7% | 45.9% | 110.1% / 91.7% | 110.1% |
| DETR R50 / FP32 | 1.175× | 76.4% | 75.9% | 63.6% | 152.7% / 127.3% | — |

三项 AMP 训练都使用表 1 的四卡十轮计时。每行只有一个实测速比，各列用不同的硬件算力比作分母。例如 YOLOX-S 的 C500 速度为 A800 的 0.6471 倍。按 FP32 矩阵规格折算，`0.6471 ÷ (30 / 19.5) ≈ 42.1%`，按 FP16 矩阵规格折算，`0.6471 ÷ (240 / 312) ≈ 84.1%`。要知道关闭 AMP 后的训练速度，需要另跑纯 FP32 训练。

FP32 实测 SGEMM 列使用两台实卡的矩阵乘结果，矢量列使用矢量峰值。FP16 列沿用表 2 的稠密假设²，尚无两台实卡的 FP16 矩阵乘校准。超过 100% 表示 C500 在该口径下的相对效率高于 A800。原始 JSON 的 `fp32_factor` 和 `mean_a100_equivalent_card_s` 使用实测 FP32 标尺。

以 FAIR 为例，原始计算速度是 `2,655.6 / 2,360.3 = 1.125×`。按正睿矩阵规格归一后是 `1.125 / (30 / 19.5) = 73.1%`，按两卡实测矩阵乘是 **72.7%**，若 C500 矩阵峰值为 36 则是 **60.9%**。用 A100 作为统一标尺时，`A100 等效卡秒 = 实测卡秒 × 本卡吞吐 / A100 同口径吞吐`。按实测 SGEMM，FAIR 的 A800 和 C500 各折合 **2,662.2** 和 **3,661.3** A100 卡秒，两数相除同样得到 72.7%。

### 运行代码与输入

表 1 的链接是公开 UP 配方。十轮运行使用当时归档的源码和有效配置，在单独目录插入计时器，保留原学习率和增强调度。逐任务优化器、学习率和训练轮数见[配方表](recipes.md)。以下为 Linux 平台环境中的训练入口。`VERIFY` 是本仓库绝对路径；`COCO_ROOT`、`UP_IMAGENET_ROOT` 等指向本机数据。`PLATFORM` 为 `a800` 或 `c500`，`BACKEND` 分别为 `nvidia` 或 `metax_cuda`。归档训练快照、初始化权重和获准访问的 ImageNet 需要自行准备。

- **FAIR（UP）**。预备目录包含归档 `source-v2.tar.gz`、`launch-native.sh` 及分阶段的 ImageNet 视图。以下运行已插桩的 UP 源码，传入四卡和实际逐卡 batch。[插桩代码](../verification/prepare_fair_epoch_timing.py)

```bash
python "$VERIFY/verification/prepare_fair_epoch_timing.py" "$ARCHIVE" "$DATA_STAGE" "$FRESH_RUN"
export UP_IMAGENET_ROOT="$FRESH_RUN/imagenet" UP_FAIR_OUTPUT_ROOT="$FRESH_RUN/output"
cd "$FRESH_RUN/source-v2"
python -m up train --ng 4 --display 20 --config configs/benchmarks/reference_aligned/resnet50_fair_native.yaml --opts runtime.platform "$BACKEND" runtime.expected_world_size 4 dataset.train.batch_sampler.kwargs.batch_size 64 dataset.test.batch_sampler.kwargs.batch_size 64
```

- **YOLOX-S（UP）**。从归档导出本次修复版 YAML 与平台扩展，生成的 `source/` 是运行时的 Python 源码。有效 YAML 的 SHA-256 为 `221b652511d4db31a703f488356bf59b6acfd40721dd1a5eef03771cf329b2ad`。[准备脚本](../verification/prepare_yolox_epoch_timing.py)

```bash
python "$VERIFY/verification/prepare_yolox_epoch_timing.py" "$ARCHIVE" "$FRESH_RUN" "$PLATFORM"
cd "$FRESH_RUN"
export PYTHONPATH="$PWD/source${PYTHONPATH:+:$PYTHONPATH}" UP_COCO_ROOT="$COCO_ROOT"
ln -s "$COCO_ROOT" coco
python -m up train --ng 4 --launch pytorch --port 29637 --display 20 --config "$PWD/source/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml" --opts runtime.platform "$BACKEND"
```

- **YOLO26s 检测、分类及 DETR（UP）**。`TASK` 依次取 `detect`、`classify`、`detr`。准备脚本核验归档配方 SHA-256、训练步数与轮数，写入 `archived-train.yaml`。启动脚本需要与任务目录放在同一父目录；在已配好的 C500 容器里运行时设 `UP_INSIDE_C500=1`。路径须在实际执行训练的环境中可见。按任务设置归档 YAML 与启动脚本引用的数据、权重和源码变量。检测保留 Objects365 初始化，NVIDIA 去除旧的 `resume_model`。[准备脚本](../verification/stage_reference_epochs.py) · [实际训练入口及参数](../verification/train_reference_task.sh)

```bash
export UP_PYTHON="$(command -v python)"
mkdir -p "$LANE"
cp "$VERIFY/verification/train_reference_task.sh" "$LANE/"
python "$VERIFY/verification/stage_reference_epochs.py" "$TASK" "$ARCHIVED_SOURCE" "$TRAIN_CONFIG" "$LANE/$TASK" "$ARCHIVED_RECIPE_SHA256"
bash "$LANE/train_reference_task.sh" "$PLATFORM" "$TASK"
```

- **作者源码**。FAIR 在带归档 `input.json` 的运行目录执行 `python "$VERIFY/verification/run_torch7_epochs.py"`，使用四卡 Torch7 命令和 Nsight 的逐轮 NVTX 标记。YOLOX 和 DETR 的 `TASK` 分别改用 `yolox-author`、`detr-author`，按上一段插桩并运行，均在 A800。YOLO26 检测和分类使用 A100，在含该任务原始 `recipe.json` 的独立目录运行下列命令，分别设置固定版本源码 `YOLO26_DETECT_SOURCE` 或 `YOLO26_CLASSIFY_SOURCE`。检测还需 `COCO_YOLO_YAML` 与 `OBJECTS365_WEIGHTS`，分类需 `IMAGENET_ROOT`。两者都按原运行目录准备 `yolo11n.pt`（Ultralytics 的 AMP 检查权重）与 `recipe.json` 引用的模型文件，并导出训练所用的环境变量。分类还需 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。数据和模型初始化遵循原配方。[FAIR](../verification/run_torch7_epochs.py) · [Megvii 与 Meta](../verification/stage_reference_epochs.py) · [Ultralytics 回调及精度设置](../verification/train_yolo_author.py)

```bash
# TASK=detect-author 或 classify-author；YOLO26_SOURCE 是该任务的固定源码目录
PYTHONPATH="$YOLO26_SOURCE${PYTHONPATH:+:$PYTHONPATH}" python -m torch.distributed.run --standalone --nproc_per_node=4 "$VERIFY/verification/train_yolo_author.py" "$TASK"
```

训练数据与计时窗口见[回执汇总器](../verification/summarize_fair_epochs.py)和[计算内核计时器](../verification/epoch_kernel_timer.py)。仓库保留十轮每卡时间；原始逐内核跟踪与内部运行快照未随公开仓库分发。克隆项目后运行 `python generate_summary.py --check` 可校验首页汇总。
