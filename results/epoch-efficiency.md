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

按[首页](../README.md#安装与运行)安装环境，在[任务 YAML](../configs/) 中指定数据路径和 `experiment: efficiency`，运行 `python run.py configs/resnet50-fair-efficiency.yaml`。结果目录的 `gpu-timing/` 保存逐卡记录，`efficiency.json` 给出每轮卡秒和均值。

表 1 的历史测量使用当时的代码快照。作者源码分别使用 [FAIR Torch7](../verification/run_torch7_epochs.py)、[Megvii / Meta](../verification/stage_reference_epochs.py) 和 [Ultralytics](../verification/train_yolo_author.py) 的训练入口。
