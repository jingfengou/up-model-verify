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

¹ A100 的 19.5 是常规 CUDA Core 的 FP32 峰值。严格 FP32 的稠密矩阵乘可以用这条执行路径，表中在两个比较维度引用同一数值。TF32 Tensor Core 对乘数使用较短尾数，不能用 156 代表严格 FP32。

² 正睿列出 TF32、FP16、BF16 各档，未写明稀疏性和累加精度。0.769× 和由此得出的训练比值，以这些数值适用于同一稠密运算为条件。FP16 和 BF16 在规格表分列，训练时的精度比例由实际算子决定。

[NVIDIA A100 架构白皮书，表 1、表 3](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [NVIDIA A800 原厂规格，第 1 页](https://www.deepbaytech.com/images/nvidia-a800-datasheet-nvidia-a4-2521686-zhCN.pdf) · [沐曦 C500 产品页](https://www.metax-tech.com/prod.html?cid=107&id=21) · [正睿 C500 整机](https://www.zrway.com/shop/item/1004895.html)及[该机的规格正文](https://www.zrway.com/api/product/getFeatureModule/?sku=1004895) · [清华采购要求](https://sbgysfw.sysc.tsinghua.edu.cn/#/publish/1A215B1D1CB22CB760B2DF6E084A1580)与[成交型号](https://sbgysfw.sysc.tsinghua.edu.cn/#/publish/1A22A071E9522CB77370123FF7923851)。

A100 与 A800 的上述同口径峰值相同，换算到任一款的规格比相同。

## 表 3　按规格归一的训练效率比

| 任务 | 训练精度 | A800 卡秒/轮 | C500 卡秒/轮 | 速度比 C500/A800 | FP32 矩阵 | FP32 矢量 | AMP 按 FP16 矩阵 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | FP32 | 2,655.6 | 2,360.3 | 1.125× | 73.1% | 146.3% | — |
| YOLOX-S | AMP | 584.3 | 903.0 | 0.647× | 42.1% | 84.1% | 84.1% |
| YOLO26s 检测 | AMP | 627.9 | 790.1 | 0.795× | 51.7% | 103.3% | 103.3% |
| YOLO26s 分类 | AMP | 547.9 | 646.9 | 0.847× | 55.0% | 110.1% | 110.1% |
| DETR R50 | FP32 | 5,602.3 | 4,768.1 | 1.175× | 76.4% | 152.7% | — |

速度比 = A800 卡秒 ÷ C500 卡秒。相对效率 = 速度比 ÷ 同口径峰值比（C500 / A800）。A800 自比为 100%，绝对利用率还需要每轮实际 FLOPs。三项 AMP 的各列共用同一次训练计时。 例如 YOLOX-S 按 FP32 矩阵为 `0.6471 ÷ (30/19.5) = 42.1%`，按 FP16 矩阵为 `0.6471 ÷ (240/312) = 84.1%`。A100 等效卡秒 = 实测卡秒 × 本卡规格 ÷ A100 同口径规格。

### 三项 AMP 任务的 GPU 算子耗时

表 3 的 FP32 矩阵列以 30 ÷ 19.5 = 1.538 倍的规格比归一，三项 AMP 任务依次为 42.1%、51.7%、55.0%。实际 AMP 训练还要做匹配、张量拼接、卷积和参数更新。下表给出这些任务实际多用了多少 GPU 时间。计时合并每卡非通信计算内核的执行区间，排除了 CPU 读文件、等待、卡间通信和独立 memcpy 事件。由计算内核执行的张量复制、类型转换计入。

| 任务 | 十轮单卡毫秒/步，A800 → C500 | 差值 | 四卡复测中定位到的操作，C500 − A800 |
| --- | ---: | ---: | --- |
| YOLOX-S | 79.01 → 122.09 | +43.08 | 正样本匹配 +32.10，其中动态匹配的 `topk` +13.12。匹配之外的前向 `cat`（张量拼接）另多用 12.05。 |
| YOLO26s 检测 | 169.70 → 213.54 | +43.84 | 前向 +33.03，其中 `copy_` +7.59、`fill_` +3.80、`cat` +2.59。MuSGD 参数更新 +12.10，其中 `mm` +2.77、`mul` +1.94、`add` +1.89。 |
| YOLO26s 分类 | 27.37 → 32.31 | +4.95 | MuSGD 参数更新 +2.87，其中原位加法 `add_` +0.53、`copy_` +0.39、`mul` 和 `add` 各 +0.34。前向 +1.44，其中 BatchNorm +0.83。 |

**YOLOX-S 的 TopK 在正样本匹配中。** 归档实现先用候选框与真实框的 IoU 确定每个真实框的正样本数，再为每个真实框调用 `topk` 选择代价最低的候选框。十轮内两卡每卡每步平均调用 TopK 内核 313.2 和 312.8 次。复测时，动态匹配内的 `aten::topk` 从 9.69 增至 22.82 毫秒。另一次固定输入对照（单卡、每批 8 张、800 × 800）中，`gatherTopK` 两次独立测量也都约为 A800 5.4、C500 12.0 毫秒/步。

**如何读复制开销。** 正式实验前 16 步，按内核名称识别的复制或类型转换与显式 NCHW ↔ NHWC 转换合计，检测为 22.54 → 28.81 毫秒/步，分类为 3.07 → 2.99，YOLOX-S 为 22.15 → 20.61。仅比较名称含 copy 的内核会放大跨平台差距。检测首段的填充、索引相关内核分别多用 6.18、5.40 毫秒，而 BatchNorm 少用 9.91 毫秒。分类首段的已识别逐元素加乘、填充、卷积输入梯度分别多用 2.16、0.97、0.92 毫秒。

**采样范围。** 十轮均值核对了三任务、两平台共 240 条逐轮逐卡回执。正式实验保留了各卡前 16 步的逐内核耗时，十轮回执保留总耗时和调用次数。复测沿用归档训练配方，四卡运行，在 rank 0 关联 PyTorch 算子、训练阶段与 GPU 内核。YOLOX-S 采了 11 个两步窗口（第 24–25 步至第 124–125 步，每隔十步取样，步号从 0 开始），两侧分别有 6,718 和 6,681 个真实框。记录的 640 × 640 是多尺度调整前的尺寸，两侧逐步最终分辨率和样本内容未核实。YOLO26s 两任务各采第 14–15、24–25 步。检测每步图像尺寸与框数相同。复测每步 GPU 毫秒（A800 → C500）为 YOLOX-S 78.72 → 128.97、检测 164.49 → 209.21、分类 29.04 → 33.09。表中阶段包含其下属算子，部分反向内核只有算子归属。差值先按未取整时间计算。各项差值用于定位，十轮的逐算子损耗占比仍未知。

[逐窗口算子、阶段与首段内核数据](amp-operator-timing.json)

### 函数级归因与同输入对照

YOLOX-S 的两处热点都能在同一张 C500 上通过改写显著提速。YOLO26s 检测的标签分配也有逐元素一致的改法。两个 YOLO26s 优化器的批量改写均有数值误差，最终训练精度尚待验证。下表均为 GPU 计算内核时间，单位为毫秒。每行比较同一段工作，行间计时范围各异。

| 任务与归档函数 | 对照的工作范围 | A800 原实现 → 改写 | C500 原实现 → 改写 | 验证结果 |
| --- | --- | ---: | ---: | --- |
| YOLOX-S · `YoloxFocus.forward`，`cspdarknet.py:83` | 16 张 832×832 FP32 输入，channels-last。四个隔点切片 `cat` 改为一次重排，到卷积前为止 | 0.67 → 0.21 | 17.00 → 0.69 | 数值和输出步幅逐项相同。同一 C500、同形状用 NCHW 跑原实现为 0.73 ms，改写为 0.87 ms，收益集中在 channels-last 路径。 |
| YOLOX-S · `OTAMatcher.dynamic_k_matching`，`roi_supervisor.py:265–271` | 固定同一训练批的 16 张图、237 个 GT。逐 GT `.item()` 和 `topk` 改为逐图批量选取，截止处并列的行走原路径 | 12.31 → 4.63 | 25.00 → 9.20 | 匹配数、类别、IoU、索引和更新后的掩码逐项相同。含 CPU 同步的墙钟中位数分别为 29.77 → 13.81 和 44.09 → 16.56 ms。 |
| YOLO26s 检测 · `TaskAlignedAssigner.select_topk_candidates`，`tal.py:236–244` | FP32 `[32,53,8400]`，K=10，保持训练的确定性设置。K 次 `scatter_add_` 合成一次，计完整函数 | 2.40 → 0.93 | 5.31 → 2.10 | 输出逐元素相同。另测两种 GT 数和 K=5/10，四个组合均通过。 |
| YOLO26s 检测 · `MuSGD.step → muon_update → zeropower_via_newtonschulz5`，`muon.py:50–52` | 一次更新中的 126 个真实矩阵。保留逐矩阵归一化，将同形状的五轮 BF16 迭代批量执行 | 21.78 → 9.17 | 24.67 → 10.75 | 两卡相对 L2 误差为 1.01% / 0.64%。 |
| YOLO26s 分类 · 同一函数链，另一归档版本 `muon.py:51–53` | 一次更新中的 40 个真实矩阵，同样的批量对照 | 7.84 → 5.41 | 8.81 → 6.50 | 两卡相对 L2 误差为 0.78% / 0.47%。 |

**检测还有哪些函数耗时。** 四卡训练回放在 rank 0 的第 14–15 步，归到 `TaskAlignedAssigner` 各调用行的 GPU 时间合计为 15.14 → 33.60 ms/步。`select_topk_candidates` 第 240 行的逐候选散写多用 3.44 ms。`select_candidates_in_gts` 第 316–317 行先算框边距再取最小值，其中减法多用 1.42 ms，`amin` 多用 1.60 ms。UP 包装层 `YOLO26ForUP.forward` 第 75 行将图像转为 FP32，其中 `copy_` 多用 1.93 ms。`Detect.forward_head` 第 140 行拼接多尺度分类分数，多用 1.32 ms。与分类共用的正交化函数在检测前述窗口为 17.91 → 25.06 ms/步。

**分类的函数分布。** 在第 14–15 步，`BatchNorm2d.forward` 调用 `batch_norm` 为 2.88 → 3.88 ms/步。`zeropower_via_newtonschulz5` 为 7.87 → 8.90 ms/步，其中第 38–39 行转 BF16 和原位除法分别多用 0.28、0.25 ms。`MuSGD.step` 第 221 行把 Muon 更新写回参数，多用 0.30 ms。单独复测每步 39 次 BatchNorm 前向，固定相同输入和 channels-last 步幅后，A800 为 1.52、C500 为 3.83 ms，固定 NCHW 则为 2.96、5.05 ms，布局转换在计时之外。可确认 BatchNorm 后端在该工作负载上有持续差距。

**如何区分实现和硬件。** Focus 以相同输入和步幅对照，改写使两卡差距从 16.33 缩至 0.48 ms，定位到 C500 的 channels-last 切片拼接路径。批量匹配后同一批次仍差 4.57 ms，检测散写合并后仍差 1.17 ms。这些差值同时包含框架、厂商内核、驱动与芯片。MuSGD 的小矩阵批量执行两卡均受益，数值误差和最终训练指标需要单独验证。

**采样方法。** 两平台用各自归档训练环境，四卡运行，在 rank 0 第 14–15 步将内核关联到 Python 调用行。函数对照独占单卡，分别预热 5 次，交替测 15 次同步墙钟与 3 次 GPU 内核区间并取中位数。匹配与正交化回放使用 A800 步 12 的真实张量并跨卡比对输入哈希。Focus 和检测散写使用训练中观测到的尺寸、步幅和固定生成的输入。诊断改写的整轮速度与收敛指标尚未测量。检测归档绑定 Ultralytics `557e95b99`，分类绑定 `8.4.0`。公开 UP 主分支 `796f08f` 中，对应的 YOLOX 拼接在 `cspdarknet.py:116`，逐 GT TopK 在 `roi_supervisor.py:334`。

[逐行计时、源码哈希、输入规格与 A/B 分次结果](amp-function-timing.json)

### 运行代码与输入

按[首页](../README.md#安装与运行)安装环境，在[任务 YAML](../configs/) 中指定数据路径和 `experiment: efficiency`，运行 `python run.py configs/resnet50-fair-efficiency.yaml`。结果目录的 `gpu-timing/` 保存逐卡记录，`efficiency.json` 给出每轮卡秒和均值。

表 1 的历史测量使用当时的代码快照。作者源码分别使用 [FAIR Torch7](../verification/run_torch7_epochs.py)、[Megvii / Meta](../verification/stage_reference_epochs.py) 和 [Ultralytics](../verification/train_yolo_author.py) 的训练入口。
