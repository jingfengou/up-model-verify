# 官方配置与实跑对齐

| 模型 | 数据集与任务 | 全局 BS | 优化器及学习率 | 步数或轮数 | 其他设置与出处 |
| --- | --- | --- | --- | --- | --- |
| ResNet50（FAIR） | ImageNet-1K 分类 | 256（4×64） | Nesterov SGD，初始 0.1，第 30、60 轮结束后 ×0.1，动量 0.9，权重衰减 1e-4 | 90 轮 | FP32，seed 0，逐卡 BN，PCA 颜色增强，224 单中心裁剪。75.5% 对应残差相加前 BN、3×3 卷积下采样。[FAIR 配方](https://github.com/facebookarchive/fb.resnet.torch/blob/985e569d468d23baeef5b952954dcdf3c61c5e73/TRAINING.md) · [发布精度](https://torch.ch/blog/2016/02/04/resnets#model-changes) |
| YOLOX-S | COCO 2017 检测 | 64 | Nesterov SGD，目标 0.01，5 轮 warmup，余弦调度 | 300 轮 | AMP FP16；按 Megvii 配方设置多尺度、Mosaic、MixUp、加法 HSV、EMA 和 640 验证。改版 UP 的增强与 PAFPN 残差设置见下文。[Megvii 基准](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) · [固定版本 Exp](https://github.com/Megvii-BaseDetection/YOLOX/blob/419778480ab6ec0590e5d3831b3afb3b46ab2aa3/yolox/exp/yolox_base.py) |
| YOLO26s 检测 | Objects365v1 → COCO 2017 检测 | 128 | MuSGD，预训练 0.01，微调 0.00038 | 150 轮预训练 + 70 轮微调 | 640，COCO 微调 AMP，seed 0，端到端评估。[官方训练配方](https://docs.ultralytics.com/guides/yolo26-training-recipe/) · [v8.4.0 发布指标](https://github.com/ultralytics/ultralytics/blob/v8.4.0/docs/en/models/yolo26.md#performance-metrics) |
| YOLO26s 分类 | ImageNet-1K 分类 | 256 | MuSGD，初始 0.1，余弦调度 | 200 轮 | 224，AMP，seed 0，确定性模式。[论文表 S1](https://arxiv.org/html/2606.03748v1#S1.T1) · [发布权重和参数](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-cls.pt) |
| DETR R50 | COCO 2017 检测 | 32（8×4） | AdamW，主网络 1e-4，骨干 1e-5，第 100 轮后 ×0.1 | 150 轮 | FP32，ImageNet 预训练骨干，FrozenBN，梯度裁剪 0.1，seed 42 + rank。[Meta 训练说明](https://github.com/facebookresearch/detr#training) · [作者训练记录](https://gist.github.com/szagoruyko/b4c3b2c3627294fc369b899987385a3f) · [全局 BS](https://github.com/facebookresearch/detr/issues/61#issuecomment-640496198) |

**实际配方。** 所有组按官方全局 batch 对齐。每卡 batch、卡数以及各自的恢复位置记录在 AFS/AOSS 的运行配置中。

- **ResNet50（FAIR）** 的 A800 和 C500 均以 4×64、FP32、seed 0 从头训练。两组复用 UP 原生 ResNet50 和默认 BaseRunner，通过注册的 PCA 颜色增强补齐配方，沿用 UP 的分类头初始化和 torchvision 图像处理。用相同的 50,000 张验证图做 224 单中心裁剪，以训练内最佳 Top-1 选取权重。
- **YOLOX-S** 的 NVIDIA 主结果采用修复后的 UP BaseRunner 配方，A800 8×8 从头训练 300 轮，AMP，逐卡 BN，`random_seed: null`，按训练内 COCO AP 选最佳 EMA 权重。C500 使用相同配方以 4×16 从头训练 300 轮，全局 batch 64，最佳 AP 39.406（第 292 轮）。A800 四卡复跑也使用 4×16，全局 batch 同为 64。上一版 NVIDIA 和 C500 均从第 110 轮以 4×16 续训，随机种子为 0。作者源码复跑基于 `419778480`。更早的 Megvii Exp 成绩保留在平台结果 JSON 的 `previous_megvii_exp` 字段。
- **YOLO26s 检测** 三组均为 4×32，从同一份发布的 `yolo26s-objv1-150.pt` 开始执行 COCO 微调。Ultralytics 基准源码为 `557e95b99c24c5b0d4eb5973d5d54a20a799566a`。NVIDIA 改版 UP 从第 7 轮检查点接力，数据 worker 随机状态重新建立。
- **YOLO26s 分类** 三组均为 4×64。复跑和改版组件使用 Ultralytics `v8.4.0` 的 MuSGD，Muon/SGD 混合系数为 0.5/0.5。发布权重记录的版本是 `8.3.100`，发布训练的实际优化器分组和混合系数未提供。作者源码复跑从第 191 轮接力到第 200 轮。
- **DETR R50** 三组实跑均为 4×8。改版 UP 的验证为每卡 2 张，Meta 源码为每卡 8 张。统一验证 batch 的配对测试仍待补。

主表使用模型作者的发布基准。此前原版 UP 的 ResNet50 76.76% 和 YOLOX-S 40.4 AP 属于不同训练配方，相关实验保存在历史归档。[归档索引](artifacts.md)

## ResNet50 MSRA 历史复验

历史参考是 MSRA 的 75.3% 单中心裁剪 Top-1。MSRA 公开配方为全局 BS 256（8×32），SGD 0.1 起步，最多 600,000 步。改版 UP 的 NVIDIA 组用 2×128，C500 从 1×256 扩至 2×128，均用 FP32 并按每 32 张图计算 BN。[MSRA 论文 §3.4](https://arxiv.org/html/1512.03385#S3.SS4) · [MSRA 发布成绩](https://github.com/KaimingHe/deep-residual-networks#results) · [历史主表](https://github.com/jingfengou/up-model-verify/blob/0d0968750a107f5c2ff12f18b6941f501d7abce5/README.md#精度对比)

| 设置 | MSRA 公开配置 | 改版 UP 实际配置 |
| --- | --- | --- |
| 学习率和训练步数 | SGD，0.1 起步，误差趋平时 ×0.1，最多 600,000 步。发布曲线在约第 30、60 轮有拐点，延伸到约第 92 轮 | 按曲线在第 30、60 轮结束后固定 ×0.1，第 92 轮结束，共 460,368 次优化器更新。降 LR 时按 Caffe 动量公式换算缓冲区 |
| 权重衰减与初始化 | 权重衰减 1e-4，He 初始化。未公开各参数组及初始化实现细节 | 仅卷积核应用 1e-4，全连接层与 BN 参数组衰减为 0。卷积采用 torchvision 的 He 初始化，分类头采用 PyTorch 默认初始化 |
| 输入和增强 | 短边随机缩放至 256–480，224 随机裁剪，水平翻转，逐像素减均值，颜色增强 | 同尺度和裁剪。使用 PIL 缩放、固定 RGB 通道均值、PCA 颜色增强及基础 seed 131。官方均值与增强的具体实现未公开 |
| BN 和测评 | 在训练图上重估 BN，短边 256、224 单中心裁剪 | 对两组各 92 份保留权重以相同的 32,768 张图重估 BN，在同一 C500 环境验证完整 ImageNet-1K val，并取 Top-1 最高值 |

MSRA 发布权重的精确降学习率步点、停止步数和 checkpoint 选取规则未公布。逐轮复验量化了 BN 重估和权重选择对结果的影响。学习率、初始化、正则化及数据处理对精度差距的各自贡献尚未单独测量。

| 统一复验 Top-1 | 第 30 轮 | 第 31 轮 | 第 60 轮 | 第 61 轮 | 末轮 | 最高 |
| --- | --- | --- | --- | --- | --- | --- |
| NVIDIA A100 训练 | 60.000% | 67.342% | 69.438% | 71.578% | 72.542% | 72.720% |
| 沐曦 C500 训练 | 60.472% | 67.506% | 69.254% | 71.384% | 72.318% | 72.512% |

两组在降学习率后的走势接近。相同评估器复现了原末轮 BN 权重的 72.518% 和 72.336%。换用统一重估和选权重后，较原记录分别提高 0.202 和 0.176 个百分点。[完整逐轮结果](resnet50-checkpoint-sweep.json)

## FAIR 与 Megvii 复跑配方

| 模型 | 数据集与指标 | 全局 BS | 优化器和学习率 | 训练和评估 | 官方精度 |
| --- | --- | --- | --- | --- | --- |
| ResNet50 · FAIR | ImageNet-1K · Top-1 | 256 | Nesterov SGD，0.1，动量 0.9，权重衰减 1e-4，第 30、60 轮结束后 ×0.1 | 90 轮，FP32，seed 0，逐卡 BN，PCA 颜色增强，224 单中心裁剪 | **75.5%**，残差相加前 BN、3×3 卷积下采样。[FAIR 配方](https://github.com/facebookarchive/fb.resnet.torch/blob/985e569d468d23baeef5b952954dcdf3c61c5e73/TRAINING.md) · [对应模型精度](https://torch.ch/blog/2016/02/04/resnets#model-changes) |
| YOLOX-S · Megvii | COCO val2017 · AP50:95 | 64 | Nesterov SGD，目标 0.01，5 轮 warm-up，余弦衰减 | 300 轮，FP16 AMP，Mosaic/MixUp、EMA，640 验证 | **40.5 AP**。[Megvii 基准及训练命令](https://github.com/Megvii-BaseDetection/YOLOX/blob/419778480ab6ec0590e5d3831b3afb3b46ab2aa3/README.md#benchmark) |

- 原生 UP 的 ResNet50 和 FAIR Torch7 复跑均使用 4×64。原生 UP 保留其分类头初始化及 torchvision 图像处理，新增注册的 PCA 颜色增强。
- 上一轮原生 UP YOLOX-S 在两端都以 2×32 起跑，第 110 轮后以 4×16 续训。全局 BS 64，seed 0，每 10 批调整整批尺寸至 448–832，实测 warm-up 峰值为 0.00999784。Megvii 源码复跑用 4×16、默认 `seed=None` 和 480–800。[早期 Exp](https://github.com/Megvii-BaseDetection/YOLOX/blob/98e6a207c7b3788128e0deb9a5033a338314daf5/yolox/exp/yolox_base.py) · [源码复跑 Exp](https://github.com/Megvii-BaseDetection/YOLOX/blob/419778480ab6ec0590e5d3831b3afb3b46ab2aa3/yolox/exp/yolox_base.py)

## YOLOX-S 统一评测与修复

2026-11-27 将三份归档最佳权重放在同一口径下复测。每份 UP 权重按训练时的 `running_config.json` 和源码重建原网络，严格加载 EMA。三组均用 Megvii `419778480` 的预处理、解码、NMS 和 COCO 评估器，在单张 A800 上跑完整 val2017 的 5,000 张图。验证用 FP32、640×640、batch 16、置信度阈值 0.001、NMS IoU 阈值 0.65。[复现命令](../verification/README.md#yolox-s) · [日志和权重](artifacts.md#yolox-s-统一评测与修复)

| 训练实现和最佳权重 | 原记录 AP | 统一评测 AP | 统一评测 AP50 | 与统一评测的源码差值 |
| --- | ---: | ---: | ---: | ---: |
| 原生 UP · A100，第 299 轮 | 37.615 | 37.793 | 57.093 | −2.843 AP |
| 原生 UP · C500，第 300 轮 | 37.717 | 37.908 | 57.369 | −2.727 AP |
| Megvii 源码 · A800，第 293 轮 | 40.630 | 40.636 | 59.981 | 基准 |

串起源码迁移前后的日志，第一次全量验证（第 10 轮）UP 已低约 3.48 AP。差距并非逐轮扩大：第 280 轮仅差约 0.76 AP，第 280 到 285 轮 UP 提高 2.020 AP，源码提高约 4.5 AP。下表的源码分数来自当时按三位小数输出的 COCO 指标，换算为 AP 点后保留一位。

| COCO AP | 第 10 轮 | 第 20 轮 | 第 30 轮 | 第 40 轮 | 第 50 轮 | 第 100 轮 | 第 200 轮 | 第 280 轮 | 第 285 轮 | 第 290 轮 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 UP · A100 | 11.023 | 17.685 | 21.183 | 23.237 | 24.746 | 28.406 | 30.285 | 32.836 | 34.856 | 36.999 |
| Megvii 源码 · A800 | 14.5 | 20.5 | 23.7 | 25.5 | 26.7 | 30.3 | 32.9 | 33.6 | 38.1 | 40.4 |

**第 285 轮切换。** 将两套训练第 280、285 轮的四份 EMA 权重放到同一台 A100，以同一 Megvii 评估器各跑完整的 5,000 张图，差距从 **0.727 AP** 扩大到 **3.334 AP**。源码在这段时间多提高了 **2.608 AP**。[六份复验的精确 AP、AP50 和权重哈希](yolox-s-noaug-ema.json)

| 统一评测 AP | 第 280 轮 | 第 285 轮 | 提升 |
| --- | ---: | ---: | ---: |
| 原生 UP · A100 训练 | 32.968 | 34.977 | +2.009 |
| Megvii 源码 · A800 训练 | 33.695 | 38.312 | +4.617 |

**单独测试 EMA 的 BN 同步。** 从原生 UP 第 285 轮完整 checkpoint 用原配置重放一轮（1,849 步、4 张 A100、L1 开启）。在同一训练步截取 rank 0 的 EMA 同步前后快照，462 个状态张量中只有 74 层 BN 的运行均值和方差发生变化，模型参数均相同。固定同一张卡及同一评估器，同步前 **35.9227 AP**，同步后 **35.9277 AP**（+0.0050 AP）。这次验证前的同步不能解释上述数 AP 的差距。本测试没有测量从训练开始反复同步的累计影响。[复现命令](../verification/README.md#yolox-s)

以下为归档的四卡配方与对照实验。首页 YOLOX-S 主结果的实际日志另行核对：A800 8×8、C500 4×16，以及两端四卡十轮计时，均加载 `[14, 26]`，按含端点整数乘 32 得到 448–832；下表的 480–800 属于历史配方。[十轮运行配置与回执](epoch-efficiency.md)

该历史四卡配方从头运行，A800 与 C500 均为 4×16、全局 batch 64、FP16 AMP、300 轮。有效初始学习率为 `0.01 / 64 = 0.00015625`，Nesterov SGD 动量 0.9、权重衰减 0.0005，5 轮 warm-up、余弦衰减、EMA decay 0.9998。两端加载同一份 UP 配方，`runtime.platform` 分别设为 `nvidia` 和 `metax_cuda`。配置快照 SHA-256：`5cbc82abfb5544be518ba3a9773e89c2a28c59a696b22eae94c6fc1e64a63daa`。该配方及代码已合并到 [UP-MultiVendor main（e90ccc）](https://github.com/jingfengou/UP-MultiVendor/tree/e90cccdd45e62493b8584665f5b0e0245ee2dd6c)。

| 项目 | 上一轮原生 UP 的实际行为 | 修复配方与 Megvii 对齐点 |
| --- | --- | --- |
| 逐卡 batch | 前 110 轮为 2×32，续训为 4×16。全局 batch 与源码相同，但前段每卡 BN 用 32 张图，源码用 16 张 | A800、C500 均从头使用 4×16；与源码复跑逐卡 batch 和 BN 样本数一致 |
| 网络与残差 | Focus 的第二、三组像素顺序与 Megvii 对调；PAFPN 的四个 CSP 块开启残差捷径 | 配置显式选择 Megvii 的 Focus 像素拼接顺序，并将 PAFPN 四个 CSP 块的 residual shortcut 设为 `false`；骨干其余残差不关闭。同一权重和输入下，骨干、颈部及原始检测头输出与 Megvii 逐元素一致。[Focus/骨干](https://github.com/jingfengou/UP-MultiVendor/blob/e90cccdd45e62493b8584665f5b0e0245ee2dd6c/up/tasks/det/plugins/yolox/models/backbone/cspdarknet.py) · [PAFPN](https://github.com/jingfengou/UP-MultiVendor/blob/e90cccdd45e62493b8584665f5b0e0245ee2dd6c/up/tasks/det/plugins/yolox/models/neck/pafpn.py) |
| 数据增强与多尺度 | 旧配置为 448–832、乘法 HSV；仿射坐标原点、MixUp 取图和保框规则与 Megvii 不同 | 按固定版本 Megvii：640 基准、每 10 批在 480–800（32 像素步长）间缩放；Mosaic 填充值 114；原点坐标仿射（旋转 ±10°、平移 ±0.1、缩放 0.1–2.0、剪切 ±2°）；MixUp scale 0.5–1.5，按 Megvii 规则选取有正样本的来源图并保留其正样本框；独立随机门控的加法 HSV（±[5, 30, 30]）和 0.5 水平翻转。三组固定随机输入的仿射、HSV 已与源码逐项核验。[UP 注册增强实现](https://github.com/jingfengou/UP-MultiVendor/blob/e90cccdd45e62493b8584665f5b0e0245ee2dd6c/up/tasks/det/plugins/yolox/data/transforms.py) · [Megvii 固定版本增强](https://github.com/Megvii-BaseDetection/YOLOX/blob/419778480ab6ec0590e5d3831b3afb3b46ab2aa3/yolox/data/data_augment.py) |
| 关闭增强与 L1 | 旧配置也在第 285 轮关闭 Mosaic/MixUp 并开启 L1 | 保持官方最后 15 轮 no-aug 策略；UP hook 按自身从零计数的切换条件设置 `no_aug_epoch: 16`，使增强切换落在第 285 轮开始 |
| 验证前的 BN 同步 | 跨卡同步训练模型和 EMA 的 BN | 仅同步训练模型的 BN，评估 EMA 权重 |
| 随机种子 | 固定为 0 | 不传固定全局 seed，`runtime.random_seed: null` 对应 Megvii `BaseExp.seed=None`；但 Megvii `InfiniteSampler` 在 seed 为空时会用 0，因此不能据此声称 Python/NumPy/worker 的随机序列完全一致。[Exp 默认](https://github.com/Megvii-BaseDetection/YOLOX/blob/419778480ab6ec0590e5d3831b3afb3b46ab2aa3/yolox/exp/base_exp.py) · [采样器调用](https://github.com/Megvii-BaseDetection/YOLOX/blob/419778480ab6ec0590e5d3831b3afb3b46ab2aa3/yolox/exp/yolox_base.py) |

另用相同的三层原始预测和同一批标注，直接比较 UP 和 Megvii 从分配正样本到反向传播的结果。CPU FP32 下测了 3 个随机种子，每个分别关闭和开启 L1，包含一张无标注图。6 组框损失、目标性损失、分类损失和 L1 数值均一致，对预测张量的梯度最大绝对差为 `5.96e-8`。[固定输入测试](../verification/compare_yolox_losses.py)

两边原本都在第 285 轮关闭 Mosaic/MixUp 并开启 L1，旧 UP 当轮日志也记录了正的 L1 损失。旧 UP 已使用 BN `eps=0.001`、`momentum=0.03` 和逐卡正样本数归一化。修复仍由 UP `BaseRunner` 和注册组件执行。A800、C500 分别用 4×16、AMP、300 轮从头重训。组合修复的最终精度待完训验证，各项对 AP 的独立贡献尚待单因素实验。[已合并实现](https://github.com/jingfengou/UP-MultiVendor/commit/e90cccdd45e62493b8584665f5b0e0245ee2dd6c) · [训练配置](https://github.com/jingfengou/UP-MultiVendor/blob/e90cccdd45e62493b8584665f5b0e0245ee2dd6c/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml)

该配方仍使用 UP 的分布式采样器和变长标注。Megvii 的最终 `TrainTransform` 对传入的标注设置数量上限，若过滤后所有框都消失则回退到增强前的输入；UP 的 `keep_ar_resize_max` 保留缩放后宽高均大于 1 的框，没有这两条规则。两种实现逐样本、逐步完全一致尚未验证。

### YOLOX-S 第 10 轮单因素验证

要区分 PAFPN 的四处残差和数据增强对早期精度的作用，用两组空闲 NVIDIA 卡分别跑同机型对照。每列按从上到下的顺序独立执行，开始时加载相同的随机初始化，不从上一组续训。

| 顺序 | A100 · 4×16 | A800 · 4×16 |
| --- | --- | --- |
| 1 | `r0a0` 旧残差、旧增强 | `r0a0` 旧残差、旧增强 |
| 2 | `r1a0` 只关四处残差 | `r0a1` 只换增强与多尺度 |
| 3 | `r1a1` 关残差、换增强 | `r1a1` 关残差、换增强 |

`r0a0` 不是历史结果重跑：四组固定相同的 Focus、种子 0、主样本顺序、逐卡 BN、EMA 同步和验证器。增强开关包含仿射、MixUp、HSV 及批尺寸范围（448–832 对 480–800），不单独归因给某一种增强。所有组保留 300 轮的学习率与增强切换计划，跑满 18,490 个更新（10 轮）后在 COCO val2017 全部 5,000 张图上验证。第 10 轮 AP 只解释早期差异，不用作最终 AP。

两因素各自的早期贡献优先看**同机型**差值：A100 的 `r1a0 − r0a0` 测旧增强下关残差的作用；A800 的 `r0a1 − r0a0` 测旧结构下换增强的作用。末组再给出 A100 的 `r1a1 − r1a0` 与 A800 的 `r1a1 − r0a1`。单种子结果不能估计跨种子方差。

[生成四份配置与验证完训回执](../verification/yolox_short_factorial.py) · [初始权重及前四批主图核对](../verification/yolox_factorial_hook.py) · [逐卡检查与串行启动](../verification/run_yolox_short_lane.sh)。两端个人 AFS 的相对路径均为 `benchmarks/yolox-s-short-factorial-20261127-01/`，分属 `a100-afs` 和 `a800-afs`。每组目录保留 `train.log`、完整验证指标、checkpoint 和校验结果。
