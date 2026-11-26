# 官方配置与实跑对齐

| 模型 | 数据集与任务 | 全局 BS | 优化器及学习率 | 步数或轮数 | 其他设置与出处 |
| --- | --- | --- | --- | --- | --- |
| ResNet50（FAIR） | ImageNet-1K 分类 | 256（4×64） | Nesterov SGD，初始 0.1，第 30、60 轮结束后 ×0.1，动量 0.9，权重衰减 1e-4 | 90 轮 | FP32，seed 0，逐卡 BN，PCA 颜色增强，224 单中心裁剪。75.5% 对应残差相加前 BN、3×3 卷积下采样。[FAIR 配方](https://github.com/facebookarchive/fb.resnet.torch/blob/985e569d468d23baeef5b952954dcdf3c61c5e73/TRAINING.md) · [发布精度](https://torch.ch/blog/2016/02/04/resnets#model-changes) |
| YOLOX-S | COCO 2017 检测 | 64 | Nesterov SGD，目标 0.01，5 轮 warmup，余弦调度 | 300 轮 | AMP FP16，多尺度、Mosaic/MixUp、EMA，验证 640。[Megvii 基准](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) · [实验配置](https://github.com/Megvii-BaseDetection/YOLOX/blob/98e6a207c7b3788128e0deb9a5033a338314daf5/yolox/exp/yolox_base.py) |
| YOLO26s 检测 | Objects365v1 → COCO 2017 检测 | 128 | MuSGD，预训练 0.01，微调 0.00038 | 150 轮预训练 + 70 轮微调 | 640，COCO 微调 AMP，seed 0，端到端评估。[官方训练配方](https://docs.ultralytics.com/guides/yolo26-training-recipe/) · [v8.4.0 发布指标](https://github.com/ultralytics/ultralytics/blob/v8.4.0/docs/en/models/yolo26.md#performance-metrics) |
| YOLO26s 分类 | ImageNet-1K 分类 | 256 | MuSGD，初始 0.1，余弦调度 | 200 轮 | 224，AMP，seed 0，确定性模式。[论文表 S1](https://arxiv.org/html/2606.03748v1#S1.T1) · [发布权重和参数](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-cls.pt) |
| DETR R50 | COCO 2017 检测 | 32（8×4） | AdamW，主网络 1e-4，骨干 1e-5，第 100 轮后 ×0.1 | 150 轮 | FP32，ImageNet 预训练骨干，FrozenBN，梯度裁剪 0.1，seed 42 + rank。[Meta 训练说明](https://github.com/facebookresearch/detr#training) · [作者训练记录](https://gist.github.com/szagoruyko/b4c3b2c3627294fc369b899987385a3f) · [全局 BS](https://github.com/facebookresearch/detr/issues/61#issuecomment-640496198) |

**实际配方。** 所有组按官方全局 batch 对齐。每卡 batch、卡数以及各自的恢复位置记录在 AFS/AOSS 的运行配置中。

- **ResNet50（FAIR）** 的 A800 和 C500 均以 4×64、FP32、seed 0 从头训练。两组复用 UP 原生 ResNet50 和默认 BaseRunner，通过注册的 PCA 颜色增强补齐配方，沿用 UP 的分类头初始化和 torchvision 图像处理。用相同的 50,000 张验证图做 224 单中心裁剪，以训练内最佳 Top-1 选取权重。
- **YOLOX-S** 原生 UP BaseRunner 基于 Megvii `98e6a207` 的配方，作者源码复跑基于 `419778480`。本轮 NVIDIA 和 C500 均为 4×16，从第 110 轮 checkpoint 续训到第 300 轮。普通 BN 在各卡独立计算，随机种子为 0。最佳 EMA 由训练内 AP 选出。此前使用 Megvii Exp 的 40.434 AP 和 40.188 AP 属于历史运行，保留在平台结果 JSON 的 `previous_megvii_exp` 字段。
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
- 原生 UP 的 YOLOX-S 在 NVIDIA 和 C500 均使用 2×32、seed 0，按 `98e6a207` 每 10 批调整整批尺寸至 448–832。当前 Megvii 源码复跑使用 4×16、默认 `seed=None`，版本 `419778480` 的多尺度范围为 480–800。实测 UP 的 warm-up 峰值为 0.00999784。[早期 Exp](https://github.com/Megvii-BaseDetection/YOLOX/blob/98e6a207c7b3788128e0deb9a5033a338314daf5/yolox/exp/yolox_base.py) · [续跑 Exp](https://github.com/Megvii-BaseDetection/YOLOX/blob/419778480ab6ec0590e5d3831b3afb3b46ab2aa3/yolox/exp/yolox_base.py)
