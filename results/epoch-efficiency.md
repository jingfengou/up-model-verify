# 跨平台训练效率

## 当前结果

截至 **2026-12-02 18:32（北京时间）**，计划的 15 个测量单元均已通过四卡十轮回执核验。DETR R50 作者源码 A800 单元于 **18:32:48** 写入远端汇总回执，并通过本地独立重算。

下表每格为四卡每轮原始 GPU 计算卡秒，链接指向对应的 JSON 汇总回执。括号内为相对同任务改版 UP NVIDIA 基准的速度比。

| 模型 | 全局 batch / 精度 | 改版 UP · NVIDIA | 改版 UP · 沐曦 C500 | 作者源码复跑 · NVIDIA |
| --- | --- | --- | --- | --- |
| ResNet50（FAIR） | 256 / FP32 | A800 [2,655.6 卡秒/轮](epoch-efficiency-fair-a800.json)（1.000×） | C500 [2,360.3 卡秒/轮](epoch-efficiency-fair-c500.json)（1.125×） | A800 [3,063.9 卡秒/轮](epoch-efficiency-fair-author.json)（0.867×） |
| YOLOX-S | 64 / AMP | A800 [584.3 卡秒/轮](epoch-efficiency-yolox-a800.json)（1.000×） | C500 [903.0 卡秒/轮](epoch-efficiency-yolox-c500.json)（0.647×） | A800 [571.7 卡秒/轮](epoch-efficiency-yolox-author.json)（1.022×） |
| YOLO26s 检测 | 128 / AMP | A800 [627.9 卡秒/轮](epoch-efficiency-detect-a800.json)（1.000×） | C500 [790.1 卡秒/轮](epoch-efficiency-detect-c500.json)（0.795×） | A100 [657.8 卡秒/轮](epoch-efficiency-detect-author.json)（0.955×） |
| YOLO26s 分类 | 256 / AMP | A800 [547.9 卡秒/轮](epoch-efficiency-classify-a800.json)（1.000×） | C500 [646.9 卡秒/轮](epoch-efficiency-classify-c500.json)（0.847×） | A100 [564.6 卡秒/轮](epoch-efficiency-classify-author.json)（0.970×） |
| DETR R50 | 32 / FP32 | A800 [5,602.3 卡秒/轮](epoch-efficiency-detr-a800.json)（1.000×） | C500 [4,768.1 卡秒/轮](epoch-efficiency-detr-c500.json)（1.175×） | A800 [3,307.2 卡秒/轮](epoch-efficiency-detr-author.json)（1.694×） |

### 按 FP32 矩阵乘吞吐折算

表中的速度比直接使用每轮实测 GPU 计算卡秒。FAIR ResNet50 的 C500 速度比为 `2,655.6 ÷ 2,360.3 ≈ 1.125×`，A800 与自己的实测时间相除得 `1.000×`。读文件、CPU 解码和预处理、等数据、多卡通信、单独的内存复制、验证和存盘均不计入。

若要比较同一份 FP32 训练对各卡自身算力的利用程度，先测矩阵乘，再用实测训练时间折算。三款卡都用 8192 × 8192 的稠密 FP32 矩阵，关闭 TF32，预热 10 次，取随后 21 次的中位用时。`折算系数 = 该卡实测矩阵乘吞吐 ÷ A100 实测矩阵乘吞吐`。[A100 校准](fp32-sgemm-a100.json) · [A800 校准](fp32-sgemm-a800.json) · [C500 校准](fp32-sgemm-c500.json)

| 设备 | FP32 矩阵乘吞吐（TFLOP/s） | 折算系数 | FAIR 改版 UP 实测卡秒/轮 | A100 等效卡秒/轮（实测卡秒 × 系数） |
| --- | ---: | ---: | ---: | ---: |
| A100 | 19.12 | 1.000000 | 本项只作校准 | — |
| A800 | 19.17 | 1.002495 | 2,655.6 | **2,662.2** |
| 沐曦 C500 | 29.66 | 1.551181 | 2,360.3 | **3,661.3** |

按原始精度计算后再舍入。C500 跑完这一轮用的计算时间更短，而每个 C500 计算秒对应约 1.551 个 A100 等效秒。若两端每轮完成相同的有效 FLOPs，这个运算量在利用率之比中相消，得到 `C500 相对自身矩阵乘基准的利用率 ÷ A800 相对自身矩阵乘基准的利用率 = 2,662.2 ÷ 3,661.3 ≈ 72.7%`。预测 A100 的实际训练用时仍需 A100 上的任务测量。[A800 训练回执](epoch-efficiency-fair-a800.json) · [C500 训练回执](epoch-efficiency-fair-c500.json)

## 计时定义

原始卡秒是四张 GPU 上非通信训练计算内核的设备时间区间并集之和。每卡先合并重叠区间，再跨卡求和。计时覆盖前向、损失、反向、优化器更新及其他设备侧训练计算内核。

计时排除 NCCL、MCCL、MSCCL、RCCL 等通信内核和集合通信，CPU 数据等待、评估、checkpoint 保存、跟踪导出，以及未计为计算内核的内存复制。它表示训练计算内核耗时，不等同于端到端训练时间、样本吞吐或 GPU 利用率。十轮数据只代表该十轮窗口，不外推为完整训练时长。

比较保持任务精度、全局 batch 和十轮窗口一致。单卡 batch、模型配置和数据集要求见仓库中的[官方配方与实跑配置](recipes.md)。

### 如何衡量每款卡自身的算力利用率

在单一算术精度下，四卡的算力利用率可按 `四卡在窗口内完成的有效 FLOPs ÷（每卡该精度峰值 FLOP/s × 四卡在同一窗口的总卡秒）` 计算。使用完整训练步的墙钟时间，可以看出通信和等待对整体利用率的影响。使用上表的计算内核时间，则只衡量 GPU 执行这些内核时的效率。

AMP 任务同时使用多种算术精度，需要记录各精度的运算量和对应峰值。若分母选用各卡实测的矩阵乘吞吐，结果应标作“相对实测矩阵乘性能”。现有十轮回执缺少按实际精度拆分的有效 FLOPs，因此每款卡自身的绝对利用率尚无实测百分比。

## 回执复核

每个已完成单元需包含四卡各十轮回执和连续计时分段。汇总器检查卡与 rank 对应关系、步数覆盖、每轮边界、计算与通信内核计数，以及原始卡秒合计。任一卡或轮次不完整时，不生成有效的十轮均值。

克隆仓库后可用标准库核对首页的两张汇总表与 JSON 回执：

```bash
git clone https://github.com/jingfengou/up-model-verify.git
cd up-model-verify
python generate_summary.py --check
```

新增或修正结果回执后，先预览生成结果，再更新并复核 README：

```bash
python generate_summary.py
python generate_summary.py --update
python generate_summary.py --check
```
