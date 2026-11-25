# ResNet50（FAIR）训练效率

2026-11-25 在同一张 NVIDIA A800-SXM4-80GB 上测试 FAIR Torch7 和原生改版 UP。两边使用相同的 Batch 64、224×224 输入、标签和初始权重，使用 FP32 并关闭 TF32。初始验证 logits 的最大绝对差为 0.00016785。

| GPU 计算耗时（ms/批） | FAIR Torch7 · A800 | 改版 UP · A800 | 改版 UP 耗时降幅 |
| --- | ---: | ---: | ---: |
| 单批训练 | 153.56 | **131.57** | 14.3% |
| 卷积反向 | 75.00 | **70.29** | 6.3% |
| BN 反向 | 17.11 | **12.50** | 27.0% |

每种实现独立测两次，每次预热 25 批、记录 30 批，表内取 60 批的均值。单批包含前向、损失、反向和 SGD 更新。输入提前放入 GPU，按 CUDA 内核活跃区间的并集计时。卷积反向包含输入梯度和参数梯度。FAIR 的 A100 和 C500 对照待测。

## 四卡实训日志

两组均使用 4 张 A800，每卡 batch 64，每轮 5,005 步。FAIR Torch7 于 11 月 24 日 20:02 开跑，改版 UP 于 11 月 25 日 00:03 开跑，均为北京时间。第 65–74 轮按 FAIR 连续 checkpoint 和 UP 轮次日志估算的完整轮次耗时中位数为 FAIR Torch7 18.72 分钟、改版 UP 12.33 分钟。该时间包含真实数据读取、评估、四卡通信和保存。FAIR 源码每批在 CPU 上计算 Top-1 和 Top-5 并输出日志，四卡训练中各环节的时间尚未分别测量。[FAIR 训练代码](https://github.com/facebook/fb.resnet.torch/blob/985e569d468d23baeef5b952954dcdf3c61c5e73/train.lua)

## 原始记录与复现

归档位于 `a800-afs` 的 `runs/fair-resnet50-20261124-01/efficiency-a800-20261125-01/`。`summary.json` 包含逐批 GPU 时间，SHA-256 为 `34737127879ae4656be9ddcfd653c8dd4cb027dcac6aa036a7e1f8075249aea8`。同目录有四组 Nsight Systems 报告与 SQLite 导出、配对输入和初始权重、两种实现的配置及 `SHA256SUMS`。[存储根目录](artifacts.md)

1. 在归档对应的 FAIR Torch7 环境中，从 `fb.resnet.torch` 源码目录用 `th` 运行 `bench_fair_torch7.lua <fixture目录> 25 30`。设置 `BENCH_NVTX_LIBRARY` 为 NVTX 动态库路径，首次可设 `BENCH_WRITE_FIXTURE=1` 生成配对文件。[Torch7 脚本](../verification/bench_fair_torch7.lua)
2. 在归档对应的 UP 环境中运行 `python bench_fair_up.py <up-running-config.json> <fixture目录> 25 30`。UP 使用已归档的 `source-v2.tar.gz` 和运行配置。[UP 脚本](../verification/bench_fair_up.py) · [源代码索引](artifacts.md#fair-与-megvii-复跑)
3. 两边均通过 `CUDA_VISIBLE_DEVICES` 选择同一张空闲 A800，设置 `NVIDIA_TF32_OVERRIDE=0`。用 Nsight Systems 2025.3.1 的 `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop` 采集两次，并用 `nsys export --type=sqlite` 导出。对归档的导出文件执行以下命令可重算表格。[统计脚本](../verification/summarize_fair_bench.py)

```sh
python summarize_fair_bench.py fair-bn-1.sqlite fair-bn-2.sqlite up-1.sqlite up-2.sqlite
```
