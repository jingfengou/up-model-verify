# ResNet50（FAIR）训练效率

2026-11-25 在 NVIDIA A100-SXM4-40GB、NVIDIA A800-SXM4-80GB 和沐曦 C500 上测试 FAIR ResNet50。每个硬件上的对照使用同一张 GPU。三个平台使用同一份 batch 64、224×224 输入、标签和初始权重，使用 FP32 并关闭 TF32。改版 UP 对照基准的初始 logits 最大绝对差为 0.000168（NVIDIA）和 0.000160（C500）。

| GPU 计算耗时（ms/批） | FAIR Torch7 · A100 | 改版 UP · A100 | FAIR Torch7 · A800 | 改版 UP · A800 | FAIR Torch7 · C500 | 改版 UP · C500 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 单批训练 | 158.41 | **136.59** | 153.56 | **131.57** | Torch7 不可用 | 114.77 |
| 卷积反向 | 75.11 | **69.90** | 75.00 | **70.29** | Torch7 不可用 | 54.65 |
| BN 反向 | 18.08 | **13.73** | 17.11 | **12.50** | Torch7 不可用 | 12.37 |

改版 UP 单批耗时在 A100 上降低 **13.8%**，在 A800 上降低 **14.3%**。加粗表示同一硬件上的较低耗时。C500 的 MACA 容器未安装 Torch7，已用于 NVIDIA 测试的 `libcutorch.so` 依赖该容器缺少的 `libcudart.so.12`，表中列出改版 UP 的实测值。

每个可运行组合独立测两次，每次预热 25 批、记录 30 批，表内取 60 批的均值。单批包含前向、损失、反向和 SGD 更新。输入提前放入 GPU，按计算内核活跃区间的并集计时。卷积反向包含输入梯度和参数梯度。NVIDIA 使用 Nsight Systems 2025.3.1，C500 使用沐曦 PyTorch 2.10.0+metax3.8.1.0 的 GPU 跟踪，按内核与发起调用的关联 ID 归属到每批和各算子。

## 四卡实训日志

两组均使用 4 张 A800，每卡 batch 64，每轮 5,005 步。FAIR Torch7 于 11 月 24 日 20:02 开跑，改版 UP 于 11 月 25 日 00:03 开跑，均为北京时间。第 65–74 轮按 FAIR 连续 checkpoint 和 UP 轮次日志估算的完整轮次耗时中位数为 FAIR Torch7 18.72 分钟、改版 UP 12.33 分钟。该时间包含真实数据读取、评估、四卡通信和保存。FAIR 源码每批在 CPU 上计算 Top-1 和 Top-5 并输出日志，四卡训练中各环节的时间尚未分别测量。[FAIR 训练代码](https://github.com/facebook/fb.resnet.torch/blob/985e569d468d23baeef5b952954dcdf3c61c5e73/train.lua)

## 原始记录与复现

各 AFS 根目录下的 `runs/fair-resnet50-20261124-01/` 保存原始 GPU 跟踪、逐批时间、配对输入和初始权重、配置及 `SHA256SUMS`。C500 目录中的 `environment.txt` 记录 Torch7 的依赖检查。[存储根目录](artifacts.md)

| 根目录 | 归档子目录 | `summary.json` SHA-256 |
| --- | --- | --- |
| `a100-afs` | `efficiency-a100-20261125-01` | `42f1e13f13829215e0341f02ef4ed9ac7c099023dc3e46c885687a985d73b39a` |
| `a800-afs` | `efficiency-a800-20261125-01` | `34737127879ae4656be9ddcfd653c8dd4cb027dcac6aa036a7e1f8075249aea8` |
| `c500-afs` | `efficiency-c500-20261125-01` | `1044d12bdeed247b75c2c4ddd7be2e34ab6e52b0c3f7f4973aed5af956dde1cb` |

1. 从 `fb.resnet.torch` 源码目录用 `th` 运行 `bench_fair_torch7.lua <fixture目录> 25 30`。使用归档的 Torch7 CUDA 12 运行包并将 `CUDNN_PATH` 指向 `libcudnn.so.9`，将 `BENCH_NVTX_LIBRARY` 指向 NVTX 动态库。设 `BENCH_WRITE_FIXTURE=1` 可生成并校验配对文件。[Torch7 脚本](../verification/bench_fair_torch7.lua)
2. 在归档对应的 UP 环境中运行 `python bench_fair_up.py <up-running-config.json> <fixture目录> 25 30`。UP 使用已归档的 `source-v2.tar.gz` 和运行配置。[UP 脚本](../verification/bench_fair_up.py) · [源代码索引](artifacts.md#fair-与-megvii-复跑)
3. 用 `CUDA_VISIBLE_DEVICES` 选择一张空闲 GPU，设置 `NVIDIA_TF32_OVERRIDE=0`。NVIDIA 用 `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop` 采集两次，再用 `nsys export --type=sqlite` 导出。C500 启动 UP 脚本时加 `--kineto-trace <输出.json>`，对同一配置独立运行两次。[统计脚本](../verification/summarize_fair_bench.py)

```sh
# A100, using the archive's trace filenames (A800 uses fair-bn-*.sqlite for Torch7).
python summarize_fair_bench.py fair-1.sqlite fair-2.sqlite up-1.sqlite up-2.sqlite

# C500
python summarize_fair_bench.py --up-only up-1.json up-2.json
```
