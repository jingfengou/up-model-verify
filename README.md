# UP 模型精度与训练效率

在同一套 UP 训练代码上复现四个模型、五项任务。`run.py` 读取实验 YAML，模型、数据处理和评估指标由其中的 UP 配方指定。

## 安装与运行

在 Linux 的 CUDA 开发环境（A100/A800）或 MACA 3.8.1.3 开发环境（C500，自带厂商 PyTorch）执行。先在所选 [YAML](configs/) 中填写本机数据、权重路径和 `platform`。[数据目录与权重](configs/README.md)

```bash
git clone --recurse-submodules https://github.com/jingfengou/up-model-verify.git
cd up-model-verify
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
bash install.sh nvidia                            # C500 改用 metax_cuda
python run.py configs/resnet50-fair.yaml           # 精度
python run.py configs/resnet50-fair-efficiency.yaml # 效率
```

五项任务都用 `python run.py <配置文件>`。`experiment: accuracy` 跑完整训练，填 `checkpoint` 可单独评测。改为 `experiment: efficiency` 即测训练 GPU 时间，默认前 10 轮。结果写入 YAML 的 `output` 目录。

## 精度结果

<!-- accuracy:start -->

| 模型 | 数据集与指标 | 官方配置 | 官方精度 | 改版 UP · NVIDIA A100/A800 | 改版 UP · 沐曦 C500 | 作者源码复跑 |
| --- | --- | --- | --- | --- | --- | --- |
| **ResNet50（FAIR）** | ImageNet-1K · 单中心裁剪 Top-1 | BS 256，Nesterov SGD / 0.1（第 30、60 轮后 ×0.1），90 轮，FP32，seed 0，224 单中心裁剪 | **75.5%** | 75.448%（-0.052 个百分点 / -0.07%，通过） | 75.432%（-0.068 个百分点 / -0.09%，通过） | 75.746%（+0.246 个百分点 / +0.33%，通过） |
| **YOLOX-S** | COCO · AP50:95 | BS 64，Nesterov SGD / 0.01，300 轮，AMP | **40.5 AP** | 39.345 AP（-1.155 AP / -2.85%，通过） | 39.406 AP（-1.094 AP / -2.70%，通过） | 40.630 AP（+0.130 AP / +0.32%，通过） |
| **YOLO26s 检测** | COCO · 端到端 AP50:95 | BS 128，MuSGD / 0.00038，Objects365v1 权重经 COCO 微调 70 轮，AMP | **47.8 AP** | 47.310 AP（-0.490 AP / -1.03%，通过） | 47.037 AP（-0.763 AP / -1.60%，通过） | 47.308 AP（-0.492 AP / -1.03%，通过） |
| **YOLO26s 分类** | ImageNet-1K · Top-1 | BS 256，MuSGD / 0.1，200 轮，AMP | **76.0%** | 75.232%（-0.768 个百分点 / -1.01%，通过） | 75.172%（-0.828 个百分点 / -1.09%，通过） | 75.222%（-0.778 个百分点 / -1.02%，通过） |
| **DETR R50** | COCO · AP50:95 | BS 32，AdamW / 1e-4（骨干 1e-5），150 轮，FP32 | **39.5 AP** | 39.514 AP（+0.014 AP / +0.04%，通过） | 39.628 AP（+0.128 AP / +0.32%，通过） | 39.819 AP（+0.319 AP / +0.81%，通过） |

<!-- accuracy:end -->

分类报告 ImageNet-1K Top-1，检测报告 COCO AP50:95。相对误差以官方精度为分母，验收阈值为 ±5%。[配方与结果出处](results/recipes.md) · [权重索引](results/artifacts.md)

## 训练效率

<!-- efficiency:start -->

| 模型 | 全局 BS / 训练精度 | 改版 UP · NVIDIA | 改版 UP · 沐曦 C500 | 作者源码复跑 · NVIDIA |
| --- | --- | --- | --- | --- |
| ResNet50（FAIR） | 256 / FP32 | A800 [2,655.6](results/epoch-efficiency-fair-a800.json)（1.000×） | C500 [2,360.3](results/epoch-efficiency-fair-c500.json)（1.125×） | A800 [3,063.9](results/epoch-efficiency-fair-author.json)（0.867×） |
| YOLOX-S | 64 / AMP | A800 [584.3](results/epoch-efficiency-yolox-a800.json)（1.000×） | C500 [903.0](results/epoch-efficiency-yolox-c500.json)（0.647×） | A800 [571.7](results/epoch-efficiency-yolox-author.json)（1.022×） |
| YOLO26s 检测 | 128 / AMP | A800 [627.9](results/epoch-efficiency-detect-a800.json)（1.000×） | C500 [790.1](results/epoch-efficiency-detect-c500.json)（0.795×） | A100 [657.8](results/epoch-efficiency-detect-author.json)（0.955×） |
| YOLO26s 分类 | 256 / AMP | A800 [547.9](results/epoch-efficiency-classify-a800.json)（1.000×） | C500 [646.9](results/epoch-efficiency-classify-c500.json)（0.847×） | A100 [564.6](results/epoch-efficiency-classify-author.json)（0.970×） |
| DETR R50 | 32 / FP32 | A800 [5,602.3](results/epoch-efficiency-detr-a800.json)（1.000×） | C500 [4,768.1](results/epoch-efficiency-detr-c500.json)（1.175×） | A800 [3,307.2](results/epoch-efficiency-detr-author.json)（1.694×） |

<!-- efficiency:end -->

数值为四卡每轮 GPU 计算卡秒，取前十轮平均，排除 CPU 读数、多卡通信和验证。括号内为同任务 UP A800 卡秒除以本组卡秒，A800 自比为 1。按算力折算时，再除以两卡的同口径算力比。[原始实验、FP32 / FP16 算力及折算结果](results/epoch-efficiency.md)
