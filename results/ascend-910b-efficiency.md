# 昇腾 910B2C 四卡两轮训练效率记录

本页归档 `UP-MultiVendor@809af05` 在四张昇腾 910B2C（CANN 8.5.0、`torch==2.7.1+cpu`、`torch-npu==2.7.1.post2`）上完成的前两轮设备计算计时结果，统一与同窗口（前两轮）NVIDIA A800 作者源码基准（`/data/up/*/A800-epochs01-02/`）对照。

## 1. 硬件稠密算力峰值对照（单卡 TFLOP/s）

昇腾 910B2C 为 24 Cube + 48 Vector @ 1.8 GHz；NVIDIA A800 SXM4 80GB 取原厂白皮书稠密规格。

| 计算口径 | NVIDIA A800 | 昇腾 910B2C | 峰值比（910B2C / A800） |
| --- | ---: | ---: | ---: |
| 严格 FP32 矩阵 | 19.5 | 88.4736 | 4.5371× |
| FP32 矢量 | 19.5 | 11.0592 | 0.5671× |
| TF32 / HF32 矩阵 | 156.0 | 176.9472 | 1.1343× |
| FP16 / BF16 矩阵 | 312.0 | 353.8944 | 1.1343× |

## 2. 五项前两轮计算耗时与相对效率汇总

| 模型 | 训练精度与配置 | 910B2C 前两轮均值（卡秒/轮） | A800 前两轮均值（卡秒/轮） | 裸速度比（A800 ÷ 910B2C） | 折算口径 | 相对效率 | 回执 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| ResNet50（FAIR） | 严格 FP32 | 2,151.0 | 3,065.7 | 1.425× | 两项 Amdahl（A800 实测矩阵 66.24% / 矢量 33.76%，等效峰值比 1.349×） | **105.65%** | [fair](epoch-efficiency-fair-910b2c.json) |
| DETR R50 | FP32 + `conv_allow_tf32` | 3,432.0 | 3,301.9 | 0.962× | 三项 Amdahl（TF32 卷积 23.00% / FP32 矩阵 34.45% / FP32 矢量 42.55%，等效峰值比 0.972×） | **99.00%** | [detr](epoch-efficiency-detr-910b2c.json) |
| YOLO26s 分类 | AMP（`deterministic: false`） | 550.3 | 573.9 | 1.043× | FP16 矩阵峰值比（1.134×） | **91.94%** | [classify](epoch-efficiency-classify-910b2c.json) |
| YOLO26s 检测 | AMP（`deterministic: false`） | 648.4 | 625.3 | 0.964× | FP16 矩阵峰值比（1.134×） | **85.02%** | [detect](epoch-efficiency-detect-910b2c.json) |
| YOLOX-S | AMP | 790.0 | 568.6 | 0.720× | FP16 矩阵峰值比（1.134×） | **63.46%** | [yolox](epoch-efficiency-yolox-910b2c.json) |

注：
- **A800 算子耗时占比来源**：FAIR ResNet50 由 `nsys 2026.5.2` 离线导出 `epoch.1.nsys-rep` 与 `epoch.2.nsys-rep` 并按 `verification/reduce_torch7_epochs.py` 同窗口汇总（纯矩阵 60.92% + cuDNN FFT/Winograd 辅助 5.32% = 66.24%，矢量/非矩阵 33.76%）；DETR R50 解析四卡 `sample-r0~3.json.gz` 共 16 步 151 类内核汇总（若将 DETR 全部矩阵合并按严格 FP32 算，保守两项 Amdahl 为 84.37%；按单一 HF32 矩阵峰值比为 84.82%）。
- **YOLO26s 非确定性配置**：CANN 8.5.0 下启用 `torch.use_deterministic_algorithms(True)` 会使 `Conv2DBackpropFilter` 与 `BNTrainingUpdateGrad` 退化 4.2×–5.5×（检测 2,729.2 卡秒 / 分类 3,023.7 卡秒）；[configs/ascend_910b/yolo26s_detect.yaml](../configs/ascend_910b/yolo26s_detect.yaml) 与 [configs/ascend_910b/yolo26s_classify.yaml](../configs/ascend_910b/yolo26s_classify.yaml) 仅将 `deterministic` 置为 `false`，其余超参与上游公共配方一致（检测第 2 轮 mAP50–95 为 0.39411 vs 0.39416）。
- **DETR `Conv2d(1×1, stride=2)` 规避**：CANN 8.5.0 在动态奇数高度下 `Conv2DBackpropFilter` 会产生越界读与异常梯度（无论是否开启 HF32 或内部格式）；等价的 `stride=1` 子采样保护已收口至 `UP-MultiVendor/up/platform/ascend_npu/runtime.py`，不改动公共模型与验证 Hook。
