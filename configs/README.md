# 实验配置

每份 YAML 的 `recipe` 选择模型、任务、数据集实现、预处理和指标。`paths` 或 `mounts` 指向实际数据，相对路径以当前 YAML 所在目录为准。`platform` 填当前平台注册名。五项主实验固定使用四卡。调试时可复制一份配方，单独调整 `runtime.expected_world_size` 和 batch。

| 任务配置 | 需要准备的输入 |
| --- | --- |
| [ResNet50 FAIR](resnet50-fair.yaml) | ImageNet-1K 的 `train/`、`val/` 和 `meta/{train,val}.txt`。清单每行是相对图片路径和类别编号。 |
| [YOLOX-S](yolox-s.yaml)、[DETR R50](detr-r50.yaml) | [COCO 2017](https://cocodataset.org/#download) 的 `train2017/`、`val2017/`、`annotations/`。DETR 首次运行需下载 TorchVision 的 ResNet50 V1 骨干。 |
| [YOLO26s 检测](yolo26s-detect.yaml) | `data/coco/coco.yaml`、对应的图像、标签和标注，以及 [Objects365 初始化权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-objv1-150.pt)。 |
| [YOLO26s 分类](yolo26s-classify.yaml) | [ImageNet-1K](https://www.image-net.org/download.php) 的 `train/<类别>/` 和 `val/<类别>/`。 |

`experiment: accuracy` 将指标写入 `accuracy.jsonl`。`experiment: efficiency` 用同一配方计时，`epochs` 指定测量轮数（默认 10），结果写入 `efficiency.json`。[效率 YAML 示例](resnet50-fair-efficiency.yaml)

两项 YOLO26 实验都从 `weights/yolo11n.pt` 加载官方 AMP 检查用的模型。`install` 安装对应版本的 Ultralytics，`prepare` 下载所需输入。已有数据时可直接填写 `paths` 和 `mounts`。[安装与准备命令](../results/main-experiments.md#安装与运行)
