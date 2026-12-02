# 文档总览

按“结果 → 复跑 → 归档”的顺序阅读。

| 目标 | 入口 |
|---|---|
| 看当前主表 | [根目录 README](../README.md) |
| 检查结果 JSON 与首页 | [generate_summary.py](../generate_summary.py)、[平台结果](../cuda/results.json) |
| 跑完整验证 | [verification/README.md](../verification/README.md) |
| 查官方与实际配方 | [results/recipes.md](../results/recipes.md) |
| 查 checkpoint、日志、SHA-256 | [results/artifacts.md](../results/artifacts.md) |

## 两个仓库如何配合

1. 在 UP-MultiVendor 选择 YAML、平台和训练/推理入口。
2. 在本仓库用固定 checkpoint 和完整验证集复核结果。
3. 将环境、配置、权重和指标写进对应平台的 results.json。
4. 运行 `python generate_summary.py --check`，再更新首页主表。

本仓库不维护训练循环，也不把单图 CPU smoke test 当作 benchmark 精度。
