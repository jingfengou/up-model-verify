# 贡献指南

## Commit 格式

```text
[type] 具体改动

说明改动原因、涉及的行为和验证结果。
```

常用类型：`feat` 新功能、`bugfix` 问题修复、`refactor` 重构、`docs` 文档、`test` 测试、`build` 构建与依赖。

例如：

```text
[docs] 补充 C500 与 MLU590 的环境和启动命令
[feat] 注册新平台的运行时和专用算子
[bugfix] 修正验证入口的 checkpoint 加载路径
```

## 原子化提交

每个 commit 完成一件事，包含这件事所需的代码、配置、文档和测试。独立改动分开提交，保证每个 commit 都能单独理解、审查和回退。

标题写出具体行为；正文说明为什么修改，以及怎样验证。提交前整理临时修补，提交经过自查的最终版本。

## 提交前自查

1. 检查本次 diff，确认改动符合预期。
2. 运行与改动相关的检查，并在 commit 正文或 PR 中写明命令和结果。
3. 检查暂存区；只提交正式源码、必要配置、文档和可复用测试。调试脚本、临时日志、缓存、构建产物、个人路径和凭据留在本地。

```bash
git diff --cached
git diff --cached --check
```

结果表由 JSON 生成。修改结果或汇总逻辑后执行：

```bash
python generate_summary.py --update
python generate_summary.py --check
```

实验记录提交实际命令、有效配置、权重摘要、环境和原始指标；大体积权重与日志通过[归档索引](results/artifacts.md)引用。
