# 缺陷审计归档（_audit/）

本目录集中归档 RVC-Vulkan 项目历次缺陷审计的产物。

## 目录

### `bug检查_上一任/`（97 文件，0.1 MB）
**来源**：上一任开发者的全量审计（对应 `rvc-vulkan/bug检查/`，git 跟踪）。
**内容**：5 阶段系统排查 + 14 条修复记录 + 全量 bug 分级总表（131 项）。
**状态**：其中 P0/P1 一批已修复并提交 git（见 `修复记录/`）。

### `RVC-Audit2_本轮/`（132 文件，0.4 MB）
**来源**：2026-10-12 全链路审计（独立 AI 执行，13 条验证缺陷）。
**内容**：
- `04_缺陷库/`：13 条已验证缺陷（BUG-001~013），全部含复现脚本
- `sandbox/`：复现/验证脚本
- `00_总览/`：总索引、进度、方法
**状态**：13 条**全部已修复**（提交 `2b87cc6` @ rvc-vulkan、`6de45ef` @ opensource），
并入 Release `v0.0.2`。

## 两轮审计对比

| | bug检查_上一任 | RVC-Audit2_本轮 |
|---|---|---|
| 覆盖 | 5 阶段、底层引擎→前端 | runtime/models/dsp/train + 引擎 |
| 产出 | 131 项分级 + 14 修复记录 | 13 条验证缺陷 |
| 验证 | 部分复现 | 全部复现 |
| 修复 | P0/P1 一批 | 13 条全修 |

## 已修复缺陷对照（本轮 13 条）

| 编号 | 缺陷 | 修复位置 |
|---|---|---|
| BUG-001 | convT1d 切分 output_padding 错位 | vulkan_ops.py |
| BUG-002 | BatchTensor.numpy 文档矛盾 | vulkan_ops.py / tests_backend.py |
| BUG-003 | IVF d2 缓存键冲突 | pipeline.py |
| BUG-004 | dec resident 数值偏差（文档） | tests_persistent.py / vits.py |
| BUG-005 | 训练冒烟 lock_frames 假绿 | tests_vits_train.py |
| BUG-006 | 测试缺音频资产 | _test_assets.py（新增） |
| BUG-007 | clarity_mix 并发串味 | vits.py / pipeline.py |
| BUG-008 | _OUT_NO_POOL 文档矛盾 | vulkan_ops.py |
| BUG-009 | FCPE 除零 NaN | fcpe.py |
| BUG-010 | AutogradTape dtype 梯度丢失 | vits_train.py |
| BUG-011 | SmartSampler 段最优存引用 | smart.py |
| BUG-012 | IP 索引被当 L2 | retrieval.py / ivf_index.py / pipeline.py |
| BUG-013 | change_rms 空输出除零 | pipeline.py |
