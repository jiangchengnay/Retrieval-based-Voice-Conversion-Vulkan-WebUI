# 阶段 A4：backward 批量提交（进度）

> 状态: **v1 完成（conv1d 合并，默认开）；v2 conv2d 合并弃用；v3 组间合并候选**｜commit e83b47f→17c5902

## v1：conv1d_backward_gpu 两算子合并（完成，默认开）

- **改动**：`conv1d_backward_gpu` 的 gx（conv_transpose1d）+ gw（matmul）两引擎调用合并进**一个 BatchRunner → 一次 commit**（RVC_TRAIN_BR_BWD 默认 **1**；=0 原逐算子路径，逐位一致）。
- **修正记录**：首版位置参数错位（conv_transpose1d 第 4 位是 out 非 stride）→ 关键字参数修正；**判别器 S 参数 3 例逐位 maxdiff=0 验证通过**。
- **数值**：同 kernel 同参数 → 与逐算子调用**逐位一致（零回归）**；端到端训练 loss 全有限。
- **收益（A5 验收，低负载 3 步中位）**：**19.56 / 19.50 / 19.49s（中位 ~19.5s）** vs 20.7s 基线（T6 最终）→ **-1.2s（-6%）**。

## v2：conv2d 合并（弃用）

- 实施过 BatchRunner.conv_transpose2d + FFI rvc_batch_add_conv_t2d（engine.batchAddConvT2d 已存在）→ conv2d_backward_gpu 合并。
- **弃用原因**：stride>1 时 batch conv_t2d 与单发**数值差 3-7e-4**（非零回归，违背"不动模型精度"红线）→ 回单算子。代码保留（候选：查明 batchAddConvT2d 与 convTranspose2d 的 push/kernel 差异后修复可用）。
- 教训：同 kernel 同 push 应逐位一致——batch 路径有隐藏差异（待查 engine.zig batchAppend vs rec.dispatch）。

## v3 候选：conv1d_groups bp 组间合并（实施后无收益，默认关）

- **实施**：conv1d_backward_gpu 加 `br=None` 录制模式（返回 BatchTensor，dilation=1）；backend 透传 br；conv1d_groups.bp 组间合并（≤170 组/批，引擎上限 384）。
- **修复**：分组卷积权重 C 维已是 C//gs → gw reshape 用 `_w.shape[1]`。
- **验证**：br 模式与默认**逐位一致**（gx/gw md=0，判别器 S 参数）；端到端 loss 有限。
- **收益实测**：**无收益（+0.5s）**——20.0s vs v1 19.5s——省 submit（342 次→~8 commit）被 br 管理/上传包络抵消；同 A3 教训：**输出全回 host 时批量收益有限**。
- **决策**：`RVC_TRAIN_BR_BWD_GROUPS` 默认 **0**（v3 关闭）；默认路径=v1（组内合并，19.5s）。阶段 C（GPU 内链不回 host）才是批量大收益的正路。
- **R27 复核（2026-09-28，C3/R16 后）**：成本结构变化（输入池+im2col GPU）后重测 `BR_BWD_GROUPS=1`——**17.08/16.99/17.04s（+0.7s vs 默认 16.3s）仍无收益**——回 host 约束（每 bp gx/gw 下载+br 包络）不变——**确认关闭正确**（维持默认 0）。

## 决策

- v1 默认开（零回归 + -6% 收益，19.5s）。
- v2 弃用（精度红线）；候选待查。
- v3 默认关（实测无收益）；代码保留可回退。