# 阶段 A3：forward 批量提交试点（判别器 P BatchRunner 化）

> 状态: **完成（试点结论：收益≈0，forward 批量化放弃，重心转 A4 backward 批量）**｜commit 8b7405d

## 实施内容

- `tape.record_conv2d / record_leaky_relu`：纯记录方法（forward 已由外部引擎执行，只压 bp 不重算）。
- `DiscriminatorP.forward` 加 `RVC_TRAIN_BR_FWD=1` 分支：8 个判别器 P × (5 conv2d+leaky + post conv2d) **整链录制进 BatchRunner → 一次 commit** → commit 后逐层下载（conv out + leaky out）填 tape（bp 复用 record_*）。
- 可回退：RVC_TRAIN_BR_FWD=0 走原逐算子 numpy forward（零回归）。

## 数值验证

- 判别器级 on/off 对比（真实尺度输入 2^13，kernel W=1）：scores/fmap **maxdiff rel 2.2e-6**（GPU f32 forward vs numpy f64——容差内，loss 同量级）。
- 端到端训练 3 步（RVC_TRAIN_BR_FWD=1）：**24.21 / 23.52 / 23.42s**，loss 全有限（step21 total 84.9、step23 78.0）。

## 收益评估（诚实结论）

- **无正收益**（23.5s vs 无 BR 低负载 20.7s——至少无正收益证据，可能窗口因素或微负）。
- **根因**：训练 forward 本是 **numpy（f64，无 GPU 往返）**——BatchRunner 化把 forward 搬 GPU，但 tape 需要每层中间值 → **88 次 download/步（新增 GPU 往返开销）**；省下的 submit/wait 包络在 forward 原本不存在（forward 不调 GPU）。**净收益≈0 或负**。
- **教训**：批量提交只对"原本就走 GPU 单算子往返"的调用有价值（backward 的 conv1d/conv2d 引擎调用——A4 目标），对 numpy forward 无意义。

## 决策

- **放弃 forward 批量化**（A3 记录跳过后续 forward 链：生成器 dec 同理——numpy forward 无往返可省）。
- **重心转 A4：backward 批量提交**——backward 的 GPU conv（conv1d/conv2d backward 单算子调用 ~2200 次/步）是真正可批量化的目标；实现即"tape 回放的 GPU 调用录制进 BatchRunner"——与阶段 C（训练图 GPU 化）同构，A4 作为其简化原型先行。
- 保留 record_* 方法与 BR_FWD 开关（可回退、供 A4 复用）。

## 遗留

- 未撤销 BR_FWD 代码（可回退开关，默认 0；未来若 forward 端无需中间值的子链可复用）。
- A4 复杂度预估：中-高（tape 回放重构 + BatchRunner 覆盖度（conv backward 需 matmul/引擎 kernel 组合）+ 数值容差）。