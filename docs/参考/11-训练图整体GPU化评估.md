# 11-训练图整体 GPU 化评估（阶段 C，C1）

> 建立：2026-09-27（训练性能极限优化专项）｜目标：5-10s→3-5s 的主力突破（GPU 内链——中间张量不回 host）。

## 1. 当前训练 GPU 化程度（现状）

- **forward**：全部 numpy（f64；conv 已 einsum→BLAS matmul 化 T3/T5）——**无 GPU 往返**。
- **backward**（tape 逆序回放 bp_fn，vits_train.py backward）：
  - conv1d backward：GPU（T1，`RVC_TRAIN_CONV1D_BWD_GPU`）→ A4 v1 两算子合并 BatchRunner（默认开）。
  - conv2d backward：GPU（T2 单算子）。
  - conv1d_groups backward：逐组 GPU conv1d_backward（判别器 S）。
  - attn backward：numpy matmul（BLAS）。
  - 其余（layer_norm/softmax/leaky/gelu/AdamW 等）：numpy。
- **回放模式**：每个 bp_fn 返回 ndarray 梯度（host）→ tape 累加器按 id 累加 → 传给下一个 bp_fn 作 go——**每层梯度都回 host**（f64 精度链）。

## 2. 全 GPU 化的改造量（诚实评估）

**目标**：backward 链 GPU 内流转（中间梯度 BatchTensor 不回 host）→ 只下载最终每参数梯度（gx/gw/gb 给优化器）。

### 障碍点
1. **tape 回放结构**：逆序逐 bp_fn——需支持"bp_fn 输出 BatchTensor 传给下一 bp_fn"（GPU 内链）+ commit 时机（整链末尾一次）+ 非 GPU bp 的衔接（混合模式回落点）。
2. **conv1d_backward_gpu 的输入**：go 若是 BatchTensor（层间流转），`np.asarray(go)` 不可用（录制期不可读）——需支持 BatchTensor 输入（convT1d/matmul 直接吃 BatchTensor）。
3. **gw 计算的 go 展平**：`go_r = go.reshape(O, B*oL)`（host 视图）——BatchTensor 无视图操作——需引擎 transpose（BatchRunner.transpose 已有）组合 `gw = matmul(go^T 展平, xw)`——**展平顺序必须与 im2col 两侧一致**（A4 v2 教训：次序错=数值错）。
4. **精度**：backward 链全 f32（引擎）vs 现 f64 链——**梯度精度降**（用户红线"不动模型精度"）——需逐段 maxdiff 验证（容差 ≤2 f16 ULP 先例）；判别器/生成器梯度敏感度不同（mel/kl 链）——**高风险**。
5. **非 conv 算子**：attn backward（matmul）、layer_norm 等 numpy bp 在 GPU 链中间时需回落 host（断链）或引擎化（B3 已记候选）——**混合模式复杂**。

### 改造清单（估）
- tape.backward：GPU 链模式（录制/commit/下载分发）——中-大。
- conv1d_backward_gpu：BatchTensor 输入支持（go/x）+ gw 引擎展平（transpose 组合）——中。
- 数值容差验证体系（链级 maxdiff）——中。
- 总估：**大改动**（数日级工作量拆解），且精度风险高。

## 3. 先例参考

- **推理侧**：hubert/vits 已做 GPU 内链（BatchTensor 流转、中间不回 host、一次 commit——`_dec_batch_forward` 整段录制）——**同构先例存在**（推理）。训练侧 backward 无先例（本项目首创）。
- 引擎能力：BatchRunner 覆盖 matmul/conv1d/conv2d/convT1d/transpose/attn_qk/attn_sv/elementwise（推理已验）——**算子覆盖够 backward 主体**（attn backward 的 matmul 可录）。

## 4. 风险评估

| 风险 | 级别 | 缓解 |
|---|---|---|
| 精度（f32 梯度链 vs f64） | **高** | 分段 maxdiff 验证；容差超限回退 f64 段 |
| 复杂度（tape 重构+BatchTensor 输入+展平对齐） | 中-高 | 分步实施（先判别器 S 纯 conv 链试点） |
| 收益不确定（download 省了但引擎展平增开销） | 中 | 试点后干净 wall 测 |

## 5. 建议（C2 设计输入）

- **分步实施**：
  1. **C3 试点：判别器 S backward 整链 GPU 化**（6 层 conv1d_groups 纯 conv 链——无 attn/norm 混合，层间 gx 用 BatchTensor 流转；gw/gb 下载；go 为 BatchTensor 时 gw 用引擎 transpose+matmul 展平）——收益可测（省层间 6×大张量 download/upload 往返）→ 验证（逐位/容差 + wall）。
  2. 试点收益成立 → 推广（conv2d 判别器 P 链、生成器 convT1d/attn 链）。
  3. 收益/风险比不好 → 记录跳过，转阶段 D（Python/内存/调度）。
- 成功标准：单步 3-5s（阶段 C）；每项 maxdiff≤容差、loss 有限、可回退（env=0）。

## 6. 可行性结论（C1 定稿，2026-09-27）

**决策：阶段 C 记录跳过（收益/风险比差）**，依据：

1. **层间 leaky_relu 挡路**：判别器 S/P 层间均有 leaky（numpy elementwise backward 需 host mask `(x>=0?1:slope)` 构造→上传，+go 下载）——**GPU 内链被 numpy elementwise 断开，收益被 host 往返抵消**（同 A3/A4 v3 教训）。
2. **精度红线**：backward 链全 f32 vs 现 f64——梯度链精度降（mel/kl 敏感），需逐段容差验证——高成本高风险。
3. **复杂度**：tape 回放结构重构 + conv1d_backward 支持 BatchTensor 输入 + gw 引擎展平（transpose 组合对齐 im2col 次序——A4 v2 教训）——大改。
4. **upload 大头无法根治**：backward 每 bp 上传 x/w/go（forward 输入各层不同、权重每步更新、go 需 host 累加）——GPU 内链只省 go 往返（被 leaky 抵消）。

**转阶段 D（Python/内存/调度）**：reshape 7.1s/3 步（~5.9 万次/步，im2col 组装+download reshape）是 Python 层最大可减项；D4 numba JIT（零精度影响、热路径组装/回退）为重点；D2 br 对象复用（~9000 次/步创建释放）可减小开销。
**遗留候选**：GPU 原子归约（C4）、引擎 leaky backward、attn backward 引擎化（B3）——若阶段 D/E 后仍远未达标再评估。