# 阶段 B：选择性引擎化（逐项评估）

> 建立：2026-09-27（训练性能极限优化专项）｜阶段 A 验收后评估——目标 10-15s→5-10s。
> 纪律：每项评估现状/收益/风险后决策；收益小或精度风险（红线"不动模型精度"）→ 记录跳过，不硬做。

## B1：forward conv/matmul 引擎化（P0，估收益高）

- **现状**：训练 forward conv1d/conv2d/convT1d 为 numpy matmul（T3/T5 已 einsum→BLAS matmul，快）；attn 已 matmul 化。
- **收益评估**：numpy BLAS 已接近 GPU 单算子（f64）；搬 GPU（f32）中间值仍需回 host（tape 逐算子记录）→ 同 A3 教训（download 开销抵消 GPU 计算收益）。
- **风险**：f32 vs f64 精度降（forward 输出进 tape/损失链）——maxdiff 超容差风险。
- **决策**：**跳过**（A3 实测 forward 批量化收益≈0；单算子同因）。

## B2：backward conv/matmul 引擎化（P0）

- **现状**：**已 GPU 化**（conv1d/conv2d backward，T1/T2）+ A4 v1 合并（19.5s 收益 -6%）。backward 的 attn matmul（ga/gb）为 numpy BLAS。
- **收益评估**：attn backward matmul 引擎化——BLAS vs GPU f32——收益小+精度降。
- **决策**：conv 已覆盖；attn backward **记候选**（阶段 C GPU 内链时一并处理，届时中间不回 host 收益才成立）。

## B3：attention 引擎化（forward+backward，P1）

- **现状**：attn QK/SV forward 已 matmul 化（numpy BLAS）；backward 同。
- **收益评估**：attn 是训练大计算量之一——但引擎 attn_qk/attn_sv 为 f32（推理用）——训练 f64 精度链（mel/kl 损失敏感）→ f32 降精度风险高。
- **决策**：**跳过**（精度红线；收益/风险比差）——阶段 C 若做 GPU 内链再评估（容差验证）。

## B4：优化器更新（AdamW）引擎化（P1，估收益中）

- **现状**：AdamW numpy f64（3.8s/3 步 ≈1.3s/步）——**收益确定（~1s/步）**。
- **风险**：**参数更新是模型精度核心**——引擎 f32 更新 vs numpy f64 → 训练精度降（用户红线"不动模型精度"）——**不可接受**。
- **决策**：**跳过**（精度红线；更新保持 f64 numpy）。

## B5：梯度累加引擎化（P2，估收益低）

- **现状**：训练梯度累加（gb/embedding scatter-add）为 numpy sum——判别器 gb 等小量。
- **收益评估**：小（numpy sum 已快；引擎无归约算子——C4 GPU原子归约候选）。
- **决策**：**跳过**（收益小；GPU 原子归约=蓝图 C4，记阶段 C 候选）。

## B6：elementwise（大张量）引擎化（P3）

- **现状**：GELU/softmax 等 elementwise numpy——大张量时 BLAS/ufunc 快。
- **收益评估**：小（numpy ufunc 已向量化）；GPU f32 精度降。
- **决策**：**跳过**（收益小+精度风险）。

## 阶段 B 验收

- **逐项评估完成**：B1/B3/B4/B5/B6 跳过（A3 教训/精度红线/收益小）；B2 conv 已覆盖（T1/T2+A4），attn backward 记候选（阶段 C）。
- **结论**：选择性引擎化的剩余项在"精度红线 + 回 host 约束"下**无新增收益可做**——阶段 B 验收通过（无改动），**转阶段 C（训练图整体 GPU 化——中间不回 host，批量/GPU 收益才成立）**。
- 目标 10-15s：当前 19.5s（阶段 A 最终），阶段 C 预期主力突破。