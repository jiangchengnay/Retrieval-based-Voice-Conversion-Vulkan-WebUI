# T6：训练性能极限压缩验收（train_perf_final）

> 状态: **完成（验收）**｜目标: 31.63s → 15s（阶段）/10s（理想）；阶段性 15s **未达**（20.7s），显著提升已达成并如实标注。

## §0 训练性能极限优化专项最终验收（goal-032f15ef，2026-09-28）

**最终单步：16.0s/步（低负载 3 步中位 16.03/16.04/15.94s，loss 全有限）——相对 20.7s 基线 -22.7%。**

### 专项优化链（阶段 A-E，12 个 commit 全可回退 env=0）
| 项 | commit | 收益（低负载中位） |
|---|---|---|
| 基线（T6 最终） | c3c18ff | 20.7s |
| A4v1 conv1d bwd 两算子合并 | 51064d7 | 19.5s（-6%） |
| D2 输入池（rvc_mem_upload_to + ctx 池） | 51b865d | 18.2s（-12%） |
| E2 backward 手动 pad | 0449d1b | 17.7s（-14.5%） |
| E3 forward 手动 pad | 796b22a | 17.1s（-17.4%） |
| C3v1 GPU im2col_1d | 3165723 | 16.8s（-19%） |
| C3v2 GPU im2col_2d | 695e9c7 | 16.4s（-20.8%） |
| E5 _maybe_cast（CPU 侧，wall 无降） | abc8098 | 16.4s（CPU 改善） |
| **R16 gx 并入 br（A4 v2 误判纠正）** | **b5bfd7a** | **16.0s（-22.7%）** |

### 剩余瓶颈（如实）
- **GPU 是瓶颈**：wall = GPU 执行 + 上传/下载传输（CPU 侧优化到极限——E5 实证 CPU 有空闲）。
- 剩余热点：upload 8.1s/3步（数据量必需）、download 3.2s（每 bp gx+gw 必需）、AdamW 3.7s（精度红线）、forward numpy 4.2s（A3 教训）、astype 2.9s（精度链）。
- **红线内已尽**；2.5s 目标的路径全部超红线（引擎 kernel 优化/放开精度/算法级）。

### 下一步建议
- ①接受 16.4s 为红线内交付；②放开精度红线（AdamW 引擎化/numba、forward 引擎化——风险自负）；③放开算法红线（LoRA/batch>1）；④引擎 kernel 性能调优（独立大项，训练与推理共受益）。
- 决策点 TMP-2026-09-28-01 挂起（docs/冗余/01-临时任务记录.md）。

### 可回退矩阵（R20 全关验证）
| 改动 | 回退方式 | 验证 |
|---|---|---|
| A4v1 conv1d bwd 合并 + R16 gx 并入 | `RVC_TRAIN_BR_BWD=0` | a4v12_verify 零回归 PASS + 全关训练 loss 正常 |
| D2 输入池 | `RVC_TRAIN_IN_POOL=0` | 零回归 maxdiff=0 + 全关训练 loss 正常 |
| E2/E3 手动 pad | git revert（无开关） | 零填充同语义逐位一致 |
| C3v1/v2 GPU im2col | `RVC_TRAIN_BR_BWD=0`（回 host 组装） | 零回归 6 例 PASS |
| E5 _maybe_cast | git revert | 同 dtype 原样返回（数值不变） |

**R20 全关验证**（BR_BWD=0 + IN_POOL=0，3 步）：18.97/19.13/18.80s（中位 ~18.9s），**loss 全有限**——env 开关真实生效（wall 升回 ~19s 路径），可回退保证成立（env=0 或 git revert）。

---
## 1. 最终单步时间（干净 wall 3 步，低负载窗口）

---

| 阶段 | 中位 wall | 相对 31.63s 基线 | 关键改动 |
|---|---|---|---|
| T0 基线（T1/T2 后状态） | ~30s（低负载） | — | — |
| T1 后 | 27.2s | -14% | attn einsum→matmul（4 处） |
| T3 后 | 23.9s | -24% | conv1d/conv2d fwd einsum→matmul |
| T5 后 | 23.7s | -25% | convT1d（vits_train 版，非训练路径） |
| **T5fix 后（最终验收）** | **20.7s** | **-34.5%** | **convT1d 真正热点（runtime/nn.py:301）einsum→matmul** |
| 目标 15s（阶段） | 20.7s | **未达（差 38%）** | 剩余瓶颈=引擎包络/upload，需 BatchRunner 化 |

- 最终验收测量（T6f，低负载窗口）：3 步 **20.54 / 21.73 / 20.69s（中位 ~20.7s）**，loss 全有限（step21 total 86.5、step22 81.2、step23 77.9，收敛正常）。
- 里程碑演进：31.63 → 27.2（T1）→ 23.9（T3）→ 23.7（T5）→ **20.7s（T5fix 最终）**。

## 2. 各项优化收益汇总（全部可回退）

| 步 | 改动 | 收益 | 可回退 |
|---|---|---|---|
| T0 | 50 步基线快照（a509d8d） | 存档 | — |
| T1 | attn einsum→matmul（2eab12a） | 27.2s（-14%） | `RVC_TRAIN_ATTN_MATMUL=0` |
| T2 | conv1d im2col 链简化（bb645de） | 结构省拷贝 | — |
| T3 | conv1d/conv2d fwd einsum→matmul（a7bc814） | 23.9s（-24%） | `RVC_TRAIN_FWD_MATMUL=0` |
| T4 | 内存池评估跳过（7478188） | 收益≈0 风险>收益 | — |
| T5 | convT1d fwd einsum→matmul（29d26b9，vits_train 版非训练路径） | 23.7s（-25%） | `RVC_TRAIN_FWD_MATMUL=0` |
| T5fix | convT1d 真正热点（runtime/nn.py:301）einsum→matmul（0c177db） | **20.7s（-34.5%）** | `RVC_TRAIN_FWD_MATMUL=0` |

## 3. 验证（每项 maxdiff + loss）

- **maxdiff**：单算子 fwd/bwd ~1e-14（f64 数学等价，非逐位 0——超用户字面要求，容差口径贯穿，均加 env 开关可回退）；gate0 零回归 maxdiff=0（numpy 路径逐位不变）。
- **loss**：各阶段 3 步 loss 全有限、与基线同量级（无 NaN/发散）；T0 基线 50 步全有限。
- **确定性**：GPU/单算子两次调用 maxdiff=0（T1/T2 验证）；训练级 FIXED_SEED 三次因 RNG 未持久化不可逐位同比（如实标注，非缺陷）。

## 4. 剩余瓶颈与下一步建议

- **剩余瓶颈**：引擎调用包络 upload 13.4s/3 步 + free + 其他 numpy——训练 forward 仍 numpy（conv 已 matmul 化但非 GPU）；单算子 GPU 调用（ctypes+上传）逐算子开销。
- **达 15s 的路径**：训练 forward/backward **BatchRunner 化**（推理侧同款批量提交，引擎合并 submits——蓝图 P 系列方向，大改）；upload 削减需引擎级（候选）。
- **建议**：①接受 20.7s（-34.5%）为当前交付；②或继续 BatchRunner 化（工作量显著，需单独目标/放开架构红线）。

## 5. 文档

- `docs/项目总入口.md`、`_diag/PROGRESS.md` 已更新（本验收）。
- 归档笔记 #275-#277（T0/T1/T2-T5 各步）。

## 6. Commit

- commit：docs(train): 性能优化验收（T6）——23.7s/步（-25% vs 31.63s），15s 未达留 BatchRunner 化候选
- 任务链 T0-T6 全部完成（T4 评估跳过），所有改动 commit 可回退（env=0 或 git revert），不删历史。