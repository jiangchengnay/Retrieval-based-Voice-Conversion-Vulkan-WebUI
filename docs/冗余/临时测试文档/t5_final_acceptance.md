# T5 验证验收：完整训练轮时间 vs CUDA 参考

> 目标（T1 设计 docs/参考/11-训练图下沉Zig设计.md L133/L145）：
> CUDA 参考基线 = 原版 RVC (torch/cu118) 相近硬件单步 ~0.8-1s/步 → 训练轮
> 时间 ≤3 倍（≤2.4-3.0s/步）。T5 = 完整训练 + CUDA 参考对比 + 最终轮时间记录。

## 验收口径

- 环境：本机（Vulkan 后端，GPU 未知型号，RAM ~11GB）；子进程隔离（防
  VRAM 累积 VkFailed）；完整训练 train_main（max_frames=80、train_d=True、
  判别器 bp 全开、seed=0、10 步/轮）。
- 轮时间 = STEP-PROF 每步 sum（train_step 全段，含 fwd/bwd/opt/损耗）。
- 稳态 = 去首步（冷启动/图构建）中位数。
- 脚本：`engine/_t5_final_bench.py` + `_t5_final_round.py`（commit 02c5012
  起，多轮修订）。

## 结果（2026-09-30，最新代码 HEAD）

| 配置 | 稳态轮时间 | vs CUDA ~1.0s/步 | 备注 |
|---|---|---|---|
| 全关（numpy 基准） | 13.99s/步 | 13.99x | 默认（BR_FWD_DEC=1 等既有 GPU 段仍开） |
| 图化全开（判别器 S/P fwd+bwd 整链图 + encq/flow fwd 图化） | **9.75s/步** | **9.75x** | RVC_TRAIN_GRAPH=1+GRAPH_BWD=1+ENCQ/FLOW=1 |

**图化总收益 -30%（14.0 → 9.75s/步）**——判别器整链图化贡献最大
（d_step 4.3→2.8s、g_disc 2.0→0.6s）；opt 图化单独 0.80x 负收益（传输壁）
且与判别器图化共存 VRAM VkFailed → 本配置关 opt 图化（T4-2 已独立验证）。

**目标 ≤3x 未达标（9.75x）**——差距 3.25 倍。

## STEP-PROF 分段（图化全开稳态）

| 段 | 耗时 | 说明 |
|---|---|---|
| g_bwd | 4.3-4.9s | 最大头：G/D 全链 backward |
| d_step | 2.8-3.3s | 判别器 fwd 图 + loss + opt_d |
| g_fwd | 1.2-1.4s | G fwd（dec BR 段式 + encq/flow 图化后剩余） |
| g_disc | 0.6-0.9s | G 步判别器推理 fwd |
| opt_g | 0.35s | numpy AdamW（图化负收益已关） |
| mel/其它 | ~0.1s | |

## g_bwd 深挖结论（本轮 BWD-PROF/BP-DBG/CG-DBG 实测）

- g_bwd 4.5s 组成：conv1d bp 累计 ~1.5s（L553，dec/enc）+ leaky bp ~0.5s
  + 判别器 P bp 图 ~0.53s（18 次/步，均 30ms）+ conv1d_groups/identity 等
  ~1s + Python 调度 ~1s。
- **每层 conv1d bp 固定 ~25ms（与形状无关）**：CG 三合一 kernel 4-13ms/层
  + 固定 ~12ms（_resolve_input/_alloc_output/_record 链式录制开销）——
  20-30 层/步 × 25ms ≈ 0.6-0.75s/步 结构性固定开销。
- 判别器 bp 图化生效（bwd_run 30ms/次，18 次/步 = 0.53s）。
- stride>1 conv1d bp：实测训练层全部 stride=1（修复无效判死，无害保留）。

## 未达标根因（结构性，非单点可修）

1. **Python 逐算子调度固定开销**：tape.backward 逆序循环 ~1.5s/步（J27
   历史诊断）——下沉 Zig（T4-③ 终极形态）需架构级重构。
2. **链式录制固定开销 ~25ms/层**：BatchRunner resolve/alloc/record 元数据
   + FFI——批量/下沉可减半，工程中等。
3. **GPU kernel 效率**：conv1d_groups_bwd mode0 每输入元素串行 576 MAC
   （无共享内存复用）——tile 优化潜在 1-2s/步（r32 预研 ④，大工程）。
4. **dec fwd 剩余 numpy 段**（g_fwd 1.2-1.4s 中）：predictor/post/emb 等
   未图化段。

## 诚实结论

- **功能层面**：T0-T5 全部阶段完成——引擎训练算子（op23-37 等）、
  encq/flow fwd 图化、判别器 S/P fwd+bwd 整链图化、AdamW 优化器图化、
  全链门禁/灰度/零回归 PASS（各阶段文档与脚本可回退）。
- **性能层面**：图化累计 -30%（含各阶段：T4-1 fwd 图化、T3 系列
  传输/调度优化），但**最终轮时间 9.75x CUDA 未达 3x 目标**；差距源于
  剩余结构性固定开销（Python 调度下沉/链式录制/GPU kernel 效率），
  单项收益 0.3-1.5s 且需大工程——如实记录，不虚报。

## 后续优化清单（若继续，按收益排序）

1. tape.backward Python 调度下沉 Zig（-1.5s，架构级，数月工程）
2. conv1d_groups_bwd tile/共享内存优化（-1-2s，引擎 shader 大改）
3. 链式录制批量下沉（-0.3s，中等）
4. dec 剩余 numpy fwd 段图化（-0.5-1s，中等）
