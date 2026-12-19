# R-T0 现状确认：训练执行重构起点盘点（2026-10-01）

> goal-97da2d97 阶段二任务链第一项。职责：确认「现有图执行器覆盖段 / 异步设施 / Python 逐算子剩余段」，为 R-T2 设计提供事实基线。
> 输入：docs/参考/11-训练图下沉Zig设计.md（T1 定稿）+ _diag/t5_final_acceptance.md（T5 验收）+ engine/src/graph.zig + runtime/graph_runner.py + runtime/models/vits_train.py 实读。

## 1. 结论摘要

**训练图执行器已落地（Zig 侧 + Python 封装），但驱动方式全部同步；异步流水线设施已就绪但从未启用。** 本专项「Zig 异步图驱动」= 在已有图执行器上叠加异步提交/多步在途/流水线，**不重写任何已有 kernel 与图执行器**——与指令硬约束一致。

## 2. 已有资产盘点（保留，不重写）

### 2.1 Zig 侧图执行器（engine/src/graph.zig，106 行，T2 POC 落地）

| 能力 | 实现 | 说明 |
|---|---|---|
| GraphNode | extern struct（op/a/b/c/out/p[11]） | 与 rvc_batch_add 扁平参数同构，SSA buffer 句柄编码依赖 |
| Graph.create | 深拷贝节点表 + 引擎指针 | 静态编译一次 |
| **Graph.run(async_)** | batchBegin → N×batchAddOp → batchCommit(Async) | **async 参数已支持**，但 Python 端恒传 0（§3） |
| Graph.wait | engine.batchWait | 等待在途；同步提交后 no-op |
| Graph.discard | batchDiscard | 幂等 |

### 2.2 引擎异步设施（engine.zig / recorder.zig，已就绪未用）

- `batchCommitAsync`（engine.zig:3217）：一次 submit 不等待，驻留 recorder 在途帧；队列顺序执行保证后读安全。
- `MAX_INFLIGHT = 4`（recorder.zig）：最多 4 帧在途——**流水线深度已具备**。
- `batchWait`（engine.zig:3247）：阻塞至全部在途完成。
- 语义：**多批独立提交 → 一次 wait**；batch 间数据依赖由队列顺序天然满足（无需显式 fence 等待）；wait 仅在 host 读结果（下载）或释放 buffer 前需要。

### 2.3 Python 侧图驱动（runtime/graph_runner.py，78.9KB，T3/T4 落地）

| 图 | 覆盖段 | 开关 | 驱动方式 |
|---|---|---|---|
| DiscGraph（判别器 S/P forward） | op23 conv1d_groups ×6 + leaky×6 + conv1d post | RVC_TRAIN_GRAPH=1 | 整链一次 run |
| DiscGraph bwd（判别器 backward 整链） | bwd_run（go+FM 种子，18 次/步 30ms） | RVC_TRAIN_GRAPH_BWD=1 | 图内整链 |
| EncGraph（enc_q/flow/enc attn fwd） | conv1d/conv_t1d/leaky/mul/add 分段 | ENCQ/FLOW/GRAPH_ENC+ATTN_MATMUL=1 | 分段 run |
| DecGraph（dec 主体） | conv1d/conv_t1d/leaky/add | RVC_TRAIN_GRAPH_DEC（BR_FWD_DEC 门之上） | 一次 run |
| AdamW 优化器图（T4-2） | op30-37 | RVC_TRAIN_GRAPH_OPT=1 | **负收益已关（0.80x）** |

- 图构建：`_build_s/_build_p/_build_s_bwd/_build_p_bwd/_make_wn_conv_graph` 等静态编译一次；A/B 双缓冲轮转（D/G 步 real/fake 交替）。
- 输入：每步覆写固定 buffer（wpers 权重常驻 + set_input 数据槽）；输出：BatchTensor 链匹配（J19 硬约束，backward 直接消费图 buffer 零上传）。
- **生命周期**：Python 管理 buffer；Graph 只持节点表（无分配）。

### 2.4 训练循环接线（runtime/models/vits_train.py + runtime/train/train.py）

- `_graph_runner()` 模块级惰性单例；`_release_graph_runner()` 释放。
- 判别器 forward：`forward_graph` → `pair.run(x_np, runner=_chain_br())` → `_record_graph_fwd/_bwd`。
- enc_q/flow/enc：`_forward_graph` 门控（GR 图化 → br 图化 → numpy 兜底三级）。
- dec：`forward_graph`（`RVC_TRAIN_GRAPH_DEC` 高于 BR_FWD_DEC 门）。
- **图化全开配置（T5 验收 9.75s/步）**：GRAPH=1 + GRAPH_BWD=1 + ENCQ/FLOW=1 + GRAPH_DEC=1；opt 图化关。

## 3. 关键缺口：异步从未启用

- `GraphRunner.run(g)`（graph_runner.py:328-329）：`rvc_graph_run(g.value, 0)`——**async 恒为 0（同步 commit+wait）**。
- 全训练循环无任何 `rvc_graph_wait`/`batchCommitAsync` 调用点（测试 only）。
- 后果（T5 数据）：submit+wait 往返 ~6-13ms/次 × 每步图段次数（判别器 18 次 bwd + 多段 fwd）≈ 每步固定损失；且图段之间 Python 串行编排（run→返回→下一个 run），GPU 空闲窗口未利用。
- **本专项核心落点**：①多图段在途（判别器 bwd 与 dec fwd 等无数据依赖的段可重叠）②跨步流水线（step N 的 g_bwd 与 step N+1 的 g_fwd 重叠，需权重 barrier，v1 步内串行/v2 跨步）③Python 调度下沉。

## 4. Python 逐算子剩余段（T5 根因清单，R-T2 设计输入）

| # | 剩余段 | 现耗时 | 处理方向（R-T2 裁决） |
|---|---|---|---|
| 1 | tape.backward Python 逆序调度循环 | ~1.5s/步 | **下沉 Zig**（架构级，本专项主线）——图执行器接管 G 链 backward |
| 2 | 链式录制固定开销（_resolve_input/_alloc_output/_record） | ~12ms/层 ×20-30 层 ≈0.6-0.75s/步 | 批量下沉 / GraphRunner 接管 |
| 3 | dec fwd 剩余 numpy 段（predictor/post/emb） | g_fwd 1.2-1.4s 内 | 新增图段（缺口算子回落策略） |
| 4 | AdamW（opt_g 0.35s） | 0.35s | **维持 Python**（J23 flat 慢 3× 有据，分工原则例外） |
| 5 | gb 归约（conv1d_groups bwd 梯度累积） | B1 段内 | 段末下载 Python 归约或引擎补通用归约（T2 裁决） |
| 6 | 缺口算子（sigmoid/tanh/mul_const/shape） | 各回落点 | 段边界回落 Python（f64 精确），不新增 shader（v1） |

## 5. 约束与纪律（延续）

- 内存/磁盘：预检（>4GB/>10GB）、产物≤1GB、用完即删、监控自动停、禁多训练进程。
- 回退：GPU 近似→GPU 降级→CPU 兜底，每次记 _diag/fallback_log.md；RVC_TRAIN_GRAPH=0 全链 Python 零回归（现状保留）。
- 分工：大矩阵/卷积/attention/优化器更新 GPU；数据加载/IO/索引 CPU。AdamW 例外有据。
- 精度：段内 f32，段边界回落 f64；maxdiff ≤2 f16 ULP 先例；FIXED_SEED 双跑确定性。
- 不重写已有 kernel/图执行器（graph.zig/engine op 全部保留，仅叠加异步驱动）。

## 6. R-T0 验收对照

| 验收项 | 判定 | 证据 |
|---|---|---|
| 现有图执行器覆盖段确认 | ✅ | §2.3 五类图 + 开关表 |
| 异步设施现状确认 | ✅ | §2.2 batchCommitAsync/MAX_INFLIGHT=4/wait 就绪；**§3 未启用** |
| Python 逐算子剩余段确认 | ✅ | §4 六项清单（T5 根因） |
| 不重写约束保持 | ✅ | §5（全部保留，叠加异步） |

## 7. 移交 R-T0.5 / R-T1

- R-T0.5 资源基线：8G 内存/10G 分页/8G 显存约束跑当前训练（9.75s 配置），测峰值驻留/显存/可用内存（现状 ~5.2GB+ 驻留，8G 是否触顶待实测）。
- R-T1 重叠度基线：10 步 GPU busy/CPU 活跃/重叠/双空闲（当前同步驱动下量化空闲窗口）。