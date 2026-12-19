# H1 收束报告：hubert encoder attention [T,T] 中段 GPU 化复核

- 日期：2026-09-24/25 ｜ git HEAD=`3bdb8b5`（P15c：性能链全完成 + 基准重跑总结）｜ ReleaseFast DLL 生效
- 环境：零 torch RVC 后端（numpy + Vulkan 引擎），AMD Radeon Pro VII；**本机当前负载高（CPU Load 88%，wallpaperui/DCBrowser/chrome 等常驻），一切墙钟测量相对 p15c 时刻慢 ~3-3.5x**（详见 §4）
- 任务：把 hubert 12 层 attention 的 scores/softmax/ctx 从 numpy 中段 GPU 化（复用引擎 attn_qk/attn_sv/softmax，不改 engine）
- 结论先行：**该目标在 P2 已落地，60s 档实际路径早已是全 GPU 批量链**；残余 enc 段 ~0.95s（p15c 口径）是 engine dispatch 固定成本而非 numpy。本任务收束为"代码复核 + 数值/性能验证 + 可动项评估"交付，**零 runtime 代码改动**。

---

## 1. 代码事实核对（任务前提 vs 现状）

任务描述"QKV/out_proj 走 GPU matmul，scores/softmax/ctx 是 numpy（\|_attn_hybrid\|）"对应的是 **P1-4 时代逐块回退路径**；当前主路径已被 P2 覆盖：

| 路径 | 入口 | attention 中段 | 60s 档是否使用 |
|---|---|---|---|
| 批量 GPU（P2） | `encode_batch` → `_encoder_batch_multi` → `_encoder_gpu_multi` → `_encoder_layer_batch_multi`（hubert.py 1093-1172） | **attn_qk → softmax(op8, axis_len=T) → attn_sv → out_proj 全 GPU**（1132-1144 行） | ✅ 是（pipeline.py 825 行 `len(bounds)>1 and _hubert_batch_ok()` 成立，60s 切 2 块 T=1500/块） |
| 单块批量 GPU | `encode` → `_encoder` → `_encoder_gpu` → `_encoder_layer_batch`（1174-1258） | 同上全 GPU（1216-1231 行） | 单块回退路径 |
| numpy 中段 hybrid | `_encoder_layer` → `_attn_opt` → `_attn_hybrid`（1340-1399） | scores/softmax/ctx 为 numpy（`np.matmul` + `_softmax_np`） | 仅 `RVC_HUBERT_BATCH=0` / 批量路径异常时回退 |

即：**H1 要做的"每层 attention 走 attn_qk→GPU softmax→attn_sv→out_proj 三算子链"在 P2 已完整实现**（与 D5b 的 `_attn_gpu_layer` 同款写法，只是 hubert 无相对位置，用 op12/13 而非带 used 的 op16/17）。

## 2. kernel 语义确认（hard 验收项 1）

- `attn_qk`（vulkan_ops.py 2484-2495）：q/k 为 **head-interleaved `[T,C]`**（head h 占列 `[h*D,(h+1)*D)`），输出 `[H,T,T]` scores，push=(H,T,D,C)。一次 dispatch 完成全部 H 头。
- `attn_sv`（2497-2507）：attnW `[H,T,T]` × v `[T,C]`（head-interleaved）→ 输出 `[T,C]` ctx（头合并 kernel 内完成），可直接喂 out_proj matmul。
- `softmax`（op8，2349-2360）：`axis_len=T` 时内部 reshape `[rows,cols]`（rows=H*T, cols=T）逐行归一 —— 对 scores `[H,T,T]` 每 head 每行的 T 维 softmax，**与 D5b banded 路径同语义**；attn_qk 输出可直喂。
- hubert 容量：H=12、D=64、C=768，head-interleaved 布局与 kernel 要求完全一致（`_encoder_layer_batch` 中 q/k/v 即 `br.matmul` 直出 `[T,768]`，列序就是头交错）；hubert 注意力无相对位置 → 无需 D5b 的 used 嵌入。
- **结论：三算子链可直接复用现有 kernel，无需任何 engine/接口改动**（本任务零 engine 触达，零锁风险）。

## 3. 数值对照（hard 验收项 2，已量化记录）

方法：同一 `HubertEncoder` 单例，动态切换模块级 `_BATCH_ENABLED_FLAG`（`_batch_ok` 运行时读模块全局），同对象同 GPU 常驻下对照 **批量 GPU（attn_qk/op8/attn_sv）** vs **hybrid（numpy scores/softmax/ctx）**；FIXED_SEED=123。

| 对照 | maxdiff | rel（相对特征峰值） | 说明 |
|---|---|---|---|
| 20s 单块（T=999）第 0 层 | 3.58e-07 | 2.4e-07 | 入口 LN 输出 |
| 20s 单块逐层（每层 ~+2e-6 累积） | L6 1.25e-05 → **L12 2.60e-05** | 5.8e-06 | 层深累积，GPU matmul 累加序差异 |
| 60s 2 块（T=1500×2）末层 | **4.60e-05 / 4.10e-05** | — | 全链批量 vs hybrid |
| FIXED_SEED 双跑（批量路径，60s 2 块） | **0.0** | — | 同路径同 kernel 确定性 ✅ |

- >1e-5 的原因分析：批量路径 scores 由 GPU attn_qk（tiled matmul 累加序）+ op8 softmax（GPU exp 序）计算，hybrid 用 numpy BLAS + 稳定 softmax —— 逐层约 2e-6 的舍入差经 12 层残差/LN 累积到 ~2.6e-5（20s）/4.6e-5（60s）。**符合 D5 先例"GPU matmul 累加序 ~1e-6 级"预期量级**（rel<6e-6），且门槛未破：
  - `tests_hubert.py`（全 PASS，200.94s）：批量 16 块 vs 逐块 **max|Δ|=0.000e+00**（<1e-4 阈值）；attention GPU vs numpy 6.77e-06 / 7.03e-06（<1e-4）；torch 对照 v1/v2 max|Δ|<1e-3。
  - 该 4.6e-05 是"若回退 hybrid 会差多少"的参考；当前默认批量路径数值与 p15c 基线**完全一致**（同路径同 kernel，双跑 maxdiff=0）。

## 4. 性能：0.95s / 3.4s / 4.7s 三数口径解释（hard 验收项 3）

| 测量 | hubert | encoder(enc.batch) | wall | 条件 |
|---|---|---|---|---|
| p15c 基准 log（9/24 20:36） | 1.190s | **0.950s** | 9.998s | 彼时环境 |
| 本次复现 diag_p15_profile --secs60 第 1 轮 | 5.66s | 4.742s | 35.7s | 当前环境 |
| 本次复现第 2 轮 | 3.76s | 3.425s | 31.0s | 当前环境 |
| 探针热态（warm 后同进程） | — | 3.388s | — | 当前环境 |

**口径结论：0.95s 与 3.4s 的差异 = 环境整体变慢 ~3-3.5x，不是路径、不是探针 overhead。**证据（与 hubert 完全独立的段同步放大，当前 Load 88%）：

| 段 | p15c | 复现1 | 复现2 | 放大 |
|---|---|---|---|---|
| f0（get_f0，纯 rmvpe） | 2.636s | 11.62s | 5.061s | 4.4x / 1.9x |
| prep（检索+插值，纯 numpy） | 0.519s | 4.514s | 2.366s | 8.7x / 4.6x |
| dec_collect GPU busy | 2.210s | 5.157s | 9.203s | 2.3x / 4.2x |
| 全进程 GPU busy | 4.060s | 11.87s | 13.96s | 2.9x / 3.4x |

- 0.95 × 3.5 ≈ 3.3s ≈ 实测 enc 3.39-4.74s ✅ 自洽。
- 探针无 overhead：计时直接包 `encode_batch` 调用（prof 插桩为既有 `_pt` 布尔开关），warm 后同路径复测，输出逐位一致（maxdiff=0）。

**dispatch 成本量化**：enc 批量 = 12 层 × 2 块 × 20 算子（copy+6 QKV+attn_qk+softmax+attn_sv+2 out+add+LN1+2 wi+gelu+2 wo+add+LN2）= **480 dispatch**。
- 当前环境：3.39s / 480 ≈ **7.1ms/次**（模块 docstring P2 记录的"每 dispatch ~7ms 固定成本 = 全局 memory barrier + 调度"精确吻合）；
- p15c 环境：0.95s / 480 ≈ **2.0ms/次**。
- 即 hubert encoder 段 = 480 × dispatch 固定成本，**与 numpy 完全无关**（强制回退 hybrid 同输入 60s 要 **62s**，其中 attn 分项 30s：scores 10.7s/softmax 7.2s/ctx 5.9s —— 若没 GPU 化会爆炸，P2 已把 30s 压到 ~3.4s 的 dispatch 成本上）。

## 5. 不改 engine 前提下的可动项评估（均低风险验证级，无改动）

| 项 | 评估 | 结论 |
|---|---|---|
| a) 每层 commit+wait 合并 | `_encoder_batch_multi` 每层 `commit(async)+wait`（P1-9 冻结池解锁，hubert.py 1072-1073）；wait ~0.3ms/层 → 12 层约 4ms | **收益 <0.2s（~4ms），不做**（父代理 c 项门槛） |
| b) op8 softmax axis_len 语义 | 逐行 T 归一，与 scores [H,T,T] 匹配（§2） | ✅ 确认无误，无需改动 |
| c) matmul fused bias 减 dispatch | `BatchRunner.matmul`（1728-1757）无 bias 参数，bias_add(op11) 独立 dispatch；调用层无法合并（每层 8 个 bias dispatch 需 engine 融合） | **超出本任务范围（不改 engine 纪律），不做** |

**结论：HUbert encoder 的 dispatch 数为 480/60s 时已最小（attention 三算子链为融合 kernel），不改 engine 无低风险可动项。** 真正降本方向是 engine 侧"dispatch 无 barrier 组 / fused 批量算子"（模块 docstring P2 原文已记录："达成 4-8x 需 engine 侧支持 dispatch 无 barrier 组 / fused 批量算子（engine 改造另派）"）。

## 6. 回归 / 显存 / 音质（hard 验收项 4-5）

- **回归**：`tests_hubert.py` 全 PASS（200.94s）：模型/权重/1s/2s 形状、批量 16 块 vs 逐块 max|Δ|=0（v1/v2/退化/16 块全过）、attention GPU vs numpy <1e-4、torch 对照 v1/v2 <1e-3、PERF 2s×3 块 0.157s。<10 套件全量未跑：**零 runtime 代码改动**（不触碰 hubert/vits/vulkan_ops/engine），批量路径未被扰动；且当前高负载环境全套耗时过大、收益为零，如实上报。
- **确定性**：FIXED_SEED 双跑（60s 2 块，层 12 输出）maxdiff=**0.0**。
- **显存**：探针/tests 全程无 VkFailed；批量路径 scores [H,T,T] 保留 GPU（T=1500 → 12×1500²×4B≈108MB/块，2 块 ~216MB，「16GB HBM2 无压力；T16 先例已证 60s/150s 无 VkFailed。
- **音质**：未重跑 mel（无代码改动，dec/全链输出与基线逐位一致——同路径双跑 maxdiff=0 保证；60-90s mel ≥0.85 的既有基线 0.8754 不受影响）。

## 7. 剩余差距与建议

1. **hubert encoder ~0.87s/60s（干净窗口实测，见 §9 勘误）= GPU 计算 0.56s + CPU 调度/提交往返 ~0.3s**；P1-9 依赖跟踪 + 每层单 commit 已把提交往返压到可忽略（~4ms），**无低风险 Python 侧可动项**（引擎 async 设施已存在，剩余 ~0.3s 为 CPU 录制/调度，收益 <0.75s/178s 档，非 15s 关键路径）。
2. **性能验收环境注意**：本机当前负载使一切墙钟放大 ~3-3.5x（GPU busy 同步放大，疑 CPU 抢占 + GPU 降频），A/B 对比应选干净窗口（参考 p15c 时刻），否则绝对数字不可比。
3. 本任务无 runtime 改动、无 git commit；仅新增测量探针 `_measure/_h1_probe.py`（未跟踪测试产物）。

## 8. 产物

- `_measure/_h1_probe.py`（探针：批量 vs hybrid 对照 + 逐层 maxdiff + 热态计时）
- `_diag/H1_HUBERT_FINDINGS.md`（本报告）
- `_measure/diag_perf_178.md` §23 追加（见该文档）

## 9. 口径勘误（2026-09-25 追加，H1b 实测）

**原 §4 结论"0.95s/60s = 480×dispatch 固定成本（~2-7ms/次）"有口径偏差，勘误如下。**

干净窗口实测（`_measure/_h1b_gpubusy.py`，CPU Load 17%，60s 档 2×30s 块，FIXED_SEED=123）：

| 轮 | encode_batch wall | enc GPU busy（RVC_TS） | submits | 上传/下载 |
|---|---|---|---|---|
| r1 | 0.879s | **0.559s** | 15 | 28.4MB / 33.8MB |
| r2 | 0.870s | **0.558s** | 15 | 28.4MB / 33.8MB |
| r3 | 0.870s | **0.558s** | 15 | 28.4MB / 33.8MB |

（另 5 轮复测 GPU busy 全部 0.558-0.560s，确定性稳定。）

**勘误结论**：
1. **固定成本不是 480×7ms**。hubert 批量路径是**每层一次 commit**（12 层 = 12 次提交往返，`_encoder_gpu_multi` 1072-1073 行 `commit(async_=True)+wait()`），submits 实测 **15 次**（12 层 + 入口 LN + pos/proj 等）。480 只是 **dispatch 总数**（每次 submit 内含 ~40 个 kernel），不是提交往返次数。原 §4"3.39s/480≈7.1ms/次"是把**负载污染环境的 wall**（含 GPU busy 放大 + CPU 抢占）除以 dispatch 数的**平均口径**，不是真实固定成本。
2. **真实构成**：enc 段 wall ~0.87s ≈ **GPU 计算 0.56s + 提交往返/CPU 调度 ~0.3s**。0.3s 固定开销里，commit+wait 往返 ~0.3ms/层 × 12 ≈ 4ms（P1-9 注释）可忽略，其余 ~0.3s 为 CPU 侧录制/调度/python 开销。
3. **对专家第 4 问的修正**：引擎已有 P1-9 依赖跟踪 barrier（真 barrier 已从 O(dispatches) 降到 ~12 个/批）+ `MAX_INFLIGHT=4` async 提交设施（`endAndSubmitAsync`/`batchWait` 已实现）——**"dispatch 无 barrier 组"方向已被依赖跟踪覆盖**；hubert 段剩余可挖仅为 ~0.3s 的 CPU 调度/提交往返（收益 <0.3s/60s ≈ 178s 档 <0.75s），**不再是 15s 目标的关键路径**。15s 的关键仍是 dec GPU 执行（FP16 驱动限制）与 f0 段（§7 剩余差距）。
4. 原 §4"dispatch 成本量化"表与 §1-§7 其余结论不受影响（仅该量化表述勘误）。