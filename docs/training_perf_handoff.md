# 训练线性能优化交接文档（RVC Vulkan 自研链）

> # 🔴 本文件已作废，不要按它做事
>
> **作废日期：2026-11-07**。本文正文全部是 2026-10-05 的状态，**至少 4 条结论已被后来的实测推翻**：
>
> | 本文说法 | 2026-11-07 实测 | 正确来源 |
> |---|---|---|
> | 「AdamW 多线程持平，不落地」 | **-4.4%（4.421→4.226），已默认开启** | `docs/11` K-89 |
> | 「C2b-3 无收益，不落地」 | -1.9%，边际，不默认开（方向对但数字不同） | `docs/14` §3 |
> | 「根因=Python 串行主循环，GPU 空闲 89%」 | 部分成立但**不是全部**：还有提交税与 kernel 效率两层 | `docs/14` §2 |
> | 「`RVC_TRAIN_BR_BWD_FULLGPU` 勿重测 +1.42%」 | 结论仍成立 | — |
>
> **当前权威**：`docs/14-训练性能架构瓶颈与优化路线.md`（架构结论 + 路线）、
> `_diag/STATUS_2026-11-07.md`（数据快照）、`docs/09` §0（状态）。
>
> 本文仅作为「2026-10 那次尝试的完整清单」保留，用于避免重复踩坑。**引用任何数字前先核对 `docs/14`。**

---

> ⚠️ **2026-10-05 更新（P0 实测 + 方向转折）**：本文 §6 的 P0（C2b-3 默认开 / AdamW 多线程）**已实测无收益**（C2b-3 loss 位级一致但 wall 反慢 ~0.1s；AdamW 多线程持平），均**不落地**。根因锁定为：**g_bwd 中大量反向算子仍是 CPU numpy（GPU 空闲 89% 的根因）**，而非「提交太碎」。`RVC_TRAIN_BR_BWD_FULLGPU`（§6 P1-3）亦勿重测（已判负 +1.42%）。
> **详见 `_diag/a26at_p0_interrupt_and_gpu_direction.md`**（中断记录 + GPU 化 g_bwd 方向 + 决策点 + 证据索引）。
>
> 🔴 **2026-10-05 二次更新（根因已钉死）**：所有 micro 优化（8 项）实测无效。真瓶颈 = **Python 串行主循环**（GPU 仅 9% 忙）。已补 4 个反向 kernel 作资产。
> ⚠️ 原文指向的 `docs/TRAINING_PERF_HANDOFF_NEXT.md` 已于 2026-11-07 归档到
> `_archive/2026-11-07-cleanup/docs-stale/`（同为过期交接，勿按它做事）。

**日期**：2026-10-05
**性质**：交接给下一个优化 AI 的"已知状态清单 + 剩余缺口 + 未涉猎方向"
**范围**：仅 `runtime/train/train.py` + `runtime/models/vits_train.py` + `runtime/graph_runner.py` + `runtime/vulkan_ops.py` 所构成的训练墙钟
**参照**：历史诊断文档见 `_diag/a24*.md` / `a25*.md` / `a26*.md` / `_diag/PROGRESS.md`

---

## 0. 一句话现状

**推理线（`runtime/pipeline.py`）已经过 T1.3/T2.x 系列优化；训练线在同一台 AMD Radeon Pro VII（Vega20 / 16GB HBM2 / Vulkan）上 1000 步级跑动没问题，但墙钟仍 ~6.5-9.4s/步，最优化预算被判为"上限 ~1.17×"，`≤3s` 目标不可达。**

→ **优化机会仍然存在，但需要接受"结构性瓶颈在 CPU 编排 + Python 层 per-op 簿记"这一现实**，把目标改写成 `wall ≤ 8.0s/步` 一档，而不是继续冲 ≤3s。

---

## 1. 训练墙钟分解（图化全开，STEP-PROF 稳态 10 样本均值）

来自 `_diag/mw_step_profile.log:1-30`（口径 A）：

| 段 | 均值 s | 占比 | 备注 |
|---|---:|---:|---|
| `g_fwd` | 1.23 | 13.2% | enc_p + enc_q + flow + dec 前向 |
| `d_step` | 2.75 | **29.2%** | 判别器（D 步 + G 步各 36 次 run） |
| `g_disc` | 0.57 | 6.1% | 生成器侧判别损失 |
| `mel` | 0.07 | 0.7% | |
| **`g_bwd`** | **4.39** | **46.8%** | **最大块** |
| `opt_g` | 0.32 | 3.4% | AdamW numpy 循环 |
| `tail` | 0.06 | 0.6% | |
| **sum** | **9.38** | 100% | |

**归并视角**：
- `g_bwd` + `d_step` + `g_disc` = **82.1%** ← 「真正的墙」
- `g_fwd` = **13.2%** ← 大部分候选的战场，也是**它们的硬上限**

4G 干净窗口（`_diag/t7_low4g_clean.txt:19`）：6.398s/步（**非干净窗口 9.429s/步** —— 差值 3.03s 是 P0 buffer 泄漏修复的既得收益）。

---

## 2. 已完成（不需重做）

### 2.1 P1 推理线相关（列在此供参考，不在训练链）
来自 `_diag/00_current_state.md`：

| commit | 变化 | 12s 音频降幅 |
|---|---|---|
| 02a2587 | enc_p attention 4×einsum→BLAS bmm | 15.5→14.3s |
| 4b4cd90 | dec 回退路径 leaky 并行内核 | 14.3→11.7s |
| 12287f4 | resblocks 上传一次（1.75GB→0.46GB） | 11.7→10.5s |
| c73658a | download 读回 HOST_CACHED+invalidate（0.4→2.0GB/s） | 10.5→7.4s |
| 56d0412 | 输出池 24/1024（命中 40→70%） | 7.4→6.5s |
| dedd8c3 | mem_alloc 池复用填零 | — |

→ **推理线已到瓶颈**：剩余 12s 搬运仍 2.92GB（PCIe 2GB/s 已到顶），下一步是"引擎 grid 分段"，属大改造，需专门会话。

### 2.2 P0 buffer 泄漏修复（已完成，**训练线的既得收益**）
- 根因：`deweight_norm` 每步新建展开数组 → `wpers_get` 按 id(w) 缓存永远 miss → 每步 +105 buffer
- 修复：`wpers_get_wn` 按 (id(v),id(g)) 缓存 + `record_conv1d` 全链透传 w_v/w_g
- 验收：1000 步 `_MT_LIVE=1081` 恒定，loss 前 10 步逐位一致
- commit：`f1cd1da` / `9b98c8f`（含修复）

### 2.3 T6b 判别器单缓冲（`RVC_TRAIN_DISC_SINGLE_BUF=1`）
- 折叠 bwd 中间槽：**−427MB 显存**，maxdiff=0
- 落点：`graph_runner.py:554, 707`
- **默认状态**：adaptive 在 4G 模式（显存 ≤4GB）注入 =1；正常模式不注入

### 2.4 T4-3 AdamW 图化（`RVC_TRAIN_GRAPH_OPT=1`）
- 把 numpy AdamW 单步更新转成 Vulkan 单图执行
- 落点：`train.py:117` 惰性构建
- **默认状态**：**off（未注入）**；只有显式设 env 才启用
- **注意**：图化后 `_ag_full_p`（覆盖判定）实际从未在生成器上生效（见 `_diag/a24i_timing_audit.md:128`），所以收益不如预期

### 2.5 T4 自适应模式（`RVC_TRAIN_ADAPTIVE=1` 默认开）
- 检测显存自动选模式
- **normal 模式注入**：`GRAPH=1 / GRAPH_BWD=1 / ENCQ=1 / FLOW=1`（T7b）
- **low4g 模式注入**：`BATCH_SIZE=1 / IN_POOL=0 / OUT_NO_POOL=1`
- 落点：`runtime/train/adaptive.py:66-78`

### 2.6 T3 系列（前向 + 反向 GPU 链化）
| 开关 | 默认 | 落点 |
|---|---|---|
| `RVC_TRAIN_BR_FWD_DEC=1` | **on** | `vits_train.py:3361` |
| `RVC_TRAIN_GRAPH=1`（D fwd） | 正常模式 on | `vits_train.py:3811` |
| `RVC_TRAIN_GRAPH_BWD=1`（D bwd） | 正常模式 on | `vits_train.py:3852` |
| `RVC_TRAIN_GRAPH_ENCQ=1` | 正常模式 on | `vits_train.py:2085` |
| `RVC_TRAIN_GRAPH_FLOW=1` | 正常模式 on | `vits_train.py:2937` |
| `RVC_TRAIN_GRAPH_DEC=1`（dec 整链图） | **off** | `vits_train.py:3356`（重测判"收益在噪声内"） |

### 2.7 T6 多线程 AdamW（`RVC_TRAIN_ADAM_THREADS`）
- 默认 **0**（单线程），设 ≥2 启用多线程 AdamW
- 落点：`train.py:96`

---

## 3. 半途停 / 被证伪（**不要再当宝**）

### 3.1 C1 · bp 批量（`RVC_TRAIN_BR_BWD_FULLGPU=1`）— 声称 -4.2% 但**未复现**
- **状态**：**实现完整，env 默认 0**
- **历史声称**：commit `c088250` 说 wall −4.2%/步（`_diag/train_batchrunner_bwd.md:113-133`）
- **反驳证据**：`_diag/a26ayb_fullgpu_30step_verdict.md` —— 30 步 A/B 双跑：
  - 全 30 步均值：**14.670 vs 14.878s（+1.42% 更慢）**
  - 丢前 3 步：**+2.20% 更慢**
  - **loss 逐位一致**（数值正确，只是没收益）
- **结论**：**不要启用**。任何"照搬 −4.2%"的推演都是高估。

### 3.2 C2a · 幂等/空 commit 跳过同步 wait — **归因错误，被证伪**
- **原假设**（`_diag/a26an_m4_findings.md`）：5578.8ms wait 中 99.7% 来自幂等/空 commit
- **证伪**（`_diag/a26ao_c2a_skip.md`）：
  - Python 侧 `vulkan_ops.py:3534` 有幂等短路，任何 DLL 调用之前 return
  - 幂等 commit 自身**不产生** wait
  - 464.9ms/步 是 36 次真提交的 GPU 追赶时间，**不可省**
- **结论**：**关闭此方向**

### 3.3 C2b · 上传异步化 — **有真收益但未落地**
- **状态**：**设计完成，env 已实现（`RVC_C2B3_ON=1`），默认 0**
- **实测**（`_diag/a26as_c2b_upload.md`）：
  - `up_async` = 432 次 `set_input` 里的 `vkWaitForFences` 阻塞，均摊 **5.42ms/次 × 36 次/步 = 195ms/步 ≈ wall 的 23.6%**
  - 属于"上传自己 submit 的固定开销"，**真实可省**
- **落点**：
  - `graph_runner.py:247`（`RVC_C2B3_ON` 门控）
  - `graph_runner.py:487`（`set_input_batch` 实现）
- **预期收益**：保守 0.15s/步，乐观 0.19s/步
- **建议**：**这是目前最"接近现成"的方向** —— 只需把 `RVC_C2B3_ON` 默认打开（或经 adaptive 注入），并做 10 步灰度 maxdiff=0 验证。

### 3.4 I5 · dec 图化（`RVC_TRAIN_GRAPH_DEC=1`）— 已测：收益在噪声内
- **状态**：**实现完整，env 默认 0**
- **实测**（`_diag/a26w_decc_retest.md`）：A/B/C 三组：
  - `ratio_AB = 0.9526`（灰带）
  - `ratio_CB = 0.9977`
  - loss 位级一致
- **结论**：收益真实但太小 → **默认保持关**

### 3.5 I7-c · g_bwd 整链图化 — **架构级数月工程，判负**
- **判据**（`_diag/a24o_gbwd_capture.md:213-217`）：`layer_norm / softmax / gelu / sigmoid / tanh / slice` 的 **bwd 全部未引擎化**
- 若整链图化，需补 6 个后向 kernel + 段边界重构
- 环境实测：**CPU 固有编排是瓶颈，GPU 空闲 89%**
- **结论**：**约束内不可达，如实记录**。若 GPU 换成新架构或 CPU 大幅提速，可重新考虑

---

## 4. 从未尝试 / 未被文档提及的方向

以下方向**在 `_diag/` 与 `_hist_models.txt` 里 grep 不到**，是当前缺口：

### 4.1 AdamW 迭代的 SIMD / 汇编化
- 现状：`runtime/train/train.py` 的 `AdamW._adam_update` 是**纯 Python 循环 + numpy ufunc**
- 未尝试：用 `numpy` 的 `np.ufunc.reduce` 一次覆盖全部参数 / 手写 SIMD / 用 `numexpr`
- 收益空间：`opt_g` 3.4%（~0.32s/步）；即便优化到 0 也只省 0.3s/步

### 4.2 `g_bwd` 中"非图化"段的 Python 编排削减
- `a24o_gbwd_capture.md` 逐层普查已做，但**没有系统性地把"tape 逆序循环"这段 Python 调度下沉**（比如用 Cython / ctypes 循环 / 预生成闭包表）
- 现状：**每层 ~25ms × 20-30 层的 Python 调度固定开销**（`_diag/a26ao` 有引）
- **未尝试的机制**：把 `tape.backward` 的逆序循环编译成一个静态调度表（每层一个 opcode 索引），减少 Python 函数调用
- 收益空间：**这是 `g_bwd` 4.39s 中"剩下的 3.2-3.5s"**——不在现有候选列表里

### 4.3 判别器前向/反向"段拆分预编译"
- `d_step` 的 36 次 `run`（`graph_runner.py:165` `bwd_run`）中，**每次都是一次完整的 `batchBegin → N×batchAddOp → batchCommit`**
- 未尝试：把 36 次合并成 1 次大 commit / 用 "graph.run_many" 类似接口
- 注意：这一方向与 C2b-3 `set_input_batch` 有重叠，需要明确边界

### 4.4 `_FullSample` 的 spec/mel 预计算——可考虑缓存到磁盘
- 现状：`train.py:343` `_FullSample.__init__` 每次 train_main 开始时对每个样本重算 `spectrogram_torch` + `mel_spectrogram_torch`
- 对 361 样本每个重算，本机耗时**未定量**
- 未尝试：把 spec/mel 缓存到 `<exp>/cache_spec.npz`（配合 `npy` 样本文件）
- **收益仅限于启动时间，不影响稳态 s/步**

### 4.5 F0 / pitch 的 dtype 转换
- 现状：`pitch = np.asarray(self.f0).astype(np.int64)`（`train.py:372`）；pitchf 用 f32
- 未尝试：pitch 用 int32（int64 → int32 可省内存带宽 2×）
- 收益空间：小（P=368，不构成墙）

### 4.6 `_cat_batch` 的 `np.stack` 拷贝
- 现状：`train.py:615-621` 用 `np.stack([...])` 每次重新分配 + 拷贝
- 未尝试：预分配 batch buffer，用 `np.copyto` 就地填充
- 收益空间：小（每步一次，~几 ms）

### 4.7 RVC_TRAIN_TAPE_F32 的默认策略
- 现状：**默认 `=1`**（f32 tape）
- 未尝试：是否在部分 op 上用 f16 加速（f16 的 bandwith 是 f32 的一半）
- 风险：数值可能不稳

### 4.8 WebUI 层——训练启动的 shell 开销
- 现状：`webui.py:1283` 用 subprocess + string cmd 启动
- 未尝试：改用 `multiprocessing.Process` 直接调用 `train_main`，省 Python 解释器重启动开销
- **仅影响启动，不影响稳态**

---

## 5. 关键 env 一览（当前默认状态）

从 `runtime/train/adaptive.py` + `train.py` + `vits_train.py` + `graph_runner.py` grep 汇总：

| env | 默认 | 效果 | 落点 |
|---|---|---|---|
| `RVC_ADAPTIVE` | **1** | 自动模式（检测显存） | adaptive.py:29-31 |
| `RVC_ADAPTIVE_MODE` | 空 | `normal` 或 `low4g` 强制 | adaptive.py:32 |
| `RVC_ADAPTIVE_GB` | 空 | 显式覆盖检测值 | adaptive.py:278 |
| `RVC_TRAIN_BATCH_SIZE` | 3（4G 模式 1） | 采样 batch | train.py:938 |
| `RVC_TRAIN_IN_POOL` | 空（4G 模式 0） | 输入池 | adaptive.py:68 |
| `RVC_OUT_NO_POOL` | 空（4G 模式 1） | 输出池关闭 | adaptive.py:69 |
| `RVC_TRAIN_GRAPH` | 正常 1 / 4G 0 | D fwd 图化 | adaptive.py:74 |
| `RVC_TRAIN_GRAPH_BWD` | 正常 1 / 4G 0 | D bwd 图化 | adaptive.py:75 |
| `RVC_TRAIN_GRAPH_ENCQ` | 正常 1 / 4G 0 | enc_q 图化 | adaptive.py:76 |
| `RVC_TRAIN_GRAPH_FLOW` | 正常 1 / 4G 0 | flow 图化 | adaptive.py:77 |
| `RVC_TRAIN_GRAPH_DEC` | **0** | dec 整链图（收益噪声内） | vits_train.py:3356 |
| `RVC_TRAIN_BR_FWD_DEC` | **1** | dec 段式 GPU | vits_train.py:3361 |
| `RVC_TRAIN_BR_BWD_FULLGPU` | **0** | bp 批量（未复现收益） | vits_train.py:244 |
| `RVC_TRAIN_GRAPH_ASYNC` | **0** | bwd 异步（C1 相关） | graph_runner.py:172 |
| `RVC_TRAIN_BWD_ASYNC` | **0** | 链式 async | vits_train.py:1479 |
| `RVC_C2B3_ON` | **0** | set_input_batch 合并 | graph_runner.py:247 |
| `RVC_TRAIN_SKIP_FM_ZEROS` | **1**（2026-10-28 起） | 跳过 FM 零上传 | graph_runner.py:279 |
| `RVC_TRAIN_DISC_SINGLE_BUF` | 4G 模式 1 | D 单缓冲（−427MB） | graph_runner.py:554 |
| `RVC_TRAIN_ADAM_THREADS` | **0** | 多线程 AdamW | train.py:96 |
| `RVC_TRAIN_GRAPH_OPT` | **0** | AdamW 图化 | train.py:117 |
| `RVC_TRAIN_TAPE_F32` | **1** | tape f32（vs f64 参考） | vits_train.py:90 |
| `RVC_TRAIN_DW_F32` | **1** | deweight f32 | vits_train.py:1806 |
| `RVC_TRAIN_CONV1D_BWD_GPU` | **1** | conv1d bwd GPU 化 | vits_train.py:344 |
| `RVC_TRAIN_CONV2D_BWD_GPU` | **1** | conv2d bwd GPU 化 | vits_train.py:492 |
| `RVC_TRAIN_CONVT1D_BWD_GPU` | **1** | convT1d bwd GPU 化 | vits_train.py:832 |
| `RVC_TRAIN_CONV1D_GROUPS_BWD_GPU` | **1** | 分组 conv1d bwd | vits_train.py:392 |
| `RVC_TRAIN_STEP_PROFILE` | 空 | STEP-PROF 分段计时 | train.py:659 |
| `RVC_TRAIN_BWD_PROFILE` | 空 | bp 分桶计时 | vits_train.py:64 |
| `RVC_TRAIN_M4_PROBE` | **0** | M4 埋点（commit 分析） | train.py:711 |
| `RVC_TRAIN_KLTRACE` | 空 | KL 溯源 | train.py:47 |
| `RVC_TRAIN_GRAPH_DEC_BWD` | **0**（正常模式注入 1） | dec 反向整链图 | adaptive.py:83 / vits_train.py:4017 |
| `RVC_TRAIN_GRAPH_ENC` | **0** | enc_p 前向图，`ENC_BWD` 的**前置条件** | vits_train.py:2836 |
| `RVC_TRAIN_GRAPH_ENC_BWD` | **0** | enc_p 反向 12 步单 bp | vits_train.py:3107 |
| `RVC_TRAIN_ATTN_MATMUL` | **1** | attention matmul 路径（enc_p 图前置） | vits_train.py:2752 |
| `RVC_TRAIN_BWD_F64` | **0** | 反向 f64 变体（op45/48） | vulkan_ops.py:3305 |
| `RVC_SUBALLOC_MB` | 空 | 子分配器 chunk 大小 | engine |
| `RVC_TRAIN_M4_PROBE_FILE` | 空 | M4 埋点落盘路径 | runtime/m4_probe.py |

> ⚠️ 本表 2026-11-07 校对补齐（原表停在 10-11，缺上述 7 个开关）。
> **默认值一律以代码为准**。门控链与 A/B 配置见 `tools/bench/README.md`。
| `RVC_TRAIN_LOCK_FRAMES` | 空（取 cfg 默认 368） | 帧数锁定 T0 | train.py:926 |

---

## 6. 建议的下一步优先级

按"**收益 × 落地成本 × 风险**"排序：

**P0（立刻可做，1-2 天）**
1. **C2b-3 默认开启** —— `RVC_C2B3_ON=1` 已实现，先做 10 步灰度 `maxdiff=0` 验证；有把握后把它放进 `_NORMAL_ENV` / `_4G_ENV`
   - 预期收益：0.15-0.19s/步
   - 落点：`runtime/train/adaptive.py:66-78`

**P1（1 周内）**
2. **打开 `RVC_TRAIN_ADAM_THREADS=4`** —— 已实现，只是默认 0；数值 bit-exact（`train.py:158-168`）
   - 预期收益：把 `opt_g` 从 0.32s 降 ~50%（多核并行）
   - 注意：确认本机 `numpy` 的 GIL 释放行为

3. **C1 FULLGPU 的真实场景重测** —— 上一轮的 "+1.42%" 是在**非 graphified**配置下测的；在**正常模式（graph on, pool on）**下重测一次
   - 见 `a26ayb_fullgpu_30step_verdict.md §Configuration honesty`

**P2（1 个月级）**
4. **tape.backward Python 调度表预编译**（本文 §4.2）
   - 收益：可能撬动 `g_bwd` 剩余 3.2-3.5s 的一部分
   - 风险：高（触及自动微分核心）
   - 需要先证明"Python 逆序循环本身"确实是墙（用 `RVC_TRAIN_STEP_PROFILE` + `cProfile` 定量）

5. **`_FullSample` spec/mel 磁盘缓存**（§4.4）
   - 只影响启动时间，但对 361 样本 + 6000 步训练而言是"每次启动都要重算 361 次 FFT"
   - 收益量级：分钟级；不影响 s/步

**不推荐**
- 任何"整链图化 g_bwd"的方向（架构级数月工程，判负）
- C2a（幂等 commit）——已证伪
- 加大 C1（bp 批量）的力度——已否定

---

## 7. 相关工作目录

- 主要诊断：`_diag/PROGRESS.md`（1168 行，包含 a24-a26 系列索引）
- 加速预算核算：`_diag/a26i_accel_budget.md`（最完整的"候选收益列表"）
- M4 埋点实施：`_diag/a26ah_m4_instrument.md`（怎么读 M4 数据）
- 判负裁决：`_diag/a26ayb_fullgpu_30step_verdict.md`（C1 判负）
- C2a 证伪：`_diag/a26ao_c2a_skip.md`
- C2b 设计：`_diag/a26as_c2b_upload.md`
- 显存拆解：`_diag/mem_composition_summary.md`
- 引擎命令级重放（P1 主线，与训练链有交叉）：`_diag/a24z_engine_cmdlist.md`

---

## 8. 硬约束（勿违反）

1. **不改引擎 Zig 源码**（`engine/src/*.zig`）：所有改动限 Python 侧（`runtime/*.py`）
2. **不引入非确定性**：任何优化需通过 `maxdiff=0` 位级验证（T3-c 血案：rel 2.4e-8 在 5 步内 Δ8.9）
3. **不改 GPU 前向/反向的数学**：包括算子顺序、dtype 策略、随机种子使用
4. **不假设 wall 与 busy 是同一回事**：本机 GPU 空闲 89%，优化目标应是 wall 而不是 busy
5. **不迷信历史声称的数字**：已有 3 个"已建立事实"被推翻（`7.0s/step`、`−4.2%`、`5.42ms/upload`），任何百分比都必须重新 A/B 实测

---

**交接完成。** 下一步应把 §6 的 P0（C2b-3 默认开）先落地。
