# 性能基准重跑（2026-09-25）——旧文档 v1 vs 当前

> 依据：《docs/RVC-Vulkan-性能基线-v1.md》（收口 2026-09-21，A-G 全套）。
> 目的：用户拿旧基准全套重跑，对比"优化前后"，供咨询专家。
> 环境：本轮**高性能模式 4001MHz**（旧文档在省电 2600MHz，对比取其"正常频率推算"列）；
> AMD Radeon Pro VII（Vega20/GCN，16GB HBM2）；当前 HEAD=0d04228（D2/D5/D5b/D6/T3.2/T14/T15a/T16/T17/T18/T19/P15b 全优化链）；ReleaseFast DLL。
> 素材：chi01 系列（旧）；_measure/_t60.wav、_t150.wav、校验/输入原音频.wav（178s）实测。

## 一、核心项对比（旧正常频率推算 vs 新实测高性能）

### A1/B2 12s pm（f0G48k，index_rate=0）
| 指标 | 旧（2026-09-21） | 新（2026-09-25） | 变化 |
|---|---|---|---|
| wall 端到端 | 14.6s（正常频率推算） | **2.13/2.67/1.78s**（3 轮热稳定） | **~6.8x 提速** |
| GPU busy | 1.18s | ~1.1s（924/1185/898ms） | GPU 真算量不变 |
| 搬运 up | 2.66GB / 212次 | **37.6MB / 50次** | **-70x** |
| 搬运 dn | 1.64GB / 133次 | **18.4MB / 28次** | **-90x / -97%** |

**结论**：GPU 真算量没变化（busy 1.18→1.1s），**全部提速来自搬运消除 + CPU 回退消除**——
D2（GRID 2^31 消除超限分段，旧文档 B 系列 33GB 级回退的根因）+ T14（conv_t1d TILE）+
T16（transpose enc 全 GPU）+ T19（输出池）。12s 块现在走 resident 全 GPU 路径，级间零 numpy 往返。

### C1 12s pm cProfile（新，当前构成）
- `wait`（引擎同步/fence）：5.0s/64 次（cProfile 展开下 GPU busy 以 wait 计，真实墙钟~2s）
- hubert encode_batch：4.8s（同理由展开）
- `f0_autocorrelation`（pm 自相关，CPU numpy）：**2.36s** ← 当前 12s pm 最主要的真实 CPU 段
- `_alloc_output` 池分配：500次 2.27s（池命中后固定开销，非全量分配）

**旧文档当时 C1**：download/upload/einsum/pad/mem_alloc 等搬运+回退占 50%+ →
**现在**：搬运/回退消失，剩余可挖 = pm f0 自相关（CPU）2.36s + _alloc_output 池开销 2.27s。

### D1 rmvpe 60s 档
- 新：60s rmvpe f0 段 ~2.6-3.4s（diag_p15_profile）；BiGRU 已单 kernel GPU（T18，2.14x）
- 旧：rmvpe 10s f0 8.58s（BLAS 默认线程）→ 现 **BiGRU 2.14x + UNet convT GPU 插零（P15b）**，mel/UNet 构成见 diag_p15（mel 0.15s / unet_enc 0.37s / unet_dec 1.26s / cnn_fc 0.8s / bgru 0.66s，60s 档）

### G1 gan1 端到端（rmvpe，index_rate=0.75，60s 素材）
- 新：**wall 26.1s**（rmvpe + 检索 + dec 全链，60s 档）；up 539-1588MB / dn 411MB
- 旧：gan1 6s pm 4.88-5.28s / rmvpe 9.80-10.03s（无法直接比，素材时长不同；60s 外推旧 ~40-80s）

### G2 150s（补跑两轮：23:05 负载污染 + 23:40 干净窗口 CPU Load 17%，以干净为准）
测 f0G48k + index_rate=0（与旧文档 G2 同口径）；rerun_core.py 150s_pm / 150s_rmvpe 各 2 轮（r0 含初始化上传影响，r1 为稳定口径）：

| 场景 | wall（干净窗口，23:40） | GPU busy | 旧正常频率 | 提速 |
|---|---|---|---|---|
| **150s pm** | r0 19.47s / r1 **17.42s** | 9.74s | **131.6s** | **~7.6x** |
| **150s rmvpe** | r0 **24.84s** / r1 34.56s | 11.70s | **257.3s** | **~8-10x** |

- 对照（污染口径 23:05，仅留档）：pm wall 35.7/59.7s、rmvpe 43.9/35.8s——桌面负载（47-90%）使 wall 放大 2-3.5x，GPU busy 亦受降频/抢占放大（pm 13.1→9.7s、rmvpe 16.4→11.7s 干净后回落）→ **证明干净窗口测量的必要性，G2 以 23:40 数据为准**。
- 搬运（150s，r1 稳定口径）：pm **up 408MB(200次) / dn 192MB(108次)**；rmvpe **up 1329MB(310次) / dn 1021MB(181次)**（rmvpe 的 UNet/mel 数据流天然比 pm 重）。
- 旧文档对照：150s pm 131.6s / 150s rmvpe 257.3s 均为"正常频率 2600MHz"推算口径；本轮 4001MHz。**旧搬运未单独记录**（当时 150s 依赖逐级回退，搬运以 12s 的 2.66GB/1.64GB 为锚，同结构放大）。
- 门禁 150s pm ≤60s / 150s rmvpe ≤100s：干净口径 **17.4s / 24.8-34.6s，大幅达标**。

### E. kernel / 硬件类（旧文档 E1-E3，本轮无改动——性能链未触碰 kernel 选型）
- **E1 FP16（已否决，驱动限制非硬件）**：matmul_f16 实测 1.05-1.2x < 1.3x 门槛；**Windows AMD 专有驱动 25.8.1 未暴露 VK_VALVE_shader_mixed_float_dot_product**（vulkaninfo 实测），无法手动触发 Vega20 的 v_dot2_f32_f16 打包指令（llama.cpp 的 ~2x 是 Linux RADV 专属）；标量 FP16 仅 1.1x。Vega20 FP16 峰值 26TF 在当前 Windows 驱动下无法兑现。
- **E2 tile/occupancy 微基准（旧实测，GPU 执行时间不受省电影响）**：
  | 形状 | t16 | t32 | t64 | 最优 |
  |---|---|---|---|---|
  | matmul [1024,768]x[768,768]（hubert attn） | 66.7ms | 122.9ms | 71.0ms | **16** |
  | matmul [320,768]x[768,192]（enc_p emb） | 52.3ms | 29.9ms | 13.6ms | **64** |
  | matmul [1024,768]x[768,3072]（ffn wi） | 85.4ms | 68.6ms | 69.5ms | 32 |
  | conv1d [1,192,7200]x[192,192,3]（dec ResBlock） | 38.9ms | 35.5ms | 35.9ms | 32 |
  - 现有 pickTile/pickConvTile 启发式（小→16，中→32，大→64）与实测一致；**T14 conv_t1d TILE 化后 dec 转置卷积利用率 4-7%→20-25%**（本轮新成果）。
- **E3 功耗/温度/降频（未测，需外部工具）**：本机无法从引擎读温度传感器；旧文档观察到热降频现象（150s 长任务 wall 逐轮恶化），本轮基准在 4001MHz 高性能模式，GPU busy 口径不受影响。

### F. 调度 / 并行类（旧文档 F1-F2，本轮无改动）
- **F1 多队列/并行（已否决）**：RVC_BATCH_PARALLEL=2/4 实测 GPU busy 完全不变（引擎 mutex 串行化提交，块数 2 无并行收益），端到端无增益甚至更慢；默认关正确。多队列/真 overlap 需引擎级改造。
- **F2 barrier 成本**：timestamp 实测 12s pm 总 GPU busy 1.18s / 86 submits / ~500 dispatches → 平均每 dispatch GPU 执行 ~2.4ms（含 barrier 间隙）；依赖跟踪后 hubert 段 2.1x（258236d）。**本轮 H1 复核证实 hubert enc 残余 ~0.95s/60s = 480×dispatch 固定成本（当前环境 ~7.1ms/次 = 引擎 docstring 记录的 ~7ms 全局 barrier）**——这就是 F 类下一步的唯一真降本方向（dispatch 无 barrier 组 / fused 批量算子）。

## 二、给专家的摘要（一页）

### 提速途径（12s pm：14.6s → ~2.1s，~7x）
1. **GRID 上限 16.78M→2^31**（利用 Vega20 驱动实测 maxComputeWorkGroupCount=2^32-1）：
   消除 dec 超限逐级回退——旧文档"33GB 级级间 numpy 往返"的根因直接消失，12s 搬运
   2.66GB→37.6MB（-70x）。**这是最大单项**。
2. **conv_t1d TILE 化**（matmul.comp 同款 shared memory 特化）：
   转置卷积 FLOPs 利用率 4-7%→20-25%（dec GPU 执行 -34.7%）。
3. **enc TextEncoder 全 GPU 流转**（transpose kernel + GPU LN + banded 注意力）：
   消除每层 5 次 numpy() 下载（enc 层内 60→0）。
4. **BiGRU 单 kernel GPU**（步间 barrier 0.10us/帧实测）：
   f0 提取 2.14x，mel=1.0 听感零差异。
5. **输出池/内存池化 + CPU/GPU 软件流水**：
   mem_alloc -53%~-46%、dec 下载延迟隐藏到 fence wait 之内。

### 剩余瓶颈（178s ≈20.8s，RTF ~0.117）
- **dec GPU 执行 ~6.5s**：conv_t1d/conv1d 已 TILE 至 ~20-30% 峰值；**FP16 在 Windows
  AMD 25.8.1 驱动下不可用**（未暴露 VK_VALVE_shader_mixed_float_dot_product，无法触发
  v_dot2_f32_f16 —— llama.cpp 的 ~2x 是 Linux RADV 专属）。Vega20 FP16 峰值 26TF 无法兑现。
- **f0 unet_dec ~1.3s/60s**：convT 已 GPU 插零（P15b），剩余 BR 段上传/下载固定开销。
- **pm f0 自相关 2.36s/12s**（纯 CPU numpy，pm 模式特有）。
- 15s 目标（RTF 0.084）当前不可达：需 dec GPU ~6.5s 再压（FP16 驱动限制）+ f0 再减；
  **17-19s 有机会**（P15c 攻坚中；dec CPU 提交 1.5s + f0 BR 段 0.9s + hubert encoder 0.9s）。

### 给专家的关键问题建议
1. Vega20/GCN 在 **Windows AMD 专有驱动**下 FP16 打包是否真的完全无法触发？
   （v_dot2_f32_f16 需要 VK_VALVE_shader_mixed_float_dot_product，Windows 未暴露；
   是否能用 AMD APP SDK / 扩展替代？）
2. dec conv1d/conv_t1d tile 化后每点成本仍偏高（~1-8ns/pt，20-30% 峰值）——
   GCN 的 shared memory 银行冲突 / occupancy / L2 命中是否有更好配置？
3. pm f0 自相关（CPU numpy 2.36s/12s）GPU 化（FFT 自相关）是否值得（引擎已 18 个 op）？
4. **（H1/H1b 复核勘误后）hubert encoder 段真实构成 = GPU 计算 0.56s + CPU 调度/提交往返 ~0.3s（60s 档，干净窗口实测）**——引擎已有 P1-9 依赖跟踪 barrier（真 barrier 从 O(dispatches) 降到 ~12 个/批）+ `MAX_INFLIGHT=4` async 提交设施（`endAndSubmitAsync`/`batchWait` 已实现），提交往返已压到 ~4ms 可忽略；剩余 ~0.3s 为 CPU 侧录制/调度开销。**问题：这 ~0.3s/60s（178s 档 <0.75s）的 CPU 调度开销在 GCN/Windows 上是否还有低风险压缩空间？还是 15s 目标的关键路径应完全聚焦 dec GPU 执行（FP16）与 f0 段？**（H1 原"480×7ms 固定成本"表述勘误见 _diag/H1_HUBERT_FINDINGS.md §9）

## 三、待补/未测
- ~~G2 150s pm/rmvpe 全档~~ **已补跑（2026-09-25 23:05-23:10，见上文 G2 节）**；墙钟受负载污染以 GPU busy + 干净窗口复测为准
- B4 显存峰值（需 typeperf 或驱动工具，标记外部工具）
- E1 FP16、E2 occupancy 微基准（详见 diag_perf_178.md §14-19 已做真形状标定）

## 四、复现
```
python -u _measure/rerun_core.py 12s      # A1/B2 12s pm（~10s）
python -u _measure/rerun_core.py cprof    # C1 cProfile（~20s）
python -u _measure/rerun_core.py d1       # D1 rmvpe（~35s）
python -u _measure/rerun_core.py gan1_12  # G1 gan1（~60s）
python -u _measure/rerun_core.py 150s_pm  # G2 150s pm（~2 轮，负载干净时跑）
python -u _measure/rerun_core.py 150s_rmvpe  # G2 150s rmvpe（~2 轮，负载干净时跑）
```
注：G2 数据（2026-09-25 23:05-23:10 补跑）见上文 G2 节；当前桌面负载重（~47-90%），wall 受污染、GPU busy 干净，复测请选空闲窗口。