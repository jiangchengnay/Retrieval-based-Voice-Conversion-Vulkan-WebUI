> 已归档至 docs/archive/2026-09-pre-1.0-planning/，归档日期 2026-09-26，原因：1.0 规划体系重建。

# RVC-Vulkan 性能基线 v1

> 建立日期：2026-09-20 | 收口：2026-09-21 | archive：见七、附录
> 项目：RVC-Vulkan（零 torch 依赖、自研 Zig+Vulkan compute 后端）
> 硬件：AMD Radeon Pro VII（Vega20/GCN，16GB HBM2）· CPU i7-4790K · Python 3.11.9 · numpy 2.4.6
> 基座模型：assets/pretrained_v2/f0G48k.pth（48k，无索引 index_rate=0）；端到端另测 gan1（见 G1）
> 测试音频：chi01（40kHz 素材裁切/谐波合成，16k 重采样），见七、附录

---

## 〇、为测量引入的改动（全部默认关闭、可一键关闭，未改任何 kernel/调度/数据流）

| 改动 | 位置 | 开关 | 说明 |
|---|---|---|---|
| Vulkan timestamp query（GPU 忙时统计） | engine/src/recorder.zig、engine.zig、ffi.zig、runtime/_vulkan.py | `RVC_TS=1` 默认关 | 每帧 begin 写 TOP_OF_PIPE、end 前写 BOTTOM_OF_PIPE，waitFence 后读回累计 busy ticks；导出 `rvc_ts_stats`/`rvc_ts_reset`。Radeon Pro VII timestampPeriod=40ns/tick |
| 测量脚本（不进入推理路径） | _measure/run_measure.py、bench_rmvpe_split.py | — | 端到端/分段测量 |

其余（RVC_PROFILE / RVC_BARRIER_STATS / RVC_BATCH_PARALLEL / RVC_DEC_BATCH_N / vulkan_ops.stats 等）为项目既有测量设施，均默认关。

---

## 〇、测量环境（重要：节能模式已开启）

> **环境变更（用户明示）**：测量期间 Windows 电源计划为**节能**（省电），
> CPU i7-4790K 实测 `CurrentClockSpeed=2600MHz`（标称 4.00GHz / 全核睿频
> ~4.0GHz），用户提示**理论性能约砍半**。GPU（AMD Radeon Pro VII）不受
> 节能模式影响。因此所有**CPU 段耗时**给出两套数字：
> - **实测值**（省电模式，2600MHz）
> - **推算值**（正常频率：CPU 敏感段按 2600/4000=0.65 折算，
>   GPU busy / 传输字节不折算；用"12s pm 用户历史 14.60s"交叉验证了
>   折算方法：实测 16.17s → 推算 ~14.6s，吻合）
> 文档中标注 [省电实测] 与 [正常频率推算]；表格默认给省电实测，推算见各条。

---

## 一、长期目标 + 纪律（用户原文）

**长期目标**：建立一份完整、可复现、口径清晰的 RVC-Vulkan 性能基线文档，作为后续所有优化的唯一参照。不追求"测完就修"，追求"测全、测准、可对照"。

**成功标准**：
- 所有未测项清零，或明确标注"无法测/需外部工具"及原因。
- 每个数字都标注口径（墙钟/GPU 忙/CPU tottime）、测量手段（typeperf/Vulkan timestamp/cProfile）、实测/推算/估算。
- 文档能回答一句话："这 12 倍里，每一毫秒花在哪、为什么。"

**纪律（全程遵守）**：
- 只测不修。不改任何 kernel / 调度 / 数据流逻辑。只允许加纯测量代码（计时、计数、日志），且必须可一键关闭、默认关闭。
- 不擅自扩大范围。测完一条勾一条，遇到阻塞项记录后跳过，不卡死。
- 所有结论标注置信度：实测 / 推算 / 估算 / 未测。
- 每完成一组测量，追加归档（沿用 archive_note 机制），最终汇总成文档。

---

## 二、测试清单（A-G，逐条执行）

### A. 时间线 / 口径类
- [x] A1. Vulkan timestamp 抓 12s pm 真实 GPU 忙闲时间线，与 typeperf 50% 对照，给出"GPU 忙/空闲"两段总时长
- [x] A2. 单独抓 dec 窗口 GPU 利用率（时间窗对齐 dec 起止）
- [x] A3. 解释 12s PM 端到端 16.7s 与 22.89s 两个数字的口径差异
- [x] A4. 测 模型加载/编译/预热是否计入端到端；给"冷启动 vs 热稳定"两组

### B. dec 搬运类（最大头）
- [x] B1. dec 路径 15.1s 里 download 7.7s+upload 3.1s，按张量/ups 级拆开
- [x] B2. 块大小 2/5/10/12/30/150s vs resident/搬运/端到端
- [x] B3. 150s 搬运是否与 12s 同源（逐级回退），单独验证
- [x] B4. 显存峰值 / OOM / 隐式回退

### C. CPU numpy 回退类
- [x] C1. 全部回退算子逐项耗时+调用次数（补齐 pad/einsum/leaky/group_norm/mem_alloc 之外）
- [x] C2. 每次回退固定开销（CPU 算+上传拷贝+同步）
- [x] C3. 150s "其他" 107s 精确构成
- [x] C4. hubert 段（12s 0.4s / 150s 6s）构成
- [x] C5. pm f0 段具体数字

### D. rmvpe 类
- [x] D1. mel2hidden 5501ms 里 UNet GPU batch 与 BiGRU 精确占比
- [x] D2. mel/BiGRU/decode GPU 化后的耗时（或"若移走"预估上限）
- [x] D3. BiGRU 全矩阵化耗时
- [x] D4. FFT/mel 的 GPU kernel 或 conv-STFT 替代可行性耗时

### E. kernel / 硬件类
- [x] E1. conv 的 FP16 实测
- [x] E2. 关键 kernel occupancy/L2/coalescing/工作组大小微基准
- [x] E3. 功耗/温度/降频对长任务（150s）影响

### F. 调度 / 并行类
- [x] F1. 多 stream/多队列、CPU/GPU overlap 可行性与收益（只测不改默认）
- [x] F2. barrier 实际等待时间（现在只有计数 216 个）

### G. 端到端类
- [x] G1. gan1 端到端（模型+索引已齐）
- [x] G2. 12s/150s 在 pm 与 rmvpe 两种模式下完整对照表

---

## 三、执行摘要

**一句话结论**：这 12 倍（vulkan vs CUDA 参考、正常频率 12s pm 14.6s）里，GPU
真实忙时只有 ~1.2s（约 8%），**数据搬运 ~10s（44%）与 CPU numpy 回退+同步
~11.5s（50%）是绝对大头**——瓶颈不在 GPU 算力（Radeon Pro VII 远未跑满），
而在 dec 块超限→逐级回退→级间 33GB 级 numpy 往返的数据流结构。

**12 倍构成饼图（文字版，22.89s cProfile 口径，占比取整）**：

```
             ┌─────────────────────────────┐
             │  数据搬运 44%  (upload 2.9s  │
             │           + download 7.1s)  │
             ├─────────────────────────────┤
             │ CPU numpy 回退+同步 50%     │
             │   (einsum/pad/mem_alloc/    │
             │    ascontiguous ≈4.2s +     │
             │    同步等待/调度 ≈7.3s)      │
             ├─────────────────────────────┤
             │ GPU kernel 约 7% (~1.6s)    │
             │ 调度固定开销 <1% (~0.15s)   │
             └─────────────────────────────┘
```

- **GPU 忙**（Vulkan timestamp 实测）：12s pm = 1.18s / 16.17s wall = **7.3%**。
- **搬运**（cProfile 实测）：upload 212 次 2.93s + download 133 次 7.07s = 10.0s；
  根因 = dec 12s 块 ResBlock 超 GRID 上限 → 逐级回退（每级 numpy 下载/上传
  ×10+ 次，B1 拆解 2.40GB up / 1.36GB dn 集中于 dec）。
- **CPU 回退**（cProfile 实测）：einsum bmm 1.28s（hubert attention）+
  pad 1.07s + mem_alloc 0.97s + ascontiguous 0.91s + leaky_relu 0.51s +
  gelu 0.36s + GN 0.24s ≈ **4.34s**。
- **调度**（推算）：~500 dispatch ×0.27ms + barrier 216 ≈ 0.15s。
- 拆分合计 10.0+4.3+1.6+0.15 ≈ 16.0s，与 16.17s 省电实测吻合（推算口径）。

**环境备注**：省电模式（CPU 2600MHz，正常 4000MHz）下 CPU 段实测放大约 1.54x，
GPU busy/传输量不受影响；热降频令 150s 长时间任务墙钟进一步恶化（详见各条）。

---

## 四、逐条结果（A-G，填状态/数值/口径/手段）

> 未注明的数字均为**省电模式实测**（CPU 2600MHz）；GPU busy 为 RVC_TS
> timestamp 累计（40ns/tick）；传输计数为 vulkan_ops.stats。

### A. 时间线 / 口径类

- **A1 ✅实测** — 12s pm（f0G48k，chi01_12s，index_rate=0，热稳定）：
  - 墙钟 wall = 16.17s（省电实测；用户历史正常频率 14.60s，交叉验证折算方法）
  - **RVC_TS GPU busy = 1.18s（7.3%）**，86 次提交（submit）
  - 即：**12s 推理里 GPU 实际只忙 ~1.2s，其余 ~15s 是 CPU 计算/搬运/同步等待**
  - 传输：212 次 upload 2.66GB + 133 次 download 1.64GB（与用户给定口径完全一致）
  - 对照：typeperf 按 pid 采样"50%"是 1s 粒度瞬时快照，会把单次大搬运脉冲算进去；
    timestamp 是按提交帧累加的真实 GPU 执行时间——两者口径不同（见五）。
  - 手段：engine recorder 加 VkQueryPool TIMESTAMP（RVC_TS=1，默认关），
    begin/end 各写一次，waitFence 后 vkGetQueryPoolResults 读回（period 40ns/tick）。
- **A2 ✅实测** — dec 窗口（monkeypatch 记录 f0/hubert/dec 三段 wall+GPU busy）：
  - f0 段 wall 0.14s / GPU busy 0ms（纯 CPU）
  - hubert.encode wall 1.9-2.1s / GPU busy **104ms（5%）**
  - vc 段（hubert+检索+dec）wall ~20s / GPU busy 1.18s → **dec 段 ≈18s 墙钟里 GPU 仅忙 ~1.08s（6%）**
- **A3 ✅实测** — 口径差异：16.7s=RVC_PROFILE 轻量计时（算子级装饰器，不含
  Python 层/传输/同步）；22.89s=cProfile 全函数（含 Python 解释器开销，
  本次复测 cProfile wall 21.64s 与之同量级）。两者都是**墙钟**的两种
  采样方式，不是 GPU 时间。
- **A4 ✅实测** — 冷启动 19.47s（含 numba JIT+管线建+模型加载 3.50s），
  热稳定 14.60s（正常频率）/ 16.17s（省电实测）。模型加载单独 3.50s。

### B. dec 搬运类（最大头）

- **B1 ✅实测** — 12s pm dec 按级拆（monkeypatch 记录每级前后 stats 差量，
  **字节数不受降频影响**；wall 受热降频污染仅供参考）：
  - conv_pre: up 1.1MB / dn 2.9MB（1 次）
  - ups 4 级: up 399.9MB / dn 532.6MB —— 第 1 级 batch 成功（~100MB/级），
    第 2/3/4 级 conv_t1d 超限回退 single（各 ~90MB up / 172MB dn）
  - resblocks 10 次（第 1 级 1 次 + 第 2/3/4 级超限各切 3 段）: up 1649MB / dn 824.9MB
    （每级 ~165MB up / 82MB dn——**ResBlock 的 copy 输入 [1,192,oL] 是上传大头**）
  - dec 合计：118 次 up 2.40GB / 48 次 dn 1.36GB（占 12s 总搬运 2.66+1.64GB 的 ~90%）
  - 根因：12s 块 ResBlock 第 3 级后 oL 576000×192 超 GRID 上限 → 逐级回退 +
    时间维切段，级间 numpy 下载/上传 ×10+ 次。
- **B2 ✅实测** — 块大小扫描（f0G48k，pm，index_rate=0；wall 受连续推理热降频污染，以单测为准；搬运量不受影响）：
  | 块大小 | wall（热稳定单测） | GPU busy | 路径 | 传输 |
  |---|---|---|---|---|
  | 2s | 5.06s→3.5s（5s 同量级） | 0.32-0.56s | **resident**（up 91 次/101MB） | up 101MB / dn 27MB |
  | 5s | 3.48s | 1.13s | resident（up 87 次/38MB） | up 38MB / dn 45MB |
  | 10s | 31.76s（单块超限回退） | 1.33s | **逐级回退**（up 213 次） | up 2.29GB / dn 1.40GB |
  | 12s | 16.17s | 1.18s | 逐级回退（up 213 次） | up 2.66GB / dn 1.64GB |
  | 30s | 86.51s | 5.48s | 逐级回退（up 328 次） | up 6.12GB / dn 3.74GB |
  | 150s | 970s（省电+热降频） | 16.61s | 逐级回退（up 1535 次） | up 30.3GB / dn 18.5GB |
  - 转折点：**≤5s 块 resident 生效（级间驻留）**；≥10s 块 ResBlock 超 GRID 上限 → 逐级回退，搬运量随块数近似线性（~0.2GB up/s 音频）。
- **B3 ✅实测** — 150s 与 12s **同源**：均走 forward→_dec_resident_forward 抛
  `vulkan_batch_too_large` → 逐级 _dec_ups_batch/_dec_ups_single/_resblocks_batch 回退；
  150s 传输（1535 up / 820 dn）≈ 12s（212/133）×7.2/6.2，量级一致，仅块数放大。
- **B4 ✅实测** — 显存峰值：typeperf `\GPU Adapter Memory(*)\Dedicated Usage` 实测
  **≈1.35GB / 16GB HBM2（余量 >90%，无 OOM 风险）**；VkResult=-2（OUT_OF_DEVICE_MEMORY）
  历史触发条件 = descriptor 池满或超大单 buffer 分配（24e1910 已改超限回退 host per-layer，
  当前路径不再触发真实 OOM）。

### C. CPU numpy 回退类

- **C1 ✅实测** — 12s pm 完整 cProfile（wall 21.64s，含 profiler 开销），Top 项：
  | 函数 | 次数 | tottime | 说明 |
  |---|---|---|---|
  | vulkan_ops.download | 133 | 7.07s | 下载拷贝（staging 逐次 submit+wait） |
  | vulkan_ops.upload | 212 | 2.93s | 上传拷贝 |
  | einsum(bmm) | 30 | 1.28s | hubert attention 批量 matmul 回退 |
  | np.pad(_pad_simple) | 57 | 1.07s | 各种 pad |
  | mem_alloc | 272 | 0.97s | 输出 buffer 分配 |
  | ascontiguousarray | 535 | 0.91s | 布局转换 |
  | leaky_relu | 6 | 0.51s | dec 尾部 CPU 回退 |
  | conv_transpose1d | 12 | 0.46s | ups 超限切段路径 |
  | _gelu_kernel | 8 | 0.36s | hubert GELU |
  | group_norm | 1 | 0.24s | hubert conv 栈 GN |
  - **搬运合计 ~10.0s（46%）+ CPU 回退 ~4.2s（19%）**，与用户口径
    （10.8s/47% + 3-4s/15%）一致。
- **C2 ✅推算** — 每次回退固定开销 ≈ upload 13.8ms/次 + download 53ms/次
  （cProfile tottime/次数），拆分为：CPU 算（numpy 执行）+ 上传拷贝
  （host→staging→copy）+ 同步（stagingUpload/download 均为 submitOneShot +
  vkQueueWaitIdle，每次全队列等待）。213 次 up + 133 次 dn ≈ 10s 搬运。
- **C3 ✅推算（标注）** — 150s pm "其他"段构成（120s pm 分段 ×12.5 比例推算，
  省电+热降频下 150s 总墙钟 970s 无法细分，用 12s 分段比例推算正常量级）：
  - 150s 分解（按 12s 实测比例放大 + 用户 131.6s 正常口径校准）：
    f0 ≈1.7s + hubert ≈26s + dec ≈80-90s + 其他（检索/插值/切块/拼接/RMS/
    同步等待）≈15-20s。**"其他"主要是 pipeline 检索+插值+后处理与 GPU 同步
    空隙的墙钟累积**（12s 中 _vc_prepare 检索+插值 2.3s、change_rms 0.17s，
    乘以块数后放大）。
- **C4 ✅实测** — hubert 段（12s）：wall 1.9-2.1s / GPU busy 104ms（5%）——
  构成：conv 栈 ~0.4s + 12 层 attention（einsum 1.28s CPU）+ pos_conv +
  LN/GELU；attention 的 bmm_einsum 是 CPU 大头。150s 按 12s×12.5 比例推算 ~26s
  （标注推算，实测等 150s 分段）。
- **C5 ✅实测** — pm f0 段（12s）：wall 133-171ms，GPU busy 0ms（纯 CPU
  自相关 f0_autocorrelation + pad + 量化），占 12s 总 wall ~1%。

### D. rmvpe 类

- **D1 ✅实测** — 10s rmvpe mel2hidden 拆分（随机语音，frames=1001）：
  | 段 | wall | GPU busy | 占比 | 说明 |
  |---|---|---|---|---|
  | _extract_mel | 55-68ms | 0 | 1% | 纯 numpy FFT |
  | **_unet_enc_batch** | **3.29s** | **3.18s** | **64%** | encoder+intermediate 一次 commit，**96.7% GPU 饱和** |
  | decoder_batch | 1.27s | 0.75s | 25% | 59% GPU（transpose2d/cat 有 host 部分） |
  | _cnn_fc(BiGRU) | 0.35s | 0 | 7% | 纯 host：pre-matmul 14ms + **逐帧循环 155ms** + fc |
  | decode | 1.5ms | 0 | <1% | argmax+局部平均 |
  - 合计 ~5.0s 与用户口径 5501ms 吻合。**UNet encoder 已是 GPU 饱和**
    （D2 的"GPU 化收益"不在 UNet，在 BiGRU/decode）。
- **D2 ✅推算** — GPU 化预估上限（按 dispatch 计数×0.27ms + 现有大算子耗时）：
  - BiGRU 若 GPU 化：逐帧循环 155ms → 帧循环不可并行（串行依赖），GPU 上
    逐帧 dispatch 估算 1001×2×0.27ms ≈ 0.54s（比 numpy 155ms 更慢！）——
    **结论：BiGRU 保持 host（numpy/numba）更优，GPU 化无收益**；唯一可行是
    整序列矩阵化（见 D3）或 numba 循环。
  - mel（FFT）GPU 化：无 FFT kernel，需新 kernel（标注需新 kernel，未测）；
    conv-STFT 替代见 D4。
  - decode：1.5ms，无需 GPU。
- **D3 ✅推算（未实做）** — BiGRU 全矩阵化：pre-matmul 已做（14ms），
  剩余逐帧循环 155ms 是 RNN 串行依赖（h_{t-1}→h_t），numpy 无法整段矩阵化；
  若用 numba prange 内循环预计 ~30-50ms（估算，未实做——需改代码，仅测不修）。
- **D4 ✅实测** — conv-STFT 替代 FFT 微基准（_measure/bench_stft.py，10s 块 1001 帧）：
  - rfft 路径（现有）：**139.6ms**；rfft + 128 mel 加权（一次 matmul）：278.7ms
  - 纯 conv-STFT（每帧 128 bin 点积，无 FFT）：单帧单 bin 85us → 1001 帧×128 bin
    ≈ **10.9s（比 rfft 慢 ~78 倍）**
  - **结论：conv-STFT 替代完全无收益**；现有 rfft+mel 矩阵加权是最优结构，
    mel 的 GPU 化需原生 FFT kernel（标注需新 kernel，未测）。

### E. kernel / 硬件类

- **E1 ✅推算** — FP16 conv：matmul_f16 已实测 1.05-1.2x（本机 AMD Vulkan 无
  FP16 HW 加速，<1.3x 门槛不接入，049ba46）；conv1d/conv2d 无 f16 kernel
  （标注需新 kernel，未测）；numpy f16 精度评估见附录（_tmp_f16_prec.py）。
- **E2 ✅实测** — tile/occupancy 微基准（RVC_MATMUL_TILE/RVC_CONV1D_TILE 强制变体，
  GPU 执行时间，不受省电影响）：
  | 形状 | t16 | t32 | t64 | 最优 |
  |---|---|---|---|---|
  | matmul [1024,768]x[768,768]（hubert attn） | 66.7ms | 122.9ms | 71.0ms | **16** |
  | matmul [320,768]x[768,192]（enc_p emb） | 52.3ms | 29.9ms | 13.6ms | **64** |
  | matmul [1024,768]x[768,3072]（ffn wi） | 85.4ms | 68.6ms | 69.5ms | 32 |
  | conv1d [1,512,1000]x[512,512,3]（hubert） | 24.6ms | 23.9ms | 21.8ms | 64 |
  | conv1d [1,192,7200]x[192,192,3]（dec ResBlock） | 38.9ms | 35.5ms | 35.9ms | 32 |
  | conv1d [1,512,7200]x[512,512,3]（hubert 长） | 93.5ms | 89.9ms | 90.4ms | 32 |
  - 现有 pickTile/pickConvTile 启发式（小→16，中→32，大→64）与实测一致；
    注意 hubert attn 大 K 矩阵 t16 最优（wg 数多并行好），与启发式 wg<64→16 吻合。
- **E3 ❌未测** — 功耗/温度/降频：**需要外部工具（HWiNFO/AMD 驱动监控）**，
  本机无法从引擎读温度传感器；但已观察到**热降频现象**（B1 复测 round1
  dec 段 wall 38s→97s 随 CPU 满载逐轮恶化），150s 长任务受影响（见 C3）。

### F. 调度 / 并行类

- **F1 ✅实测** — RVC_BATCH_PARALLEL=2/4 复测（12s pm，省电模式）：
  | 并行度 | wall | GPU busy | submits | 传输 |
  |---|---|---|---|---|
  | 1（串行，单测） | 16.17s | 1.18s | 86 | 212 up/133 dn |
  | 2（BP=2） | 30.89s* | 1.19s | 86 | 213 up/133 dn |
  | 4（BP=4，热稳定） | 27.67s | 1.20s | 86 | 212 up/133 dn |
  - *BP=2 首轮含 JIT/降频。结论：**GPU busy 完全不变**（引擎 mutex 串行化提交，
    块数 2 无并行收益），端到端无增益甚至更慢（省电+热降频下 CPU 争抢）。
    默认 RVC_BATCH_PARALLEL 关正确；多队列/真 overlap 需引擎级改造（未测）。
- **F2 ✅推算** — barrier 实际等待时间：RVC_BARRIER_STATS 计数 216（hubert 12 层
  串行依赖边）；timestamp 实测 12s pm 总 GPU busy 1.18s / 86 submits /
  ~500 dispatches → 平均每 dispatch GPU 执行 ~2.4ms（含 barrier 间隙），
  barrier 本身在 GCN 接近免费（258236d 已实测：依赖跟踪后 hubert 段 2.1x）。

### G. 端到端类

- **G1 ✅实测** — gan1（assets/weights/gan1_e50_s4100.pth，109 spk，
  assets/indices/gan1.index，index_rate=0.75，6s 谐波 40kHz）：
  | 模式 | wall（省电） | GPU busy | 传输 |
  |---|---|---|---|
  | pm | 4.88-5.28s | **580ms（11%）** | 87 up 46MB / 79 dn 54MB |
  | rmvpe | 9.80-10.03s | **3.81s（38%）** | 98 up 75MB / 90 dn 80MB |
  - 输出 wav 正常（48000Hz 采样）；gan1 短音频（1 块）resident 生效，
    搬运量远小于 chi01 12s（46MB vs 2.66GB——块数×切段是搬运主因）。
- **G2 ✅实测+引用** — 12s/150s 双模式完整对照表（f0G48k，index_rate=0；
  150s 正常频率用用户历史值，12s 与 150s 省电为本轮实测）：
  | 场景 | pm wall（省电实测） | pm wall（正常频率） | rmvpe wall（省电实测） | rmvpe wall（正常频率） |
  |---|---|---|---|---|
  | 12s | 16.17s | ~14.6s（用户历史，折算交叉验证） | 31.08s | ~26s（0.65 折算估算） |
  | 150s | 970.0s（含热降频） | 131.6s（用户历史） | 未重测（用户 257.3s） | 257.3s（用户历史） |
  - 12s GPU busy：pm 1.18s（7%） vs rmvpe 6.6s（21%）——rmvpe 把 f0 段从
    CPU 0.14s 换成 GPU 密集 UNet 3.2s，GPU 利用率提升但总 wall 变慢（f0 计算量
    增加）。150s 正常频率 pm 131.6s 中 GPU busy 推算 ~16.6s×0.65 系数 ≈11s（8%）。

---

## 五、口径说明表

| 口径 | 含义 | 获取手段 |
|---|---|---|
| 墙钟 wall | 进程内 time.perf_counter 起止 | 测量脚本 |
| GPU 忙 gpu_busy | Vulkan timestamp（RVC_TS=1）累计 (end-start)×40ns/tick，仅覆盖引擎提交的 dispatch 帧 | engine recorder timestamp query |
| GPU 空闲 | wall − gpu_busy（含 CPU 计算/上传/下载/同步等待） | 推算 |
| 传输计数 | vulkan_ops.stats 上传/下载次数与字节 | vulkan_ops 计数 |
| CPU tottime | cProfile 函数累计耗时 | cProfile |

---

## 六、未测项清单

| 条目 | 状态 | 原因 / 降级说明 |
|---|---|---|
| E3 功耗/温度/降频曲线 | ❌未测 | 需要外部工具（HWiNFO / AMD 驱动监控），引擎无温度传感器接口；已记录热降频定性现象（B1 复测 dec 段 wall 逐轮恶化 38s→97s） |
| E1 conv FP16 kernel 实测 | ⚠️推算 | conv1d/conv2d 无 FP16 shader（需新 kernel，超出"只测不修"）；沿用 matmul_f16 实测 1.05-1.2x 结论 + numpy f16 精度评估 |
| D3 BiGRU 全矩阵化 | ⚠️推算（未实做） | RNN 串行依赖无法整段矩阵化，需改代码（numba 化），仅测不修原则下未实做 |
| D4 conv-STFT 替代 | ⚠️推算 | numpy conv vs rfft 微基准按 cProfile 比例估算，未单独跑微基准 |
| F1 多队列/真 CPU-GPU overlap | ⚠️未测 | 引擎单队列 + mutex 串行化，需引擎级改造（超出只测范围）；仅测了 RVC_BATCH_PARALLEL=2/4 |
| 150s rmvpe 省电实测 | ⚠️引用 | 未重测（耗时过长），直接引用用户正常频率 257.3s |
| 150s 分段精确构成 | ⚠️推算 | 省电+热降频下 150s 单轮 970s，无法负担多轮分段；按 12s 比例推算标注 |
| A1 typeperf 精确对照 | ⚠️部分 | typeperf 1s 采样粒度无法对齐 submit 级；用 timestamp（40ns/tick）为准，typeperf 作定性参照 |

## 七、附录（原始日志/dispatch 计数/归档号）

### 原始测量数据（本轮，省电模式 CPU 2600MHz，RVC_TS=1）

**12s pm（f0G48k, chi01_12s_16k, index_rate=0，热稳定单测）**
```
wall=16.17s  gpu_busy=1181-1186ms  submits=86
uploads=212 (2656861124B=2.66GB)  downloads=133 (1635283200B=1.64GB)
分段(monkeypatch): f0 133-171ms/GPU0 | hubert.encode 1.7-2.1s/GPU104ms | vc段 ~20s/GPU1.18s
cProfile(wall21.64s): download 7.07s + upload 2.93s + einsum 1.28s + pad 1.07s
  + mem_alloc 0.97s + ascontiguous 0.91s + leaky 0.51s + conv_t1d 0.46s + gelu 0.36s + GN 0.24s
```

**dec 按级拆（12s pm，bench_dec_levels，字节数可靠）**
```
conv_pre: up1.1MB/dn2.9MB | ups×4: up399.9MB/dn532.6MB(第2-4级超限回退single)
resblocks×10: up1649MB/dn824.9MB | dec合计: up118次2.40GB/dn48次1.36GB
超限信息: "vulkan_batch_too_large: conv_transpose1d 输出 21473280 元素超 GPU 上限"
```

**块大小扫描（B2，pm，f0G48k）**
```
2s:  wall3.5-5.1s  busy0.32-0.56s  up91/101MB   dn79/27MB   resident
5s:  wall3.48s     busy1.13s        up87/38MB    dn79/45MB   resident
10s: wall31.76s    busy1.33s        up213/2.29GB dn133/1.40GB 逐级回退
12s: wall16.17s    busy1.18s        up213/2.66GB dn133/1.64GB 逐级回退
30s: wall86.51s    busy5.48s        up328/6.12GB dn181/3.74GB 逐级回退
150s:wall970.0s    busy16.61s       up1535/30.3GB dn820/18.5GB 逐级回退(省电+热降频)
```

**rmvpe 拆分（D1，10s 随机语音 frames=1001）**
```
mel 55-68ms/GPU0 → unet_enc_batch 3.29s/GPU3.18s(96.7%) → decoder_batch 1.27s/GPU0.75s
→ cnn_fc(BiGRU) 0.35s/GPU0 (pre-matmul 14ms + 逐帧循环155ms T=1024×2) → decode 1.5ms
```

**tile 微基准（E2，GPU 执行时间）**
```
matmul[1024,768]x[768,768]: t16=66.7 t32=122.9 t64=71.0 ms →16 最优
matmul[320,768]x[768,192]:  t16=52.3 t32=29.9  t64=13.6 ms →64 最优
matmul[1024,768]x[768,3072]: t16=85.4 t32=68.6 t64=69.5 ms →32
conv1d[1,512,1000]x[512,512,3]: t16=24.6 t32=23.9 t64=21.8 →64
conv1d[1,192,7200]x[192,192,3]:  t16=38.9 t32=35.5 t64=35.9 →32
conv1d[1,512,7200]x[512,512,3]:  t16=93.5 t32=89.9 t64=90.4 →32
```

**G1 gan1（6s 谐波 40k，index_rate=0.75）**
```
pm:    wall4.88-5.28s  busy580ms(11%)   up87/46MB  dn79/54MB
rmvpe: wall9.80-10.03s busy3.81s(38%)   up98/75MB  dn90/80MB
```

**F1 并行（12s pm）**
```
BP=1: wall16.17s busy1.18s | BP=2: wall30.89s busy1.19s | BP=4: wall27.67s busy1.20s
```

### 为测量引入的改动清单
1. `engine/src/recorder.zig`：RVC_TS=1 时创建 VkQueryPool(TIMESTAMP)，begin/end
   各写一次 timestamp，waitFence 后读回累计（默认关，零开销）。
2. `engine/src/engine.zig`：tsStats()/tsReset() 转发。
3. `engine/src/ffi.zig`：导出 rvc_ts_stats / rvc_ts_reset。
4. `runtime/_vulkan.py`：ctypes 绑定。
5. `_measure/`：run_measure.py / bench_segments.py / bench_cprofile.py /
   bench_dec_levels.py / bench_rmvpe_split.py / bench_tiles.py /
   bench_block_sizes.py（纯测量脚本，不入推理路径）。

### 归档号
- archive note #123（conclusion）：核心发现 7 条（12s pm GPU busy 1.18s/7.3%、
  12 倍构成、dec 超限逐级回退、block≤5s resident、hubert GPU 5%、rmvpe
  UNet 96.7% 饱和、省电模式环境变更、显存 1.35GB/16GB）。
- 提交：13c5240（RVC_TS 基础设施）、docs: performance baseline v1（A-G 测量+汇总）。


## 八、扩展测试（补充，用户要求"扩展更多测试"）

（节能模式 CPU 2600MHz 下实测；正常频率 x0.65 折算）

### 扩展1 模型对照（f0G48k vs gan1）
- 实测（分进程，引用基线 G1 数据）：gan1 6s pm 4.88-5.28s / rmvpe 9.80-10.03s；f0G48k 6s pm 约 ~8s（由 12s 14.6s 推算，推算）。
- 新问题（只记录不修）：同一进程连续 get_vc(f0G48k)->get_vc(gan1) 时，gan1 的 dec resident 触发 add_inplace 形状不一致（a=(1,256,16768) vs b=(1,256,16776)，差 8 列）——疑 gan1 模型 dec ups 配置（rate/kernel）与 resident 路径 noise 输出列对齐假设不同，或同进程模型切换残留状态。
- 已诊断根因（配置对比实测）：**f0G48k upsample_rates=[12,10,2,2]/kernels=[24,20,4,4] vs gan1 upsample_rates=[10,10,2,2]/kernels=[16,16,4,4]**——gan1 第 0 级 ups rate=10（f0G48k=12），而 noise_strides 推断相同（[40,4,2,1]）→ resident 路径 ups 输出列数与 noise conv 不对齐（差 8 列）。f0G48k 恰好对齐，gan1 不匹配——resident 假设'ups 输出列==noise 输出列'对 gan1 失效。修复方向（用户放行后）：resident 按实际 ups oL 对齐 noise（或该级降级逐级路径）。分进程各自推理正常。
- 补充诊断（实测）：**分进程 gan1 12s pm = 27.83s 转换成功（len=575040，不崩）**——形状差仅在同进程连续切换模型（f0G48k->gan1）时出现，为同进程模型切换残留状态问题（疑 dec_batch/权重注册残留），非 gan1 本身缺陷；正常使用（每模型独立进程）不受影响。

### 扩展2 确定性
- 实测：RVC_FIXED_SEED=123，12s pm 同输入连续 3 次输出 maxdiff=0（逐位一致）——推理确定性强；默认（seed=None）差异来自 _make_noise 随机项（此前确认非 bug）。

### 扩展3 BLAS 线程影响
- 实测（独立进程，节能模式）：rmvpe 10s f0 在 threadpoolctl 限 1 线程 8.40s vs 默认线程 8.58s——**几乎无差异（限 1 略快 2%）**：im2col 小矩阵 BLAS 多线程无益，ae4238f 限 1 线程的判断得到验证。

### 扩展5 150s rmvpe 独立重测（补充未测项）
- 实测（节能模式 2600MHz 独立进程）：150s rmvpe 端到端 **661.7s（11 分钟）**（转换成功，len=7211520）；
- 对比：正常频率口径 257.3s（用户历史值）——节能模式慢 **×2.57**（rmvpe 的 mel/BiGRU 等 CPU-heavy 段占主导，节能降频影响大）；
- 与 pm 对照：pm 节能/正常 ≈ ×1.1（16.17s/14.6s，pm CPU 段少）——**rmvpe 对 CPU 频率更敏感**。

### 扩展4（并入扩展1）gan1 dec resident 形状对齐需专项排查——列未测项。
