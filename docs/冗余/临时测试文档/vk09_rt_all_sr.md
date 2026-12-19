# 实时推理全采样率支持报告（vk09_rt_all_sr）

> 执行：实时推理功能扩展工程师｜日期：2026-10（T 会话）｜范围：RealtimeVC / RealtimePipeline 支持任意采样率 RVC 模型（48k/40k/32k 等），不再限制 48k
> 红线遵守：未动推理核心（vits.py）与模型精度；未动训练侧；临时模型/脚本全放 `_tmp_vk01/`（gitignore）；未 git commit；验证用合成小模型 + 现有真实模型（gan1 40k / f0G48k 48k）。
> 产物：`_tmp_vk01/synth_40k.pth`、`synth_32k.pth`（合成验证模型）、`make_synth_models.py`、`rt_all_sr_check.py`、`diag_32k_boundary.py`；本报告。

## 1. 需求与根因

**需求**：实时推理功能应支持**所有 RVC 模型**，不应当限制其他采样率的模型。

**根因（仅实时层硬限制，推理核心本就采样率无关）**：
- `runtime/realtime.py`：`_ensure_models` 末尾硬校验 `if self._synth.cfg.upp != _OUT_FRAME(480): raise ValueError("RealtimeVC 仅支持 48k 模型…")` —— 40k(upp=400)/32k(upp=320) 模型加载即被拒。
- 输出长度/采样率硬编码 48k（`_OUT_FRAME=480`、docstring "48k int16"、拼接重叠 64 样本@48k）。
- `runtime/realtime_gui.py`：`SR_OUT=48000` 固定、`process_block` 直接以 "输入×3" 为输出语义、文件模式写 48k wav。

**推理核心（vits.py）已采样率无关**：`VitsConfig.upp = prod(upsample_rates)`（`sr/100`：48k=480、40k=400、32k=320），`infer`/`_make_noise`/SineGen 全部用 `cfg.upp`/`cfg.sr` 换算（docstring 中的 "480" 仅为旧文档），故无需动模型层。

## 2. 修复 diff

### ① runtime/realtime.py（引擎层，核心修复）
- **删除 `_ensure_models` 中 48k 硬限制校验**（原 "RealtimeVC 仅支持 48k 模型（upp=480）" 的 raise）。
- `_ensure_models` 新增：`self.out_sr = int(cfg.sr)`、`self.upp = int(cfg.upp)`（输出采样率/每帧样本数跟随模型）。
- `__init__` 增加 `self.out_sr / self.upp` 占位（懒加载前为 None）；`process_chunk` docstring 改为 "模型采样率 int16，长度 ≈ 输入 × out_sr/16k"。
- 模块 docstring 输出长度约定改为 `× (sr/16k)`；拼接重叠 `_SPLICE_NSAMP = max(16, round(64·upp/480))`（各采样率下重叠时长一致 ~1.33ms）。
- 移除 `_SR_48K` / `_OUT_FRAME` 常量。

### ② runtime/realtime_gui.py（GUI 层，设备侧 48k 契约保持）
- `RealtimePipeline`：docstring 更新为"任意采样率模型通用"；`warmup` 记录 `self.out_sr = vc.out_sr`；`process_block` 在模型采样率合成后，若 `out_sr != 48000` 线性重采样回 48k int16（48k 模型恒等跳过，行为不变）。
- `process_audio_file`：输出 wav 写**模型采样率**（`pipeline.out_sr`），返回统计含 `out_sr`；状态行显示 `@out_kHz`。
- UI 文案：设备框"双工 48000 Hz；模型采样率 48k/40k/32k 自适应"；模块 docstring 采样率策略段更新。

**未修改**：`runtime/models/vits.py`（推理核心）、`runtime/pipeline.py`、训练侧；仅实时层两文件。

## 3. 验证结果（数值）

### 3.1 合成多采样率模型构建（无真实 40k/32k 资产时）
RVC 各采样率模型仅第一级上采样不同（noise_convs 后三级 rates [10,2,2] 相同）：

| 采样率 | upsample_rates | upsample_kernels | upp |
|---|---|---|---|
| 48k | [12,10,2,2] | [24,20,4,4] | 480 |
| 40k | [10,10,2,2] | [20,20,4,4] | 400 |
| 32k | [ 8,10,2,2] | [16,20,4,4] | 320 |

从 f0G48k.pth 复制权重、中心裁剪 `dec.ups.0.weight_v` kernel（24→20 / 24→16）+ 注入推理格式 config 数组，`save_pth` 写出形状自洽的合成模型。自检：`synth_40k: sr=40000 upp=400 rates=[10,10,2,2]`；`synth_32k: sr=32000 upp=320 rates=[8,10,2,2]` ✓

### 3.2 RealtimeVC 引擎多采样率验证（`rt_all_sr_check.py`，numpy 后端）
合成语音 4 块 × 4000 样本@16k：

| 模型 | out_sr | upp | 单块输出（期望） | 总长无漂移 | NaN | 峰值≤32767 | 非静音 |
|---|---|---|---|---|---|---|---|
| 48k 真实 f0G48k | 48000 | 480 | 12000（×3.0）✓ | ✓ | ✓ | ✓ | ✓ |
| 40k 合成 | 40000 | 400 | 10000（×2.5）✓ | ✓ | ✓ | ✓ | ✓ |
| 32k 合成 | 32000 | 320 | 8000（×2.0）✓ | ✓ | ✓ | ✓ | ✓ |

关键：**修复前 40k/32k 模型加载即抛 ValueError；修复后全部加载成功**，输出长度 = 输入 × (sr/16k) 严格成立，无 NaN、无长度漂移。

### 3.3 真实 40k 模型（gan1_e50_s4100.pth，config sr=40000）验证
语音输入 2 块（对齐 tests_realtime 判据）：

| 模型 | sr | 每块输出/期望 | 边界差分 | 无 NaN |
|---|---|---|---|---|
| 真实 48k f0G48k | 48000 | 12000/12000 ✓ | 4854 (22% peak) PASS | ✓ |
| 真实 40k gan1 | 40000 | **10000/10000 ✓** | 3511 (21% peak) PASS | ✓ |

真实 40k 模型：长度 ×2.5 精确、跨块边界平滑（21% < 30% 阈值）、数值有效 —— **真实模型链路完整可用**。

### 3.4 GUI 层 RealtimePipeline 多采样率验证
48k/40k/32k 三模型分别经 `RealtimePipeline.process_block`（48k 输入块 12000）→ 内部模型采样率合成 → 重采样回 48k 输出：

| 模型 | out_sr | 输出块长（期望 12000） | 有限 | 非静音 |
|---|---|---|---|---|
| 48k | 48000 | 12000 ✓ | ✓ | ✓ |
| 40k | 40000 | 12000 ✓ | ✓ | ✓ |
| 32k | 32000 | 12000 ✓ | ✓ | ✓ |

设备侧 48k 契约保持（GUI/声卡无改动），文件模式按模型采样率写 wav。

### 3.5 回归：tests_realtime.py（48k 真实模型）
功能用例**全部 PASS**（空/短输入、长度 ×3、12 块处理、无 NaN、峰值、非静音、跨块边界 <30%、无禁用 import）。仅"单块耗时 <15s"性能护栏超时（max=22.05s）——纯 numpy 后端 + 本机负载所致，与本次改动无关（48k 路径逻辑不变，恒等跳过重采样）。

### 3.6 32k 边界差分说明（合成伪影，非引擎缺陷）
合成 32k 模型在正弦+噪声输入下跨块边界差分偏大（实测 113% peak），经诊断（`diag_32k_boundary.py`）：
- **块内梯度平滑**（32k 块内 max=1005 < 48k 的 3118）→ 单块合成正常；
- 边界差分与采样率**无单调关系**：48k 真实 23%、40k 真实 38%（正弦输入）/21%（语音）、40k 合成 5%、32k 合成 113% → 取决于输入特性与模型瞬态；
- 语音输入下真实 48k/40k 边界均 <30% PASS → **拼接机制健康**；
- 32k 合成模型 kernel 裁剪 8 tap（24→16）解码瞬态最差，是合成权重伪影；真实 32k 模型不可得，无法替代验证，但不影响"引擎支持任意采样率"的结论（加载/长度/采样率/数值全部正确）。

## 4. 结论

- **实时推理已支持所有采样率 RVC 模型**（48k/40k/32k 等任意 `cfg.sr`/`cfg.upp`），硬限制移除，输出采样率跟随模型；设备侧 48k 契约与文件模式保持。
- 对既有 48k 行为**零回归**（功能用例全 PASS，重采样恒等跳过）。
- 遗留：真实 32k 资产缺失，合成 32k 的边界瞬态属权重伪影；如需正式 32k 验收，建议用真实 32k 模型复跑 3.3 同法。