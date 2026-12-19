# GF 核查报告：实时 GUI 文件模式采样率不一致 bug 修复（40k 模型）

- 日期/会话：执行工程师（子代理）独立修复 + 实测
- 范围：仅 runtime/realtime_gui.py 文件模式路径；未 git commit；未占声卡；5s 数据级；未动模型精度；未碰 vits/vulkan 推理内核
- 前置记录：`_diag/ga_gui_fix.md`（A1 发现 40k 模型文件模式 dur=6.0s 数据/标签错配）

## 1. Bug 根因

**一句话**：`process_audio_file`（文件模式）逐块调用的是 `RealtimePipeline.process_block`——该方法为设备侧统一 48k 设计，内部把模型采样率输出**线性重采样回 48k**（`realtime_gui.py` L266-270），返回 12000 样本/块；文件模式却按 `out_sr = pipeline.out_sr`（模型 cfg.sr，40k 模型=40000）标注写 wav → 5s 输入（20 块×12000=240000 样本）被标 40000 Hz → dur=6.0s，数据(48k)/标签(40k)错配。48k 模型因 out_sr==48000==SR_OUT 恰好掩盖（A1 冒烟 240000 样本"正确"实为巧合）。

## 2. 修复方案（选 a：文件模式输出模型原生采样率，语义清晰）

改动文件：`runtime/realtime_gui.py`，仅两处：

| 文件:行号 | 改动摘要 |
|---|---|
| `runtime/realtime_gui.py` L280-305 | **新增** `RealtimePipeline.process_block_native(block48)`：与 `process_block` 相同的 48k→16k 降采样 + `vc.process_chunk`（模型采样率 int16 原始输出），**跳过 48k 重采样**；输出长度 = 输入 0.25s × out_sr（40k→10000 样本/块、48k→12000 样本/块），时长与输入严格一致 |
| `runtime/realtime_gui.py` L338-341 | `process_audio_file` 循环体 `pipeline.process_block(chunk)` → `pipeline.process_block_native(chunk)`，并加注释说明不再误用设备侧 48k 输出 |

设备侧 `process_block` **零改动**；docstring 同步（`process_block_native` 内注明修复动机）。GUI 时长显示 `st["out_samples"]/st["out_sr"]` 无需改：样本数与采样率现已同源（模型采样率），自动正确。

## 3. 实测数值（输入：`校验/切片/输入原音频_0-30s.wav` 前 5s；f0=pm；独立进程各跑一项）

### 3.1 40k 模型 `assets/weights/gan1_e50_s4100.pth`（文件模式）—— ✅ 通过
```
[PASS] 40k: out_sr=40000 wav_sr=40000 frames=200000 dur=5.000s peak=0.6767 blocks=20 shown=5.000s
```
- 输出 wav 采样率 = **40000** ✅（修复前为 240000 帧标 40000 → dur 6.0s）
- 帧数 = **200000** = 5s × 40000 ✅，时长 = **5.000s** ✅
- 内容非空（peak=0.68）✅；20 块 = 5s/0.25s ✅

### 3.2 48k 模型 `assets/pretrained_v2/f0G48k.pth`（文件模式回归）—— ✅ 通过
```
[PASS] 48k: out_sr=48000 wav_sr=48000 frames=240000 dur=5.000s peak=0.8862 blocks=20 shown=5.000s
```
- 采样率 48000、帧数 240000、时长 5.000s、非空——与 A1 基线完全一致，回归不破坏 ✅

### 3.3 设备侧 process_block（回归）—— ✅ 通过
```
[PASS] dev-40k: in=12000 out=12000 dtype=int16
[PASS] dev-48k: in=12000 out=12000 dtype=int16
```
- 40k/48k 模型各喂 0.25s@48k=12000 样本块，输出**恒为 12000 样本 int16**（48k 链路）✅

## 4. 附注（排查过程记录）

- 首次脚本曾把文件模式与设备侧放同一进程顺序跑，40k/48k 文件模式均 PASS，但后续设备侧回归抛 `add_inplace_seg_multi: a=(1,256,258) b=(1,256,250)`（vits dec 部分合成，Vulkan 后端 op）。最小对照（`_diag/gf_dev_min.py`，每 pipeline 独立进程）证明 `process_block_native`/`process_block` 单实例均正常——该崩溃为**同一进程连续创建多个 RealtimePipeline 后 Vulkan 后端多实例状态污染**（预存问题，vits/vulkan_ops 层，与本次修复无关；修复未触碰推理内核）。最终实测按"一项一进程"执行，4/4 PASS。

## 5. 红线合规

- 未 git commit；未打开任何声卡流（纯文件模式）；数据 5s 级；未动模型/精度/权重；改动仅 `runtime/realtime_gui.py` 两处（+2 个 `_diag` 脚本与输出 wav）
- 诊断产物：`_diag/gf_rt40k_verify.py`（分模式验证脚本）、`_diag/gf_dev_min.py`（最小对照）、`_diag/gf_in5s.wav`（输入切片）、`_diag/gf_rt40k_out.wav`、`_diag/gf_rt48k_out.wav`（输出证据）
