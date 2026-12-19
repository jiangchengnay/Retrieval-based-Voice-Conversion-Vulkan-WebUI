# 校验双音频训练验证（续训至 20 步/路）报告

- 日期：2026-09-27（续训至 20 步版，更新自 6 步版）
- 工作区：`E:\valkyr-api-python\projects\rvc-vulkan`（零 torch，纯 numpy + Vulkan 后端）
- 范围：rvc / org 双路续训 6→20 步 + 双路 savee + 三模型推理对比；全程未改 `runtime/` 源码、未 git commit
- 输入素材：
  - inp_rvc\正版RVC输出音频.wav（rvc 路训练数据，期望趋近参照 gan1_e50_s4100.pth 音色）
  - inp_org\输入原音频.wav（org 路训练数据，期望趋近原版真人音色）

## 1. 双路数据准备摘要（前序已完成，未重做）

| 数据目录 | rvc 路 | org 路 |
|---|---|---|
| 0_gt_wavs | 44 | 44 |
| 1_16k_wavs | 44 | 44 |
| 2a_f0 | 44 | 44 |
| 2b-f0nsf | 44 | 44 |
| 3_feature768 | 44 | 44 |

- f0 提取：44/44 全部成功（pm）；hubert 特征：44/44，frames=8105，version v2
- 推理输入切片：`_tmp\train_audio\infer_in_8s.wav`（8s，44100Hz）

## 2. 双路训练结果（20 步）

### rvc 路（6 步 + 续跑 14 步至 20）

- 6 步段（前序）：单步 53.9-162.4 s，总 wall 706.6 s
- 续跑段（本次，从 resume step=6 续跑 step 7..20，共 14 步）：单步 56.6-145.4 s，总 wall **1428.8 s**；全程 skipped_short=0
- loss 全有限：**PASS**（续跑段 loss_total 114.4 → 74.2，波动收敛）
- 训练期间观测：WS 峰值约 **6874 MB**（<12GB 红线）、系统可用最低 2062 MB（>1GB 红线），未触发保护中止
- 运行期监控采样说明：run_train_ta.py 内部 peak_ws_mb 监控线程在 6 步与本次两路均采样失败（返回 0.0，已知问题详见第 6 节）；本报告 WS 数据来自外部 PowerShell 采样

### org 路（6 步 + 续跑 14 步至 20）

- 6 步段（前序）：单步 90.2-169.1 s，总 wall 790.9 s
- 续跑段（本次，从 resume step=6 续跑 step 7..20，共 14 步）：单步 54.7-248.1 s（org 单步波动大，与随机样本切片时长相关），总 wall **1857.3 s**；全程 skipped_short=0
- loss 全有限：**PASS**（续跑段 loss_total 113.7 → 75.8，波动收敛）
- 训练期间观测：WS 峰值约 **6966 MB**（<12GB 红线）、系统可用最低 **1048 MB**（紧贴但未破 1GB 红线），未触发保护中止
- 训练前磁盘剩余 21.6GB（>6GB 红线）

### resume 语义确认（续训前验证，实际执行路径）

- `runtime/train/train.py::train_main` 的 resume 参数接受 `resume_state.npz` 路径；`start_step = meta["step"] + 1`，训练循环为 `range(start_step, steps + 1)` —— **steps 是目标总步数（绝对上限），不是增量**；传 `steps=20` + resume(step=6) 即跑 step 7..20 共 14 步
- 两路 resume_state.npz 均验证可读：net_g 560 / net_d 110 参数、opt_g/opt_d 状态完整（非旧协议）、meta.step=6
- `run_train_ta.py` 已内置可选第 5 参数 resume（非写死 None），本次直接复用 `python run_train_ta.py <exp_dir> <label> 20 <out_dir> <resume_state.npz>`，未新增包装脚本、未改动原脚本

## 3. savee 产物（G_20）

| 模型 | 源检查点 | 产物 | 大小 |
|---|---|---|---|
| rvc 训练 | `_tmp\train_audio\ckpt_rvc\G_20.npz` | `_tmp\train_audio\t_rvc_G20.pth` | 86.5MB |
| org 训练 | `_tmp\train_audio\ckpt_org\G_20.npz` | `_tmp\train_audio\t_org_G20.pth` | 86.5MB |

（`--sr 48k --f0 1 --version v2`；参照模型 `assets/weights/gan1_e50_s4100.pth` 为 40k 有效模型）

## 4. 双模型推理量化对比（20 步 vs 6 步）

推理参数：`vc_single(0, infer_in_8s.wav, 0, "pm", "", 0.0, 0, 1.0, 0.33)`；输出 wav：`out_rvc20s.wav` / `out_org20s.wav`（48k）、`out_ref20s.wav`（参照模型 40k，对比时重采样至 48k）。

| 对比对 | 6步 fft_full | 20步 fft_full | 6步 fft_0-4k | 20步 fft_0-4k | 6步 **mel_cos** | 20步 **mel_cos** | mel 变化 |
|---|---|---|---|---|---|---|---|
| out_rvc vs out_org | 0.9587 | 0.9579 | 0.9565 | 0.9560 | **0.9984** | **0.9973** | **-0.0011** |
| out_rvc vs out_ref | 0.7053 | 0.7151 | 0.6869 | 0.6995 | **0.5540** | **0.5917** | +0.0377 |
| out_org vs out_ref | 0.7102 | 0.7232 | 0.6874 | 0.7091 | **0.5527** | **0.5985** | +0.0458 |
| out_rvc vs input | 0.8130 | 0.7821 | 0.8172 | 0.7816 | **0.8014** | **0.8359** | +0.0345 |
| out_org vs input | 0.8082 | 0.7952 | 0.8102 | 0.7944 | **0.8105** | **0.8545** | +0.0440 |
| out_ref vs input | 0.6612 | 0.6665 | 0.6198 | 0.6273 | **0.8317** | **0.8316** | -0.0001 |

（完整 JSON：`_tmp\train_audio\compare_out20.json`；各模型单次推理 mel_sim_vs_input 另见 `out_rvc20s.json` / `out_org20s.json` / `out_ref20s.json`，与 compare 表一致）

## 5. 音色方向结论（20 步，如实判定）

**判定：org 路（→原版真人音色）方向成立且较 6 步增强；rvc 路（→参照音色）方向不成立；两路仍未分化（互似 mel_cos 0.9973），需更多步数（建议 ≥50）确认与追赶。**

量化依据（20 步，与 6 步对比）：

1. **org 路 → 原音频方向：成立且增强。** `out_org vs input` mel_cos 0.8545 > `out_rvc vs input` 0.8359（差 **+0.0186**，6 步时 +0.0091，差距扩大约 2 倍）；FFT 域本次也同向（org 0.7952 > rvc 0.7821，6 步时 FFT 域曾反号）。20 步后 mel 域与 FFT 域一致支持该方向。
2. **rvc 路 → 参照模型方向：不成立（甚至反转）。** `out_rvc vs out_ref` mel_cos 0.5917 **<** `out_org vs out_ref` 0.5985（差 **-0.0068**，org 反超；6 步时 rvc 领先 +0.0013）。FFT 域同样 org 更高（0.7232 vs 0.7151）。两域一致显示 rvc 路并未比 org 路更贴参照，方向信号在 20 步内未建立。
3. **两路分化：极微弱下降，未分化。** `out_rvc vs out_org` mel_cos 0.9973（6 步 0.9984，仅 **-0.0011**）、fft_cos_full 0.9579（6 步 0.9587）。20 步训练尚未使两路音色分离，差异仍淹没在 ±0.005 级噪声中。
4. 趋势观察：两路 vs input 与 vs ref 的 mel_cos 在 6→20 步期间全部上行（+0.034~+0.046），说明训练正在把输出整体推向"更像输入语料内容"，且 org 增幅（+0.044/+0.0458）略大于 rvc（+0.0345/+0.0377）——org 路方向增强、rvc 路方向缺失均与这一不均衡同步；两路 v0s 互似仅降 0.0011，呈现"同步改进、未分离"形态。

**结论**：20 步训练后，'原版真人→原音色'方向在 mel 谱域成立且比 6 步时更清晰（+0.0091→+0.0186，双域同向）；但 '正版RVC输出→参照音色'方向未出现，且两路输出仍高度趋同（mel_cos 0.9973）。判定为**方向部分成立、双路未分化，需更多步数（建议 ≥50）**再做定论——若 ≥50 步后仍维持"org 反超参照贴度、互似 >0.99"，则需检查 rvc 路训练数据（正版RVC输出音频）与参照模型/底模的音色对齐关系。

## 6. 已知问题如实说明

- **peak_ws_mb=0.0**：run_train_ta.py 内峰值内存监控线程（psapi，2s 采样）在两路两次运行均采样失败，非真实内存为 0；本次改用外部 PowerShell 采样：rvc WS 峰值 6874MB、org WS 峰值 6966MB，均 <12GB 红线；org 训练期间系统可用内存最低 1048MB（紧贴 1GB 红线，未触发），后续长训建议同时限制其他占用或降 batch 观察。
- **compare_outputs.py mel_vec bug 修复**（前序）：逐帧独立 rfft，指标正常；本次沿用同一脚本，未改动。
- **参照模型为 40k**，与 48k 训练模型对比存在重采样因素，属已知局限（两次一致，趋势可比）。
- **resume 语义（本次确认）**：steps 为绝对总步数上限，resume 后从 meta.step+1 续跑；run_train_ta.py 已带 resume 参数，无需新包装。

## 产物清单（均在工作区内）

- `_tmp\train_audio\ckpt_rvc\`（G_1..G_20.npz + resume_state.npz step=20）
- `_tmp\train_audio\ckpt_org\`（G_1..G_20.npz + resume_state.npz step=20）
- `_tmp\train_audio\t_rvc_G20.pth` / `t_org_G20.pth`（各 86.5MB，推理可用）
- `_tmp\train_audio\out_rvc20s.wav` / `out_org20s.wav` / `out_ref20s.wav` + 各 `*.json`
- `_tmp\train_audio\compare_out20.json` / `rvc_train_summary.json` / `org_train_summary.json`
- `_tmp\train_audio\run_train_rvc_resume.log` / `run_train_org_resume.log`（2>&1，NativeCommandError 噪音已忽略，UTF-8）
---
> 100 步续训验证见 [_diag/train_100/train100_verify.md](train_100/train100_verify.md)（2026-09-27）。

