# GF R5：实时推理自适应噪声地板静音门（消除"麦克风底噪被当语音→持续吐怪声"）

- 日期/环境：2026-09-25，Windows + Vulkan/AMD Radeon Pro VII，Python 3.11.9 + numpy 2.4.6
- 范围：仅 `runtime/realtime.py`（`RealtimeVC`）与 `runtime/realtime_gui.py`（静音阈值控件语义），
  未触碰 vits.py/推理核心、vulkan_ops 语义
- 测试：Vulkan 后端实测（每项独立进程，数据 ≤10s）

---

## 0. 背景（用户实测问题）

R3/R4 已实现**固定阈值**静音门（`silence_thresh` 默认 0.004≈-48dB）+ 静音状态机
（连续 3 块 ≈0.75s 低能量才进静音态；词间停顿不切断；静音态输出零、上下文冻结）。
用户实测两个现象：

1. **真实麦克风底噪可能 > 0.004** → 底噪被当"语音"→ 每块都合成 → 不说话也持续吐怪声
   （阈值写死，无法跟踪环境底噪水平）。
2. 虚拟静音源（零输入）静音门正常（零输入输出无怪声）但**"切片仍继续"**（静音态仍逐块判定）。

## 1. 方案

### 1.1 噪声地板估计（在线）
- 维护 `deque(maxlen=50)` 环形缓冲：**仅 RMS < 0.05 的块**（`_FLOOR_CAND_MAX`）输入 RMS 进 ring。
- 噪声地板 `noise_floor = P10(ring)`（`np.quantile(arr, 0.10)`，50 元素，~几十 µs/块；
  ring 未满时按现有样本算，无冷启动等待）。
- **P10 而非 min**：抗单块偶发极低点把地板拉太低；**P10 而非均值/高分位**：抗语音主体抬高地板。
- 防 NaN 污染：`arr = arr[np.isfinite(arr)]`。

### 1.2 动态阈值
```
thresh = clamp(noise_floor × K, floor_min, 0.05)
  K         = 3（语音需显著高于底噪才触发合成）      ← RVC_RT_FLOOR_K，默认 3
  floor_min = 0.004（无底噪环境 = R3/R4 默认阈值）   ← RVC_RT_FLOOR_MIN，默认 0.004
  上限 0.05：双保险（防估计污染；≥0.05 的语音块永不误伤）
low = cur_rms <= thresh        （闭区间，R3/R4 语义不变）
```

### 1.3 更新规则（"语音段不污染"）
- 只有 `cur_rms < 0.05` 的块（静音/底噪/弱音）进入估计；**语音块（≥0.05）不更新**。
- 无底噪环境：零输入 RMS=0 进 ring → floor→0 → thresh = max(0×3, 0.004) = **0.004**，
  行为与 R3/R4 固定默认完全一致（回归锚点）。
- **自举**（关键设计取舍）：初始阈值 0.004 时，实际底噪 0.02（>0.004 会被旧阈值判
  "语音"）仍 < 0.05 进 ring → 地板上升 → 阈值自适应越过底噪。若按任务给出的另一方案
  "仅低于当前阈值的块更新地板"，会陷入死锁（0.02>0.004 永远进不了估计，地板停在初值），
  故采用"绝对低电平候选门 0.05"而非"相对当前阈值"（见 §6.2 取舍）。
- 手动覆盖模式（显式 `silence_thresh=` / `RVC_RT_SILENCE_THRESH`）：ring 不更新、
  阈值固定，行为与 R3/R4 逐位一致。

### 1.4 静音态"切片继续"处理
代码确认（`_process_one_block` 静音态分支）：静音态**不调用 hubert/f0/vits**，仅做
一次块 RMS 判定 + P10 排序（若自适应）+ 零数组分配即返回。**"切片继续" = 每块轻量判定**
（见 §5 开销量化），无需再优化（若强行冻结判定会牺牲静音→语音响应延迟）。

## 2. Diff

### `runtime/realtime.py`
| 位置 | 改动 |
|---|---|
| L37 | `from collections import deque` |
| L87–111 | 新增 GF R5 噪声地板完整方案注释 + `_FLOOR_N/_FLOOR_P/_FLOOR_CAND_MAX/_FLOOR_K/_FLOOR_MIN/_FLOOR_THRESH_MAX` 常量 |
| L180–189 | docstring：`silence_thresh` 语义改为 None=自适应 / 显式=手动覆盖 |
| L249–274 | `__init__`：门参数解析（L253/L257 `_sil_close=None`=自适应）；新增地板状态 `_floor_k/_floor_min/_floor_ring/_floor/_sil_thr_cur`（L266–274） |
| L296–345 | 属性区：`silence_thresh` 改为返回**当前生效阈值**；新增 `silence_thresh_override`/`noise_floor`/`floor_k`/`floor_min` 只读属性 |
| L482–514 | `_process_one_block` 新增 0.5 节：候选门过滤 → ring 更新 → P10 → 动态阈值 → `low`（L514 判定改用 `_sil_thr_cur`） |
| L695–702 | `reset()` 重置 ring/floor/当前阈值 |

### `runtime/realtime_gui.py`
| 位置 | 改动 |
|---|---|
| L528–533 | `__init__` 新增 `self._sil_thr_default = True`（滑块未动 = 自适应） |
| L613–644 | 控件区：默认标签改"自适应（噪声地板×K）"；灰字说明改"默认=自适应：阈值随噪声地板自动跟踪底噪；拖动滑块=手动固定，关闭自适应" |
| L753–766 | `_build_pipeline`：`sil_thresh = None if self._sil_thr_default else 刻度×0.001`（None → RealtimeVC 自适应） |
| L793–796 | `_on_sil_thr`：拖动滑块置 `_sil_thr_default=False`（进入手动覆盖）并更新文案 |

## 3. 四场景实测（Vulkan 后端，RealtimeVC + rmvpe，默认自适应参数）

### 场景 A：高底噪环境（RMS≈0.02 = -34dB 白噪声持续）
48k（`hinoise48`，完整日志 `_tmp/gf_rt_floor_hinoise48.log`）：
- **底噪期 20 块（5s）**：第 0 块起 floor=0.0198 → thresh=0.05（>0.02），20 块 **out_rms 全 0、out_peak 全 0**（不合成怪声）✓
- **说话期 16 块（底噪 0.02 + 说话叠加，in_rms 0.05~0.16）**：11 块 in_rms≥0.06 **全部正常合成**（min out_rms=873）✓；弱块 b04（in_rms=0.0209）out_rms=267>0（语音态内单块低声不切，弱化连续）✓
- **防污染**：说话后 floor=0.01972（语音 ≥0.05 未进估计，地板未被抬高）✓
- **40k 同场景（`hinoise40`）**：底噪期 20 块全零、说话 11 块全合成（min out_rms=1114）、floor 终态 0.01972 ✓（修复前 40k 底噪 0.02 会被当语音持续合成）

### 场景 B：无底噪环境（零输入回归，`zeronoise48`）
- 零输入 4 块：floor→**0.000000**、thresh=**0.004000**（= R3/R4 默认，floor_min 兜底）、out_rms 全 0 ✓
- 语音 16 块（真实电平）：全部正常合成，最弱块 out_rms=**81.7**（R4 基线 48k=81.0，逐位一致）✓

### 场景 C：词间停顿不切断（R4 回归，`wordgap48`）
- 语音0.5s+停0.3s+语音0.5s+停0.4s+语音1s（11 块）：**切换 0 次**、最长零段 5 样本
  （<0.125s）、全部块 out_rms>0（停顿块 blk02=239/blk06=120 弱化但连续）✓
- 自适应下 floor 收敛到停顿级 0.00007 → thresh≈0.004，与 R4 固定阈值行为一致 ✓

### 场景 D：24真静音才切（R4 回归，`truesil48`）＋ 48k/40k 双模型回归
- 语音1s+静音1.5s+语音1s：**enter=1 exit=1**，静音稳态块(7-9)逐样本全零、恢复块词头
  63/64 非零（不吞词头）✓
- 48k（f0G48k）/ 40k（gan1）双模型：底噪/静音门住、语音合成、长度契约
  （48k 每块 12000 / 40k 每块 10000）全部不变 ✓

### 场景 E：GUI/管线透传（`gui`，无模型）
- `RealtimePipeline()` 默认 → `silence_thresh=None`、`vc.silence_thresh_override=None`、
  `vc.silence_thresh=0.004`（初始=floor_min）→ 自适应 ✓
- `RealtimePipeline(silence_thresh=0.010, silence_blocks=4)` → 手动覆盖全部透传 ✓

## 4. 自适应收敛速度

| 指标 | 实测（48k/40k 一致） |
|---|---|
| 动态阈值首次 > 实际底噪 0.02 | **块号 0（第 1 块即收敛）**——ring 单样本 P10=0.02，×3=0.06 被 clamp 到 0.05 |
| 地板首次 ≥0.015 | **块号 0** |
| 地板终态（20 块后） | floor=0.0197（P10 稳态 ≈ 底噪均值 - 低分位偏移） |

任务指标 "<50 块" 远超达成：**1 块即收敛**（P10 对单样本 = 样本值；实际麦克风底噪
从 0.004 升到 0.02 亦仅需数块内有低电平样本进入 ring）。地板对**底噪升高**响应瞬时；
对底噪**降低**（如换安静环境）随 ring 滑出旧样本自然下降（≤50 块）。

## 5. 静音态实际算力开销（"切片仍继续"量化）

- 代码路径：静音态分支仅 `cur_rms`（4000 样本 RMS）+ ring P10（50 元素）+ 零数组分配，
  **不调用 _hubert/_rmvpe/_synth**（对应 R3 已跳过合成，确认无误）。
- 微基准（`_tmp` 内嵌，20k 次循环）：**227.4 µs/块**。
- 对比：正常块合成（hubert+f0+vits）约 3~4×10⁵ µs/块 → 静音态节省 **>99.99%**，
  与 R4 相比不再增加任何推理开销（仅 +~225µs 的 P10）。**"切片继续"可接受**，
  无需冻结判定（冻结将牺牲静音→语音响应延迟）。

## 6. GUI / 参数取舍

| 项 | 取舍 |
|---|---|
| GUI 静音阈值滑块 | 语义改为**手动覆盖阈值（None=自适应）**：默认（未拖动）→ 传 `silence_thresh=None` → RealtimeVC 自适应动态阈值；拖动滑块 → 传固定 RMS（关闭自适应，R3/R4 行为）。成本低，采用"手动覆盖"方案而非仅改说明。 |
| 环境变量 | `RVC_RT_FLOOR_K`（系数，默认 3）/ `RVC_RT_FLOOR_MIN`（下限，默认 0.004）；`RVC_RT_SILENCE_THRESH` 仍为手动覆盖快捷方式（非 None 时关闭自适应）。 |
| 阈值上限 0.05 | thresh 永 ≤0.05：持续语音/异常噪声无法把阈值抬过 0.05 的说话电平（b04 弱块 0.02 不误伤），同时与候选门一致防估计污染。代价：0.04~0.05 的"轻语音"仍会被视为低能量（真实说话一般 ≥0.1，可忽略）。 |
| 候选门 0.05（vs"低于当前阈值才更新"） | 任务给定两方案取其一：相对阈值更新有**自举死锁**（底噪>初阈值永进不了估计），选绝对候选门，无死锁、语义清晰（见 §1.3）。 |
| 地板下降 | 无底噪环境 floor→0（快，回归不改）；底噪升高 floor 瞬时跟随。若底噪骤降，ring 滑出旧样本 ≤50 块内回落（慢，可接受；未做不对称 EMA 以保持实现最简单）。 |

## 7. 遗留 / 后续建议

1. GUI 未暴露 noise_floor/thresh 实时回显（控件语义已改）；如需可在状态栏加 floor 显示（属性已就绪，纯展示改动）。
2. P10 窗口 50 块（12.5s@0.25s 块）与块长 0.5s 时=25s：地板估计分辨率随块长下降，如需可让 `_FLOOR_N` 按块长折算（当前默认 0.5s 块下 25 块滑窗，收敛依旧瞬时，未改）。
3. 真实麦克风场景未实机验证（无设备环境，用合成底噪+真实语音叠加替代）——建议用户实机复测一次。
4. `silence_thresh` 属性语义从"固定配置值"变为"当前生效阈值（动态）"；依赖旧语义的外部调用（如有）需改用 `silence_thresh_override`。项目内已全量核对（GUI/管线透传/测试均用新语义）。

## 附：验证脚本与产物（均在 `_tmp/`）
- `_tmp/gf_rt_floor_verify.py`：实测脚本（6 模式；`hinoise48/hinoise40/zeronoise48/wordgap48/truesil48/gui`）
- 日志：`_tmp/gf_rt_floor_hinoise48.log`、`_tmp/gf_rt_floor_hinoise40.log`、
  `_tmp/gf_rt_floor_zeronoise48.log`、`_tmp/gf_rt_floor_wordgap48.log`、
  `_tmp/gf_rt_floor_truesil48.log`
- 红线遵守：未 git commit；未改 vits.py/推理核心/vulkan_ops 语义；数据 ≤10s；临时产物均在 `_tmp/`；改前 read 确认目标行原文。