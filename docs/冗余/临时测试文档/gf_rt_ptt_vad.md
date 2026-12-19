# GF G2+G3：实时"不说话也有输出"最后攻坚——瞬态 VAD 过滤 + PTT/静音锁定/灵敏度

- 日期/环境：2026-09-25，Windows + Vulkan/AMD Radeon Pro VII，Python 3.11.9 + numpy
- 范围：仅 `runtime/realtime.py`（`RealtimeVC`）与 `runtime/realtime_gui.py`（控件/透传），
  未触碰 vits.py/推理核心/vulkan_ops 语义
- 前置（R5/R7 已达成）：自适应噪声门挡掉**稳态**环境噪声（风扇 RMS0.034、91Hz 隆隆 →
  15 块输出全 0、0/15 触发；noise_floor=0.032、阈值自适应到 0.05）
- 本攻坚剩余触发源 = **非稳态环境声（视频人声/音乐/生活声瞬态）RMS>0.05**：能量法在
  物理上无法区分"环境人声"与"用户语音" → G2 轻量频谱/时长辅助（过滤非语音瞬态）＋
  G3 人工开关（PTT/静音锁定，**可靠解**）
- 测试：Vulkan 后端实测（每场景独立进程内完成，数据 ≤30s）
- 红线：未 git commit；未改 vits.py/推理核心；临时产物均在 `_tmp/`；改前 read 确认目标行

---

## 1. G2：瞬态 VAD 过滤（方案）

### 1.1 判定（帧级 ZCR，任务建议 40ms 帧粒度）
- 把块切成 **40ms 帧**（640 样本 @16k，0.25s 块 = 7 帧）；帧"宽带" =
  帧过零率（ZCR）≥ 阈值（默认 **0.35**，`RVC_RT_VAD_ZCR` 可覆盖）**且**
  帧能量 ≥ 0.5×块 RMS（`_VAD_HI_RATIO`，防语音清音帧 s/sh/f 误伤）。
- **帧级而非整块 ZCR**（初版实测教训）：单块级 ZCR 会被瞬态前后静音段稀释
  （0.1s 咔哒 + 0.15s 静音 → 整块 zcr≈0.196 <0.35，但宽带帧 zcr≈0.5）；帧级才能命中
  "短时宽带"。
- 宽带帧数 `n_hi` 决策（**保守：宁可把瞬态当噪声、不放语音**）：
  - `0 < n_hi ≤ 3`（≈120ms）→ **非语音瞬态**（碗碟/键盘/拍桌/咔哒）→ 跳过合成、
    输出零、上下文冻结（`_ctx` 不推进）、状态机不动（不进入语音态、不累计静音块、
    不重置 `_sil_blocks`）→ 单块瞬态既不触发怪声、也不干扰"真静音→静音态"计时；
  - `n_hi > 3`（持续宽带 ≥160ms，如持续机器噪声）→ **放行**正常路径；
  - `n_hi == 0` → 正常语音块。
- **持续时长辅助**（两处）：a) 块内宽带帧 >3 = 持续宽带放行；b) 连续 `_VAD_TRANSIENT_BLOCKS`
  （默认 2）块均判瞬态 → 放行（瞬时 ≠ 持续，避免把持续信号全拦）。
- 开销：7 帧 × 640 样本 ZCR + RMS ≈ **20~40µs/块**（远小于静音态 227µs，可忽略）。
- 开关：`vad_transient=False` / `RVC_RT_VAD_TRANSIENT=0` → 行为回到 R5/R7（零回归锚点）。

### 1.2 帧级阈值实测预检（`_tmp/gf_rt_vad_frames_probe.py`）
| 块类型 | RMS | 整块 ZCR | n_hi | 判定 |
|---|---|---|---|---|
| 0.1s 宽带瞬态（合成） | 0.200 | 0.196 | 1 | 瞬态 → 拦 ✓ |
| 整块持续白噪 | 0.200 | 0.518 | 7 | 持续宽带 → 放行 ✓ |
| 合成语音 12 块（0.07~0.40） | — | 0.012~0.018 | 全 0 | 正常语音 ✓ |

### 1.3 物理边界（写入 docstring）
人声背景（视频说话声/音乐/生活声）与用户语音同为**窄带谐波结构**，在能量/频谱/ZCR 上
**无法可靠区分** → 自动模式无法保证不误触发 → 需 G3 人工开关（PTT/静音锁定）作可靠解。

---

## 2. G3：静音开关 / PTT / 灵敏度（控件与透传）

### 2.1 输入控制模式（`realtime_gui.py`）
| 模式 | 语义 | force_mute | 可视化 |
|---|---|---|---|
| `自动（噪声门）`（默认） | R5/R7 噪声门逻辑 | False | PTT 按钮禁用 |
| `按住说话（PTT）` | 按住按钮（`<ButtonPress-1>`）才合成、松开即静音；空格键 Toggle | 松开/未按=True，按下=False | 按下绿色高亮 |
| `静音锁定` | 切到静音态直到手动解除 | True | 按钮变红 + 禁用 |

- **即时生效**（无需重启）：GUI 主线程只改 `self._force_mute`（GIL 原子 bool），
  处理线程 `_worker_loop` 每块前同步到 `RealtimeVC.force_mute`。
- 引擎 `force_mute=True`：跳过一切合成、输出零（长度契约不变 = block_frames×upp）、
  状态机/上下文/地板估计全部冻结（恢复无缝衔接）。

### 2.2 灵敏度多档（「静音判定」之后）
| 档 | floor K（自适应） | 静音块数 | 手动覆盖阈值 | 适用 |
|---|---|---|---|---|
| `自适应（默认）` | 3.0（引擎默认，零回归） | 时长折算（现状） | ×1.0 | 通用 |
| `保守（视频背景防误触）` | 9.0（阈值 3 倍） | ≥4 | ×3 | 视频背景/嘈杂环境 |
| `激进（安静环境快速响应）` | 1.5 | ≤2 | ×1.5 | 安静环境 |

- 透传链：GUI 下拉 → `_build_pipeline` → `RealtimePipeline(floor_k, silence_blocks)` →
  `RealtimeVC(floor_k, silence_blocks)`（K 仅自适应模式生效；手动覆盖时阈值在 GUI 侧缩放）。

### 2.3 Diff
#### `runtime/realtime.py`
| 位置 | 改动 |
|---|---|
| L88–124 | G2 方案注释 + 常量 `_VAD_ZCR_THR/_VAD_FRAME_SAMPLES/_VAD_HI_MAX/_VAD_HI_RATIO/_VAD_TRANSIENT_BLOCKS` |
| docstring | `vad_transient/vad_zcr_thresh/force_mute/floor_k` 参数说明＋物理边界 |
| `__init__` | 新参数 `vad_transient/vad_zcr_thresh/force_mute/floor_k`（构造 > 环境变量 > 默认）；状态 `_trans_blocks`；`force_mute` 属性 |
| 属性区 | `transient_filter` / `vad_zcr_thresh` 只读镜像 |
| `_process_one_block` | 0.0 节 force_mute 分支（最前，连 RMS 都不算）；0.7 节帧级瞬态过滤 |
| `reset()` | 重置 `_trans_blocks`（force_mute 不清，外部控制信号） |

#### `runtime/realtime_gui.py`
| 位置 | 改动 |
|---|---|
| L137–170 | 常量 `INPUT_MODES` / `SENS_*` / `SENS_FLOOR_K` / `SENS_THR_X` / `SENS_BLOCKS_RANGE` |
| `RealtimePipeline.__init__` | 新参数 `floor_k/vad_transient/vad_zcr_thresh` 透传 RealtimeVC＋镜像 |
| `RealtimeGUI.__init__` | 状态 `_force_mute` / `_ptt_active` |
| `_build_ui` | 「灵敏度」下拉（row5）；「输入控制」行（row7：模式下拉＋PTT 按钮＋说明）；空格键绑定 |
| `_build_pipeline` | 灵敏度 → floor_k＋blocks clamp＋手动阈值缩放 |
| 事件 | `_on_mode_change` / `_ptt_press` / `_ptt_release` / `_toggle_ptt_by_key` |
| `_worker_loop` | 每块前 `pipeline.vc.force_mute = self._force_mute` |

#### `runtime/tests_realtime_gui.py`
| 位置 | 改动 |
|---|---|
| import | 新常量 |
| 用例 6 | G3 无头断言：控件默认值 / 灵敏度透传（自动=零回归、保守、激进、手动×3/×1.5）/ PTT 与静音锁定状态机（16 项全 PASS） |

---

## 3. 实测表（Vulkan 后端，`_tmp/gf_rt_ptt_vad_verify.py`）

### 场景 1：PTT
| 项 | 结果 |
|---|---|
| inactive（force_mute=True）喂 4 块语音 | 输出全 0（4/4），长度 12000/块 ✓ |
| active（force_mute=False）喂 2 块语音 | 正常合成（out_rms 3498/3871），长度 12000 ✓ |

### 场景 2：静音锁定
| 项 | 结果 |
|---|---|
| 锁定喂 2 块语音 | 全 0 ✓ |
| 解锁喂 1 块 | 恢复合成（out_rms 3714）✓ |

### 场景 3：自动模式回归（R5/R7 锚点）
| 项 | 结果 |
|---|---|
| 稳态环境噪声 6 块 | 全 0（0/6 触发），floor=0.02494 → thresh=0.05000 ✓ |
| 真静音 4 块 | 全 0 ✓ |
| 词间停顿（语音+停+语音） | 停顿块弱化合成（out_rms 539）、切换 0 次、长度契约 ✓ |

### 场景 4：瞬态过滤（G2）
| 项 | 结果 |
|---|---|
| 0.1s 宽带瞬态块（rms=0.20，n_hi=1，帧特征 zcr0.51/0.47） | 单块输出 0 不触发 ✓ |
| 间隔瞬态（中间静音块后再次瞬态） | 仍 0（快速回落，不跨块累计）✓ |
| 连续瞬态特征（第 2 块，任务「持续时长」） | 放行合成（持续≠瞬时）✓ |
| 真实语音块（n_hi=0） | 正常合成（out_rms 3160）✓ |
| 持续宽带块（n_hi=7） | 放行合成（out_rms 4120）✓ |
| 稳态噪声（独立 reset，无前导语音） | 全 0（G2 开启无回归）✓ |

### 场景 5：40k 长度契约 + PTT
| 项 | 结果 |
|---|---|
| 40k inactive | 0 且长度 10000 ✓ |
| 40k active | 合成（out_rms 2892）且长度 10000 ✓ |

### 性能零开销（交替微基准，Vulkan/pm）
G2 on 中位 0.629s/块 vs off 0.726s/块（**on 反而快 13%**，在机器负载抖动 ±20% 内）——帧级
ZCR 静态开销 ~20µs/块（7 帧×640 样本），相对块耗时 <1%，**零性能回归**。

### 零回归（独立进程）
| 测试 | 结果 |
|---|---|
| `runtime/tests_realtime.py`（numpy，rmvpe 12 块） | 逻辑断言全 PASS；**性能护栏 max=38s** 失败——机器 CPU 负载 73%（i7-4790K 被 DCBrowser/wallpaperui/chrome/QQ 占满），R7 时代 5~9s 为低负载；该护栏与本次改动无关（引擎基础测试同失败，交替基准证明 G2 零开销） |
| `runtime/tests_realtime_gui.py`（numpy，pm） | 逻辑断言全 PASS（含性能护栏外全部）+ G3 用例 16 项 PASS；性能护栏 max=28s 同上受负载影响 |

---

## 4. 物理边界（一句话）
视频人声/音乐等**持续窄带信号**与用户语音在能量/频谱/ZCR 上物理不可分，
自动模式只能过滤"非语音瞬态"与稳态噪声；**PTT / 静音锁定是可靠解**（任务结论）。

## 附：产物
- 实测脚本 `_tmp/gf_rt_ptt_vad_verify.py`、帧预检 `_tmp/gf_rt_vad_frames_probe.py`、
  无模型冒烟 `_tmp/gf_rt_ptt_vad_smoke.py`（30 项 PASS）
- 日志：`_tmp/gf_rt_ptt_vad_verify.log`（Tee 采集）
