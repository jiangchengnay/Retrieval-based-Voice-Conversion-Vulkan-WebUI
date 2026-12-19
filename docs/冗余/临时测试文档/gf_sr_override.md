# GF_SR_OVERRIDE：实时层无 config 模型采样率错配修复报告

> 执行：执行工程师（子代理）独立修复 + 实测（Vulkan 后端，AMD Radeon Pro VII）
> 范围：`runtime/models/vits.py`（仅新增 sr 覆盖分支）、`runtime/realtime.py`、
> `runtime/realtime_gui.py`（参数位 + GUI 下拉）。未 git commit；未动模型精度；
> 数据 0.25s 静音块；临时模型 `_tmp/gan1_nocfg.pth`（纯权重副本，未碰原文件）。

## 1. 根因

- `runtime/models/vits.py` VitsConfig 无 config 时 `sr` 默认 48000（L208），
  `upp` 由 `_infer_rates` 从 noise_convs 反推，**第一级 rate 按 48k 打底**
  （`rates.insert(0, _UPP_48K // strides[0])`，L251）。RVC 各采样率模型仅第一级
  上采样不同（48k=[12,10,2,2] / 40k=[10,10,2,2] / 32k=[8,10,2,2]），无 config 的
  40k/32k 模型被推出 480/400=**1.2×**、480/320=**1.5× 偏大的 upp**（40k 实测
  rates=[12,10,2,2]、upp=480）。
- `runtime/realtime.py` fd2e535c 全采样率改动后 `RealtimeVC._ensure_models`
  直接取 `synth.cfg.sr/upp`（L177-178）→ 无 config 40k 模型被当 48k 输出：
  每帧 480 样本 @ 标注 48k，实际模型结构是每帧 400 样本 → **输出时长/音调错乱
  （音色符合但速度/音调怪）**。带 config 模型（gan1）cfg 正确，无此问题。

## 2. Diff（文件:行号）

| 文件 | 位置 | 改动 |
|---|---|---|
| `runtime/models/vits.py` | L209-216（无 config 分支内） | **新增 sr 覆盖分支**：`sr` 显式时重推 `upsample_rates[0] = (sr//100) // prod(rates[1:])`，使总上采样倍数 `upp = sr//100`（48k=480/40k=400/32k=320）。默认路径（`sr is None`）行为完全不变。 |
| `runtime/realtime.py` | L128（`__init__` 签名末尾） | **新增参数** `model_sr: Optional[int] = None`；L151 存储。 |
| `runtime/realtime.py` | L186-201（`_ensure_models`） | 显式 `model_sr` 且与 `cfg.sr` 不一致时，绕开 `load_synthesizer` path 缓存独立构造 `SynthesizerTrn(path, sr=model_sr)`（不污染共享 cfg）；`out_sr = model_sr`、`upp = model_sr//100`；`None` 时维持原逻辑（cfg 优先）。 |
| `runtime/realtime.py` | L24/L103/L182 | docstring 同步（无 config 模型须显式 model_sr）。 |
| `runtime/realtime_gui.py` | L196/L198/L217（`RealtimePipeline.__init__`） | **新增参数** `model_sr: int | None = None` 透传给 `RealtimeVC`；docstring 说明。 |
| `runtime/realtime_gui.py` | L545-557（GUI 模型区 + `_build_pipeline`） | **采样率下拉**（自动/48k/40k/32k）：非"自动"时按映射传 `model_sr`（"自动"→None 跟随 cfg）。 |

## 3. 实测数值（Vulkan 后端，`_diag/gf_sr_override_verify.py`，每项独立进程）

### 3.1 无 config 40k 副本（`_tmp/gan1_nocfg.pth` = gan1 权重去 config 键）
```
[PASS] VitsConfig nocfg 默认(未动): sr=48000 upp=480 rates=[12,10,2,2]
[PASS] VitsConfig nocfg sr=40000 : sr=40000 upp=400 rates=[10,10,2,2]
[PASS] VitsConfig nocfg sr=32000 : sr=32000 upp=320 rates=[8,10,2,2]
[PASS] RealtimeVC(model_sr=40000): out_sr=40000 upp=400 len=10000 dtype=int16 finite=True
[PASS] RealtimeVC(model_sr=None)  : out_sr=48000 upp=480 len=12000 dtype=int16 finite=True
```
- 显式 `model_sr=40000` → `out_sr=40000 / upp=400 / len=10000`（0.25s@16k → 25帧×400）✓
- 不传 `model_sr` → 维持错误默认 `48000/480/12000` → **证明参数生效且向后兼容**（同模型
  仅参数差异即得 40000 与 48000 两套结果）✓

### 3.2 回归：真实带 config 40k + 48k 底模
```
[PASS] gan1(带config) + model_sr=40000: out_sr=40000 upp=400 len=10000
[PASS] gan1(带config) 不传             : out_sr=40000 upp=400 len=10000   (cfg 优先)
[PASS] f0G48k 不传                     : out_sr=48000 upp=480 len=12000   (48k 回归不变)
```
- gan1 传/不传均 `40000/400` → cfg 优先、显式值匹配时不重复构造（零额外开销）✓
- f0G48k 不传 → 48000 不变，正常模型行为零回归 ✓

### 3.3 GUI 层透传（RealtimePipeline）
```
[PASS] RealtimePipeline(nocfg, model_sr=40000): out_sr=40000 vc.upp=400
[PASS] RealtimePipeline(nocfg, model_sr=None) : out_sr=48000 vc.upp=480
```

## 4. GUI 增强取舍

- **实现了采样率下拉**（"自动/48k/40k/32k"，默认自动），而非仅参数位：改动为纯新增
  UI 行 + 一个 `tk.StringVar` + `_build_pipeline` 映射透传，风险低且已由 3.3 透传
  验证覆盖（GUI 弹窗本身未实测——无显示环境，`tk` 构造不在此机器验证）。
- 取舍说明：自动=有 config 用 cfg、无 config 用默认（维持现状）；用户对无 config
  40k/32k 模型须手动选实际采样率，否则仍按 48k 输出（界面灰色提示已标注）。

## 5. 遗留

- **显式覆盖与带 config 结构冲突**：对带 config 模型传与 cfg 不同的 model_sr（如
  40k 模型选 48k）时，VitsConfig 带 config 分支的 sr 覆盖只改 `cfg.sr`、`upp` 仍由
  config rates 结构决定（每帧 400 样本），输出标注与帧率不一致 → 属用户显式错误
  覆盖，未做支持/测试，GUI 灰色提示引导用户按实际模型选。
- **真实 32k 资产缺失**：32k 覆盖逻辑与 40k 同构（rates[0]=8），已由 VitsConfig
  自检验证（32000/320），未做端到端合成（无真实 32k 模型；合成伪模型边界问题见
  vk09_rt_all_sr.md §3.6，与本修复无关）。
- **同进程同路径混用不同 model_sr**：显式时绕开 `load_synthesizer` 缓存独立构造，
  不污染共享 cfg；二次构造会重复注册同 key GPU 常驻权重（数值等价，安全）。实测
  均按一项一进程执行（Vulkan 后端多实例惯例，见 gf_rt40k_fix.md §4 预存问题）。
- 验证脚本：`_diag/gf_sr_override_verify.py`（mode=makenocfg|a|b|c|d|e|f|g）；
  临时模型：`_tmp/gan1_nocfg.pth`。

## 6. 红线核对

- 未 git commit ✓；未改 vits.py 默认推断路径（3.1 自检证明默认仍 48000/480）✓
- 未动模型精度（dtype=None 保留原值）✓；带 config 模型行为不变（3.2）✓
- 数据 ≤5s（0.25s）✓；改前 read 确认目标行原文 ✓；临时模型在 `_tmp/` ✓
