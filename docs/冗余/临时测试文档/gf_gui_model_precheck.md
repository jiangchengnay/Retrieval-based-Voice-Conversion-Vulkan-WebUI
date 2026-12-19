# GF：GUI 模型加载失败修复（友好报错 + 轻量预检）

> 对应任务：修复实时 GUI 选中判别器底模 f0D48k.pth 等非合成器模型时"打开即失败/加载失败"。
> 状态：完成。分支不提交；有效模型加载路径零改动；无头实测全部通过。

## 1. 根因

`scan_models`（`runtime/realtime_gui.py` 原 L113-129）把 `assets/pretrained_v2/*.pth` 与
`assets/weights/*.pth` **全部**列入模型下拉框。其中 `assets/pretrained_v2/f0D48k.pth`（136MB，
**判别器底模，非合成器**）也被列出。

选中 f0D48k → 设备模式走
`_prepare_and_run → _build_pipeline → RealtimePipeline.warmup → RealtimeVC._ensure_models`
→ `load_synthesizer(path)` → `runtime/models/vits.py:VitsConfig.__init__`（L176）
`self.phone_dim = int(w["enc_p.emb_phone.weight"].shape[1])` → **`KeyError: 'enc_p.emb_phone.weight'`**
（判别器权重没有 TextEncoder 的 `enc_p.*` 键），加载崩溃。

修复前 GUI 的 `except Exception` 会把异常原样写进状态栏 → 用户看到的是裸 `'enc_p.emb_phone.weight'`，
无任何"这模型不能用/请换一个"的提示 → 体验即"打开即失败/加载失败"。
同理会命中任何缺关键键 / 结构异常的 .pth（自训导出不完整、旧格式、判别器等）。

## 2. 修复 diff（`runtime/realtime_gui.py`）

所有改动**仅作用于 GUI 层**；`RealtimeVC / vits / torch_compat / scan_models 路径语义`全部不动，
有效模型加载路径完全不变。

### 2.1 新增：`ModelLoadError`、`SYNTH_MARKER_KEY`、`_probe_synth_like`、`friendly_model_error`（L135-221）

- **L135 `ModelLoadError(Exception)`**：加载失败专用异常，`str(e)` 即用户可读中文文案。
- **L139-141 `SYNTH_MARKER_KEY = "enc_p.emb_phone.weight"`**：TextEncoder 必备键，作"是否合成器"判定。
- **L144-181 `_probe_synth_like(path) -> bool|None`**：轻量预检。用 `torch_compat.load_pth_lazy`
  （只解 pickle 对象图元数据、**不读取 storage 字节** → 不爆内存、不拖慢）提取顶层权重键集合，
  判断是否含 `SYNTH_MARKER_KEY`。返回 `True`（合成器）/ `False`（可解析但明显非合成器，
  如判别器）/ `None`（损坏/非 .pth，不做判定）。任何异常收敛为 `None`，`finally` 中
  `close_lazy` 释放 zip 句柄。
- **L184-221 `friendly_model_error(e, model_path) -> str`**：异常→中文文案。按类型分派：
  - `KeyError` → 缺关键权重（判别器/不完整导出/旧格式）；
  - `ValueError`/`IndexError` → 权重结构/格式异常；
  - `torch_compat.TorchCompatError` → 非有效 .pth；
  - 其它异常 → 保留原始信息兜底，绝不静默。

### 2.2 设备模式 `_prepare_and_run`（原 L599-632 → 现 L690-733）

- `pipe = _build_pipeline()` 不变；仅把 `pipe.warmup()` 包一层：
  ```python
  try:
      load_s = pipe.warmup()
  except Exception as e:                      # 模型加载异常 → 用户可读文案
      raise ModelLoadError(friendly_model_error(e, pipe.model_path)) from e
  ```
- 外层新增 `except ModelLoadError as e: self.running=False; self._fail_msg=str(e)`。
- `finally: self._busy=False` 与按钮恢复（主线程 `_tick` 0b/0c，P-RT-004）**原样保留**。

### 2.3 文件模式 `run()` 闭包（原 L889-902 → 现 L889-907）

- 同样给 `pipe.warmup()` 包 `ModelLoadError` 转换；`except ModelLoadError` 写 `_fail_msg`。

### 2.4 显示名预检标记

- `_model_map`（L423 区域）：对每个 `.pth` 调 `_probe_synth_like`，返回 `False` 时显示名追加
  `（可能不是合成器）`。**只改显示名，路径与加载路径不变；预检不排除任何文件**。
- 默认选中逻辑改为 `startswith("f0G48k.pth")`（兼容带标记后缀）。
- `__all__` 追加 `ModelLoadError / friendly_model_error / _probe_synth_like`。

> 设计说明：`scan_models` 保持返回路径列表（向后兼容既有调用/测试）；预检在消费方
> `_model_map` 执行，同样满足"扫描时对非合成器做标注"，且不触碰扫描函数契约。

## 3. 友好错误文案（f0D48k 实测输出）

```
模型「f0D48k.pth」不是可用的合成器（缺少 enc_p.emb_phone.weight 等关键权重）。
它可能是判别器底模/自训导出不完整/旧格式权重，请选择正确的 .pth 合成器模型（如 f0G48k.pth）。
```

写入状态栏（`_fail_msg` → `_tick` 的用户可读展示），而非裸 `KeyError`。

## 4. 三场景实测（无头：`RealtimePipeline` + `_prepare_and_run` 状态机模拟）

> 无显示/键盘驱动可行性的替代说明：无头 CI 无法实例化 `Tk`（`RealtimeGUI.__init__` 会
> `tk.Tk()`），故 GUI 路径用 `object.__new__(RealtimeGUI)` 构造轻量实例直接调用真实
> `_build_pipeline/_prepare_and_run/_model_map`（零 Tk 依赖）；模型加载链路用真实
> `RealtimePipeline.warmup()`。脚本：`_tmp/gf_gui_model_precheck.py`，结果 19 项断言全 PASS。

| # | 场景 | 结果 |
|---|------|------|
| 1 | 预检 `_probe_synth_like` | f0D48k→`False`（0.01s）；f0G48k/gan1/extract_test/merge_test/savee_test→`True`（0.01-1.4s） |
| 2 | 显示名标记 | `f0D48k.pth（可能不是合成器）` 带提示；其它无提示；路径映射完整不排除文件 |
| 3 | **f0D48k 加载** | 裸异常 `KeyError: 'enc_p.emb_phone.weight'` → `friendly_model_error` 输出上述中文文案，**不崩溃** |
| 4 | **GUI 状态恢复** | `_prepare_and_run` 后 `_busy=False`、`running=False`、`_fail_msg`=友好文案（`finally`/`_tick` P-RT-004 语义复用） |
| 5 | 正常模型回归 | f0G48k：load=3.0s、out_sr=48000、block_out=12000 ✓；gan1_e50_s4100：load=1.8s、out_sr=40000、block_out=12000 ✓；extract_test：load=3.2s、out_sr=48000、block_out=12000 ✓ |

实测环境：Windows、Python 3.11.9、numpy 2.4.6；运行时 `[runtime.backend] 检测到 Vulkan 设备:
AMD Radeon Pro VII`（GPUWeights 实际启用，走 Vulkan 常驻权重路径）。

## 5. GUI 状态恢复验证说明

- 失败场景下 `_prepare_and_run` 的 `except ModelLoadError` 置 `running=False`，`finally` 置
  `_busy=False`（与 P-RT-004 既有骨架一致，未改动）。
- 按钮可用性由主线程 `_tick` 的 0b/0c 分支恢复：`_busy=False` 且 `running=False` 时
  `_start_btn/_file_btn` 解除禁用 —— 该逻辑本次未改动，故障模型失败后仍可重新选择其它模型
  继续加载。
- 验证方式：状态机模拟（上表场景 4 断言 `_busy/running/_fail_msg`）已在无头环境确认；
  完整 Tk 交互需在有桌面会话的实机上最终人工确认（注：本机为 Radeon Pro VII 实机，已探测到
  Vulkan 设备，可后续冒烟）。

## 6. 红线核对

- ✅ 未 git commit
- ✅ 有效模型（f0G48k / gan1_e50_s4100 / extract_test）加载路径零改动，回归通过
- ✅ 预检用 `load_pth_lazy` 只读键清单，不物化张量 → 不爆内存；`close_lazy` 释放句柄
- ✅ 无显示环境可验证（无头 RealtimePipeline 模拟 + 状态机）
- ✅ 改前已 read 目标行原文；临时脚本置于 `_tmp/`