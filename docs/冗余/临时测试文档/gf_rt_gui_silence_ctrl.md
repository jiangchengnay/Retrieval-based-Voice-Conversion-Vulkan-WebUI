# GF：实时 GUI 静音门参数控件（静音阈值 / 静音判定时长）

**日期**：GF 轮次  
**范围**：`runtime/realtime_gui.py`（GUI 控件 + `RealtimePipeline` 透传）、`runtime/realtime.py`（公开生效值只读属性）。未触碰 `vits.py`，无 git commit。

---

## 1. 控件说明（GUI「模型 / 变声参数」面板新增 1 行 ×2 控件）

在 `frm_cfg` 第 4/5 行（采样率行下方）新增：

| 控件 | 类型 | 范围 | 默认 | 显示 |
|---|---|---|---|---|
| 静音阈值 | 滑块（`tk.Scale` 刻度 1..20） | RMS 0.001~0.020（≈ -60 ~ -34 dBFS） | 刻度 4 = RMS 0.004（≈ -48 dB） | 右侧标签实时换算：`≈-48 dB (RMS 0.004)` |
| 静音判定 | 下拉（`ttk.Combobox`） | 0.5s / 0.75s / 1.0s / 1.5s（= 2/3/4/6 块 ×0.25s） | 0.75s (3 块) | `0.75s (3块)` |

语义（对齐 R3/R4 状态机）：块 RMS ≤ 静音阈值 = 「静音候选」；语音态内连续低能量块数 ≥ 静音判定时长对应块数（真正静音）才切静音并输出零；词间/换气/辅音间隙的短停顿 **不切断**。控件变更在下次「开始」/「文件流式模式」构建管线时生效（实时中途不动，符合预期设计）。

dB 换算公式：`dB ≈ 20·log10(RMS)`（0.001→-60 / 0.004→-48 / 0.020→-34）。

## 2. 透传链（文件:行号）

```
GUI 控件（realtime_gui.py）
  ├─ 静音阈值滑块 self._sil_thr_scale :L606（回显 self._sil_thr_lbl :L613，回调 _on_sil_thr :L748）
  ├─ 静音判定下拉 self._sil_dur_cb    :L625（变量 self._sil_dur_var :L624）
  ├─ 控件常量（范围/选项/默认）        :L114-125
  ▼
RealtimeGUI._build_pipeline（读控件值 :L717-718，按 0.25s/块把秒→块数）
  │   silence_thresh = 刻度×0.001；silence_blocks = round(秒/BLOCK_SECONDS)
  ▼
RealtimePipeline.__init__（新参数 :L294-295，镜像 self :L315-316，透传 :L324-325）
  ▼
RealtimeVC.__init__（R3/R4 已有参数 silence_thresh/silence_blocks，:L158-159）
  │   合并规则（realtime.py :L189-202）：显式参数 > 环境变量 > 内置默认
  │   → self._sil_close / self._sil_need（状态机实际使用）
  ▼
生效只读镜像（GF 新增，realtime.py :L227-238）
  RealtimeVC.silence_thresh / silence_blocks（property，测试/回显用）
```

## 3. 默认值与优先级

- **GUI 默认**：阈值 0.004（≈-48 dB）、判定 0.75s（3 块）——与 R3/R4 引擎内置默认完全一致。
- **优先级**（全链路一致，沿用 RealtimeVC 现有规则，未改动）：`显式参数（GUI 控件值） > 环境变量 RVC_RT_SILENCE_THRESH / RVC_RT_SILENCE_BLOCKS > 内置默认 0.004 / 3`。GUI `_build_pipeline` 总是传显式值（滑块/下拉当前值），故 GUI 面板可覆盖环境变量——这正是「判定权交给用户」的目标。

## 4. 实测（`_tmp/gf_rt_gui_silence_ctrl_verify.py`，.venv Python 3.11.9）

运行环境探到 Vulkan 后端 AMD Radeon Pro VII（本机）。

### 4.1 透传（PASS）
`RealtimePipeline(MODEL48, silence_thresh=0.010, silence_blocks=4)` →
`pipe.silence_thresh=0.01 / pipe.silence_blocks=4`；
`vc.silence_thresh=0.01 / vc.silence_blocks=4`（生效镜像一致）。

### 4.2 默认回归（PASS）
不传参数 → `vc.silence_thresh=0.004 / vc.silence_blocks=3`（与 R3/R4 默认一致）。

### 4.3 环境变量优先级（PASS）
- 仅设 `RVC_RT_SILENCE_THRESH=0.010 / RVC_RT_SILENCE_BLOCKS=6`、不传参数 → vc=0.01/6（env 生效）；
- 同时显式传 (0.002, 2) → vc=0.002/2（显式参数优先）。

### 4.4 词间停顿回归（PASS）
R4 wordgap 场景：语音 0.5s + 停 0.3s + 语音 0.5s + 停 0.4s + 语音 1s（2.7s=11 块，f0G48k.pth / rmvpe，默认参数不做任何覆盖，`thresh=0.004 blocks=3` 生效值确认）。
逐块输出（out_rms 全 >0，停顿块 blk02/05/06 弱化但照常合成、不切零）：
`blk00-10: 4408/4818/316/1657/1872/343/163/2028/4954/3759/1200`
断言：切换 `sil_enter_count=0 / sil_exit_count=0`（0.3s/0.4s 停顿不切断）；11 块长度均 = 12000（契约）；最长连续零段 = 4 样本（远小于 0.125s=2000 样本）。**PASS，R4 回归不变**。

### 4.5 GUI 构造（PASS，无头断言，未 mainloop）
`tk.Tk() + RealtimeGUI(root)`（`root.withdraw()`，构造后立即 `root.destroy()`）：
- 新控件存在：`_sil_thr_scale / _sil_thr_lbl / _sil_dur_cb / _sil_dur_var`；
- 默认值：阈值刻度=4（文案 `≈-48 dB (RMS 0.004)`）、时长 `0.75s (3块)`；
- dB 文案换算：刻度 1→`≈-60 dB (RMS 0.001)`、20→`≈-34 dB (RMS 0.020)`；
- **全链路**：滑块 set(10)+下拉 set("1.0s (4块)") → `_build_pipeline()` → `pipe=0.01/4` 且 `vc=0.01/4`。

**快速项合计：10/10 PASS。**

## 5. 结论

GUI 已具备静音门两个可调控件且全链路透传生效；默认值/优先级与 R3/R4 引擎语义完全一致；词间短停顿不切断回归保持（wordgap48 PASS）；GUI 无头构造 + 取值断言通过。用户实测痛点「静音判定灵敏度不可控」已解除：阈值（-60~-34 dB）与判定时长（0.5~1.5s）均可调，判定权交给用户。