# GF：设备侧 40k 模型"奇怪声音"根因与修复（块边界瞬态）

- 日期：2026-09（本会话）
- 模型：gan1_e50_s4100.pth（40k，upp=400）/ f0G48k.pth（48k，upp=480）
- 输入：`校验\切片\输入原音频_0-30s.wav` 前 10s（20 块 × 0.25s）
- 环境：AMD Radeon Pro VII（Vulkan 后端）；固定推理 seed=42（`RVC_FIXED_SEED=42`）保证可复现

---

## 1. 根因细化（读码确认瞬态所在层）

### 1.1 Lead 假设逐条验证

| 假设 | 结论 |
|---|---|
| ① resample(40000→48000) 滤波器启动瞬态 | **排除**。`runtime/dsp/resample.py` `resample` 为无状态纯函数：linear 法 = `np.interp`（L80-89），无滤波器、无启动瞬态；每块网格恒定（n_in 恒 10000 → linspace 恒定）。 |
| ② _SPLICE 拼接后外部再 resample 使边界错位 | **部分成立，但方向相反**：resample 只是把 40k 域的拼接伪影**保真传递**到 48k，未引入新错位。 |
| ③ resample 无状态 → 块边界相位不连续 | **排除**。边界处**对齐相邻差分**（\|s[pos-1]-s[pos]\|）修复前后逐位相同（见 §3），网格/相位不是跳变源。 |

### 1.2 真正的瞬态来源：`RealtimeVC._process_one_block` 8a 的"覆盖复制"（`runtime/realtime.py` L355-365）

- 每块 vits 独立合成（激励相位从窗口起点重新累积、噪声独立生成——`vits.py _make_noise`，RealtimeVC 调用 `infer` 未传 seed → 每次随机）。
- 为保块边界值连续，8a 用**上一块输出尾帧整段覆盖本块开头 N 样本**：
  ```python
  _SPLICE_NSAMP = max(16, int(round(64 * self.upp / 480)))   # 40k → 53，48k → 64
  if self._prev_out_tail is not None:
      n = min(_SPLICE_NSAMP, out16.size)
      out16[:n] = self._prev_out_tail[:n]   # ← 整段复制
  ```
- **后果：时间回绕伪影**。40k 域拼接流中，块 N+1 开头 53 样本 = 块 N 尾 53 样本**逐点复制**（实测 native 40k 内容重复检测 diffmax=0，即逐位相同）→ 每 0.25s 把上一块最后 1.3ms 波形**重复播放一遍**（时间倒退）。听感 = 周期性"结巴/卡嗒"，且值连续、幅度跳变微小 → **音色符合但怪声不断**，与用户实测完全吻合。
- 48k 域（dev 路径）：40k 复制区经 resample 后为"近似复制"（内容重复检测 2679/32768≈0.08，仍强相关）。
- **注意**：此伪影在 native 40k 与 dev 48k 两条路径**同样存在**（同一引擎），非 dev 独有。

### 1.3 关于 Lead 的 diff=17553 指标（gui_diag_deep.log）

- 该指标 = `|outs[i][:128] - outs[i-1][-128:]|` **逐点错位相减**，两个 128 样本窗口时间相距 2.67ms@48k（3.2ms@40k）——度量的是**信号自身在 2.67ms 内的斜率**，对爆破音/清辅音自然很大，**不是边界不连续**。
- 佐证：native 路径同样错位差分达 20334（Lead 脚本未对 native 计算 diff，故误判"native 无问题"）。
- 修正指标（对齐相邻差分 + 边界±64 窗 + 内容重复检测）见 §3。

---

## 2. 修复 diff（`runtime/realtime.py` 8a，L355-379）

覆盖复制 → **交叉淡化**（仅 40k/32k，即 `out_sr != 48000`；48k 保持原覆盖逻辑逐位不变）：

```diff
-        # 用上一块输出尾帧覆盖本块开头 N 样本…保证拼接处连续。
+        # 把上一块输出尾帧与"本块开头 N 样本"做交叉淡化：位置 0 值 = 上块
+        # 尾帧首值（拼接处连续），N 样本内线性过渡到本块独立合成值。
+        # GF 修复：原"整段覆盖复制"每块边界把上块最后 1.3ms 波形重复播放
+        # （时间回绕伪影，实测块 k+1 头 N 样本与块 k 尾 N 样本逐点相同），
+        # 听感为周期性"结巴/卡嗒"——与用户实测"奇怪声音但音色符合"吻合。
+        # 48k 模型（out_sr==48000）路径保持原覆盖逻辑，逐位零改动。
         _SPLICE_NSAMP = max(16, int(round(64 * self.upp / 480)))
         if self._prev_out_tail is not None:
             n = min(_SPLICE_NSAMP, out16.size)
-            out16[:n] = self._prev_out_tail[:n]
+            if self.out_sr is not None and self.out_sr != 48000:
+                ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)
+                f = out16[:n].astype(np.float32)
+                out16[:n] = (
+                    self._prev_out_tail[:n].astype(np.float32) * ramp + f * (1.0 - ramp)
+                ).astype(np.int16)
+            else:
+                out16[:n] = self._prev_out_tail[:n]
         self._prev_out_tail = out16[-_SPLICE_NSAMP:].copy()
```

要点：
- 位置 0 值 = `prev_tail[0]`（与原覆盖相同）→ **边界对齐差分逐位不变**（实测 diff=0）。
- 53 样本内 ramp 1→0：从"全上块尾"平滑过渡到"全本块真实合成值"，**不再整段复制**。
- 48k（`out_sr==48000`）走 else 原逻辑 → **逐位零改动**（git diff 可见分支等价）。
- 不改 vits.py/推理核心/模型精度；`_prev_out_tail` 仅 realtime.py 自用，无其它依赖。

---

## 3. 前后差分对比（seed=42 固定，Vulkan 后端）

### 3.1 gan1 40k（dev=process_block 设备路径 / native=process_block_native）

| 指标 | old（覆盖）dev48k | new（淡化）dev48k | old native40k | new native40k |
|---|---|---|---|---|
| 边界对齐差分 max | 5419 | **5419**（不变） | 5419 | **5419**（不变） |
| 边界对齐差分 mean | 562.6 | 562.6 | 563.5 | 563.5 |
| 边界对齐差分 P50 | 5 | 5 | 6 | 6 |
| 边界±64 窗 max | 5419 | 6927* | 8104 | 9544* |
| 内部基线 max | 9457 | 9457 | 11762 | 11762 |
| **内容重复检测 diffmax**（头N vs 尾N） | 2679（近似复制） | **12063（无复制）** | **0（精确复制）** | **11852（无复制）** |
| 逐位差异样本 | — | 818/240000（0.34%，仅块头 64） | — | 690/200000（0.34%，仅块头 53） |
| 块尾/位置0 逐位 diff | — | **0** | — | **0** |

\* 边界±64 窗 max 略升：窗内包含淡化过渡的中间值（53 样本斜坡斜率 = (真实值-上块尾值)/53），该值仍与内部基线同量级（<11762），且为**平滑线性过渡**（无硬跳变）；窗 max 的差异来自 seed=42 下个别爆破音边界。

结论：**边界连续性（对齐差分）逐位保持**；**回绕伪影消除**（内容重复 0→11852）；差异仅限每块头 53/64 样本的淡化区（0.34% 样本）。

### 3.2 48k 回归（f0G48k）

| 指标 | old | new |
|---|---|---|
| dev48k 逐位 diff | — | **0 / 240000（全部相同）** |
| native48k 逐位 diff | — | **0 / 240000（全部相同）** |
| 边界对齐差分 max | 3230 | 3230 |
| 内容重复检测 | 0（64 样本精确复制，回绕伪影仍在，保留原行为） | 0 |

**结论：48k 路径逐位零改动、零回归**（out_sr==48000 分支与原代码等价）。

### 3.3 边界波形对照（native 40k，块 0→1 边界，尾 6 + 头 70 样本）

- old（覆盖）：`…6, 5, 2, 3, -1, 1, 1, 2, 3, 3, 6, 4, 2, 0 | 5, 5, …` —— 复制区呈小幅回绕震荡后接入新内容。
- new（淡化）：`…7, 8, 8, 7, 8, 7, 7, 6, 6, 6, 6, 6, 5, 4, 5, 5, 5, …` —— 平滑单调过渡，无回绕震荡。

---

## 4. 渲染耗时

| 路径 | 修复后耗时/块（Vulkan 后端） |
|---|---|
| gan1 dev（process_block） | ≈1246.6 ms |
| gan1 native（process_block_native） | ≈1361.9 ms |
| f0G48k dev | ≈1141.0 ms |

- 耗时大头为 hubert+f0 推理与 Vulkan 调度，与 8a 无关。
- 8a 改动仅每块 53 样本的 float32 乘加（<0.1 ms），**耗时无实质变化**。

---

## 5. 输出产物

| 文件 | 说明 |
|---|---|
| `_tmp/gf_fix_gan1_dev48k.wav` | 修复后设备侧 48k 输出（40k 模型） |
| `_tmp/gf_fix_gan1_native40k.wav` | 修复后原生 40k 输出（40k 模型） |
| `_tmp/gf_reg_f0G48k_dev48k.wav` | 48k 模型设备侧回归输出 |
| `_tmp/gf_cmp_old_gan1_dev.wav` / `_tmp/gf_cmp_new_gan1_dev.wav` | 同 seed 对照（dev48k） |
| `_tmp/gf_cmp_old_gan1_nat.wav` / `_tmp/gf_cmp_new_gan1_nat.wav` | 同 seed 对照（native40k） |
| `_tmp/gf_cmp_old_f0G48k_dev.wav` / `_tmp/gf_cmp_new_f0G48k_dev.wav` | 同 seed 对照（48k 回归） |
| `_tmp/gf_boundary_diag.py` / `gf_boundary_verify.py` / `gf_fix_compare.py` / `gf_cmp_verify.py` | 诊断/对照脚本 |
| `runtime/realtime.py` | 修复文件（8a 交叉淡化，L355-379） |

## 6. 遗留建议

- 48k 模型（upp=480）8a 仍为覆盖复制（64 样本@48k 回绕伪影），按任务红线保持零改动；若日后用户报告 48k 设备模式同类怪声，将淡化条件放开到全部采样率（一行改动：去掉 `out_sr != 48000` 判断）即可。
- Lead 的 diff=17553 指标建议废弃（错位窗口度量的是信号斜率）；后续用"边界对齐相邻差分 + 内容重复检测"评估拼接质量。
