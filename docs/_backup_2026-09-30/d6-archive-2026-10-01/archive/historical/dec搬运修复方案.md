> 已归档至 docs/archive/historical/，归档日期 2026-09-26，原因：1.0 规划体系重建。

> 已合并至 [docs/T1.1-引擎grid分段.md](../T1.1-引擎grid分段.md)。本文件为归档历史，内容不再更新。

# dec 搬运修复方案（基线最大头，待用户放行后执行）

> 依据：docs/RVC-Vulkan-性能基线-v1.md（A-G+扩展）：**12s pm GPU busy 仅 7.3%，dec 逐级回退的级间搬运占 12s 总搬运 ~90%（2.40GB up/1.36GB dn）**；块≥10s 时 dec resident 因高级别 ups/ResBlock 超 GRID 上限（16.7M 点）整段回退逐级 → 每级 download/upload 大张量。**预期：12s pm 16→~10s、150s pm 131.6→~70s（正常频率口径）**。

## 根因（实测）
- dec resident 路径（vits.py `_dec_resident_forward`，26e83b9）单 runner 一次 commit、级间 BatchTensor 流转免下载——**仅当每级 conv_t1d/conv1d 输出 ≤ _GRID_POINTS_MAX 时可用**。
- 12s 块：ResBlock conv 输出 21473280 点 > 16.7M → resident 抛 `vulkan_batch_too_large` → forward 回退逐级 batch（`_dec_ups_batch` 每级独立 commit）→ **每级下载+重传**（级间 numpy 往返）→ 4 级 ups + 10×ResBlock ≈ 2.4GB up / 1.36GB dn。
- 既有的部分缓解（已生效，不冲突）：ups 超限本级降级 `_dec_ups_single`（P1-7，26e83b9 后）+ ResBlock 超限时间维切分（钥匙 #90）——但 **resident 整体超限时仍整段回退逐级**（逐级路径每级有传输）。

## 修复方案（三选，推荐 ①）

### 方案① resident 高级别超限 → 仅该级降级（保持其余级驻留）【推荐】
- 在 `_dec_resident_forward` 录制循环中，对每级 ups/ResBlock 的 conv_t1d/conv1d **预检输出点数**（oL 可算：B×C_out×oL）；
- 超限级：**该级输入 x 先 commit 已录制部分并下载 x（numpy）→ `_conv_t1d_split_gpu`/`_conv2d_split` 时间维切分 GPU 计算 → 结果上传回新的 BatchTensor → 同级后续（ResBlock）继续录进同一 runner**——仅超限级有一次 x 下载+结果上传，其余级保持 BatchTensor 流转免传输；
- 实现点：`_dec_resident_forward` 的 ups 循环（vits.py ~1049-1063）与 ResBlock 段——拆出"该级 GPU 切分"分支；需要 BatchRunner 支持"中途 commit 再续录"（commit 后 `_ensure_begin` 自动开新批次——**已支持**，26e83b9 有 `br.commit()` 后继续 add 的先例）；
- 验证：12s/150s pm 端到端 + stats（up/dn 应大幅降）+ 输出 maxdiff=0（同 kernel 同参数）。

### 方案② 逐级 batch 路径 → 多级共享 runner 驻留（resident-lite）
- 改 `_dec_ups_batch`/_resblocks_batch 调用链：4 级 ups/ResBlock 合一个 runner，级间 BatchTensor 流转（超限级用 split 切分），只在 dec 末尾下载一次——避免"每级一个 runner 的传输"；
- 工作量中等（dec forward 的逐级分支整合），与方案① 思路一致但改逐级路径本身。

### 方案③ 提高 _GRID_POINTS_MAX（引擎侧）
- 引擎 grid 上限由 dispatcher 的 WorkGroupID 范围决定（65535×256）；conv2d/conv_t1d 已时间维切分（977b29e 修复）——超限时自动切分。理论上可放宽（上限是硬件 grid 限制，不能无限）。**不推荐**（治标）。

## 风险与验证
- **数值**：切分路径与 resident 同 kernel，maxdiff 应 0（确认切分边界列对齐——977b29e 已修）；
- **显存**：级间驻留增加 GPU 峰值（基线 1.35GB/16GB，余量大）；
- **验证清单**：2s/12s/150s pm 前后（应 10s/150s 显著降）；`vulkan_ops.stats_snapshot()` up/dn（12s 应 <100MB）；RVC_TS GPU busy%（应升）；完整回归 10 套件。

## 完成定义
- 12s pm：16→~10s（±2s，节能模式口径）；150s：131.6→~70s（正常频率口径）；
- 12s up/dn：2.4GB/1.36GB → <200MB；
- 数值 maxdiff=0、回归全绿、存档、文档基线更新。


## 附：方案①实施步骤（放行后照此执行）

### 改动文件：runtime/models/vits.py（+ runtime/vulkan_ops.py 若需 split 辅助）
1. 定位 dec resident 录制循环：`_dec_resident_forward`（vits.py ~1012-1100）：ups 循环（~1049-1063：`up = br.conv_transpose1d(...)`）与 ResBlock 段（~1096 `br.add_inplace(up, src)` 前）。
2. 预检函数：对每级 ups 算 `B*C_out*oL`（oL=(L-1)*stride -2*pad + dil*(K-1) + output_padding +1，L=x.shape[2]）；ResBlock conv 同理（oL≈L）。超 `_GRID_POINTS_MAX`（vulkan_ops._GRID_POINTS_MAX）→ 标记该级"超限"。
3. 超限级处理（关键，保持驻留）：
   - a) `br.commit()`（提交已录制部分；BatchRunner 支持 commit 后继续 add——26e83b9 先例）
   - b) `x_np = x.numpy()`（下载该级输入——仅此一次）
   - c) 用 `vulkan_ops._conv_t1d_split_gpu(ctx, x_np, wn, b_arr, stride, padding, ...)` 或 `_conv_t1d_opt`（单次，内部时间维切分 GPU）算 `up_np`；ResBlock 超限同理 `_resblocks_batch` 已有时间维切分（钥匙 #90 的 dec forward 处理——resident 内复用该逻辑）
   - d) `x = br.copy(up_np)`（上传回 BatchTensor）→ 继续后续级录制（保持驻留）
4. 非超限级：照旧录制（BatchTensor 流转，零传输）。
5. 开关：可加环境变量 `RVC_DEC_RESIDENT_SPLIT=0` 关闭（默认开），保留现有回退链（超限路径异常仍回退逐级）。

### 验证（放行后）：
1. `tools/_t_verify_dec.py`（若 tools 被清则现写）：12s pm 端到端 + stats（目标 <11s / up+dn<200MB，基线 14.6s/3.8GB）
2. 150s pm（正常频率目标 <75s；节能模式会慢，用相对提升判断）
3. 数值：2s/12s 输出 maxdiff=0（同 kernel）
4. 回归：`python tools/run_all_tests.py`（10 套件）
5. 提交：`fix(P2): dec resident per-level degrade on over-limit (keep residency, cut 90% transfer)`

### 风险预案
- 若 add_inplace/级间流转在混合路径（部分级驻留+部分级切分）出错 → 回退逐级路径（现有），保持可用；
- 显存：级间驻留峰值 ↑（基线 1.35GB/16GB 余量大）。


## 附：方案①实现草稿（直接粘贴用，放行后按注释插入 vits.py）

### D1. ups 超限级降级（_dec_resident_forward 的 ups 循环内，vits.py ~1071-1098）
在 `for i in range(self.n_ups):` 循环内、`up = br.conv_transpose1d(...)` 之前插入预检+降级：

```python
                x = br.leaky_relu(x, 0.1)
                up_base = f"dec.ups.{i}"
                wn = self._wn.get(up_base + ".weight")
                if wn is None:
                    wn = _deweight_norm(w[up_base + ".weight_v"],
                                        w[up_base + ".weight_g"])
                # P1-9 方案①：预检 conv_t1d 输出点数，超限则本级降级单次切分
                if x.shape[0] * 512 * self._ups_ol(i, x.shape[2]) >                         vulkan_ops._GRID_POINTS_MAX:
                    br.commit()                    # 提交已录制部分（可续录）
                    x_np = x.numpy()               # 该级输入下载（仅一次）
                    har_np = har_t.numpy()         # noise 输入下载（仅一次）
                    y_np = self._dec_ups_single(i, x_np, har_np, up_base, wn)
                    x = br.copy(y_np)              # 上传回 BatchTensor（后续级驻留）
                    # 跳过本级的 src/add（_dec_ups_single 已含）；ResBlock 段照常
                    src = None
                if src is not None:  # 非超限：原录制逻辑（up/src/add）...
```
（需要辅助 `_ups_ol(i, L) = (L-1)*rate - 2*pad + (K-1) + 1`，rate/kernels 取 cfg。）

### D2. ResBlock 超限降级（ResBlock 段 vits.py ~1105 前）
在 `for rb in self.resblocks[...]` 前预检（B*C_out*oL 近似 L 估算）；超限：
```python
                if x.shape[0] * max(x.shape[1], 768) * x.shape[2] >                         vulkan_ops._GRID_POINTS_MAX:
                    br.commit()
                    x_np = x.numpy()
                    rbs = [self.resblocks[i * self.num_kernels + j]
                           for j in range(self.num_kernels)]
                    rb_outs = self._resblocks_batch(i, x_np, rbs)  # 含时间维切分(钥匙#90)
                    x_acc = rb_outs[0]
                    for o in rb_outs[1:]:
                        x_acc = x_acc + o
                    x = br.copy(x_acc / self.num_kernels)
                    continue  # 跳过本级的 resident ResBlock 录制
```

### 验证（放行后）
- tools/_t_verify_dec.py（现写）：12s pm + stats（目标 <11s / up+dn<200MB）
- 150s pm：正常频率 <75s
- 数值 maxdiff=0（同 kernel）；回归 run_all_tests.py；提交+存档。
