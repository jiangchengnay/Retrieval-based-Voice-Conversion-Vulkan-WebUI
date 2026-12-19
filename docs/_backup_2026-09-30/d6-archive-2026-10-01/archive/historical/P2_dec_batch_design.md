> 已归档至 docs/archive/historical/，归档日期 2026-09-26，原因：1.0 规划体系重建。

# P2：VITS 声码器（dec / GeneratorNSF）多块批量推理设计

状态：设计定稿（实现进行中）
对应：用户清单第 10 项"所有片段一起送入声码器"；150s 推理 131.6s 中 dec 段仍是大头。

## 目标

- 将 pipeline 块循环中逐块的 `net_g.infer`（每块一次完整 vits 推理，dec 为其中一大段）
  改为：各块先"准备 dec 输入"（enc_p + flow + SineGen 预推进，逐块、只含 numpy/轻量 GPU），
  再一次性 `decode_batch` 合并全部块的 GeneratorNSF（GPU 批量），最后逐块裁剪拼接。
- 无 padding 按块展开（同 HuBERT 批量 d66f858 模式）：各块按自身长度独立录制
  dispatch，同 kernel 同参数 → 与逐块路径逐位一致（目标 maxdiff=0）。
- 性能：150s 端到端从 131.6s 下降（dec 段目标 -30%+），GPU 占用提升。

## 方案

### 1. 入口（runtime/models/vits.py，SynthesizerTrn）

- `prep_dec(phone, pitch, nsff0, sid, seed=None, skip_head=None, return_length=None,
  phone_gpu=None) -> dict`
  复刻 `_infer_partial` 的第 1~5 步（g / enc_p 全量 / flow 段 / z 段切片 / 相位预推进 /
  ns 切片），**不执行 dec**，返回该块 dec 所需全部输入：
  `{z_seg [1,192,n_seg], nsff0_seg [1,n_seg], ns_seg [1,n_seg*480,1], off [1,n_seg,1],
   s0 (采样点偏移), n_out (=return_length*480)}`。
  数值与 `infer(skip_head, return_length)` 中 feed 给 `dec.forward` 的输入逐位一致
  （同一段 numpy 计算）；`g` 由 sid 在 batch 侧统一计算（各块同一 sid）。
  - 全量模式（skip_head=None）也支持：返回整段 z 等，`s0=0, n_out=P*480`。

- `decode_batch(prep_list) -> list[ndarray]`
  对各块 prep 做合并 dec。内部调 `_GeneratorNSF.decode_batch(z_list, f0_list, ns_list,
  off_list, g)`（分割 z/nsff0/ns/off 后按块喂 batch），返回各块波形 `[1,1,480*n_seg]`。
  任一步骤异常（含 `vulkan_batch_too_large`）→ `_GeneratorNSF.batch_ok=False` 的块回退
  逐块 `dec.forward`（数值与现状完全一致），整体不抛错（pipeline 侧"异常自动回退逐块"）。
  - numpy 后端（`_weights.enabled=False`）→ 直接逐块 `dec.forward`（行为与现状一致）。

### 2. 批量 gen（runtime/models/vits.py，_GeneratorNSF.decode_batch）

新方法 `decode_batch(z_list, f0_list, ns_list, off_list, g)`，内部一个
`BatchRunner`（`vulkan_batch_too_large` / 其它引擎异常 → 逐块回退）：

```
har_list = [self._sine_gen(f0_b, ns_b, seg_offsets=off_b) for b in range(N)]  # numpy
cond 融合进 conv_pre bias（同 _dec_resident_forward；g 为 None 时纯 bias）
br.upload har_list（每块一次 copy → BatchTensor，noise 各级复用）
conv_pre：N 次 conv1d（b=0..N-1，各块独立 [1,192,L_i]）→ 一次 commit(async)
for i in range(n_ups):
    for g0 in range(0, N, _DEC_BATCH_MAX_BLOCKS):     # 组内 dispatch ≤ 384
        for b in group:  # 每块完整录制本级（同 _dec_resident_forward 结构）
            lrelu(级入口) → conv_t1d(ups) → tensor_done(级入口)
            + conv1d(noise) → add_inplace → tensor_done(noise)
            3 个 ResBlock（copy/lrelu/conv1/lrelu/conv2/add_inplace + tensor_done 链）
            acc add_inplace ×2 → mul_inplace(·, thirds)
        commit(async_=self._dec_async); br.wait()     # 组间 wait：本地池复用安全
        # 组内 tensor_done 回收 buffer 同 commit 内复用（顺序安全）；
        # 级输出 x[b] 不 done（跨组/跨级流转，不回收不覆写风险）
尾部：lrelu(0.01) + conv_post ×N → 一次 commit(async) → 逐块 numpy() → tanh
```

- dispatch 预算：每块每级 = lrelu 1 + ups(conv_t1d+conv1d+add) 3 + ResBlock 3×
  (copy+lrelu+conv1+lrelu+conv2+add) 18×3=54 + 平均(add×2+mul) 3 = **61**；
  `_DEC_BATCH_MAX_BLOCKS = 6`（61×6=366 ≤ 引擎 recorder 384 上限，留 18 余量）。
  conv_pre（1/块）与尾部（2/块）阶段 N 远小于 384，不分组。
- 超限：单块若超过 `_GRID_POINTS_MAX`（B=1 与逐块相同）→ 整体回退逐块 forward
  （150s 块尺寸正常不触发；触发时保正确性、弃批量收益）。
- 数值：每块与 `_dec_resident_forward` / 逐级 batch 同 kernel 同参数 → 逐位一致。

### 3. pipeline（runtime/pipeline.py）

- 新开关 `RVC_DEC_BATCH_N`（默认 0=关；>0 启用并按该值分批）。
  仅 vulkan 后端 + `net_g` 暴露 `decode_batch` + `len(bounds)>1` 时启用。
- 块循环前（hubert 批量预取 feats 之后）：串行对各块跑"准备阶段"（feats 预取 →
  protect 备份 → 检索混合 → 插值 → pitchff 保护 → `net_g.prep_dec(...)`，
  **全量 dec 语义**（skip_head=None）——与逐块 `vc()` 的 infer 输入完全一致
  （z 全段 + 全量 cumsum 相位）→ 批量与逐块**逐位一致**（实测 maxLSBdiff=0）。
  `phone_gpu`（feats 常驻 buffer）传入 prep_dec，免 feats 重传。
  收集 prep 列表 → `decode_batch(prep_list)` → 每块整段波形 → run_block 同逐块
  裁剪 `[t_pad_tgt:-t_pad_tgt]`。任一异常 → 整体回退逐块 `vc()`（现状路径）。
- 说明：partial（skip_head）语义的目标段与"全量合成后裁剪"存在 T52 既有近似
  差异（实测 maxdiff~0.23，与本任务无关的既有状态），故批量路径**不用** partial；
  prep_dec/decode_batch 的 partial 参数仅保留 API 级支持（内部 use，数值与
  infer(skip_head) 逐位一致）。

### 3b. 性能实测（默认配置 x_center=38s → 2~4 块/150s）

| 场景 | 逐块 | dec 批量 | 差异 |
|---|---|---|---|
| 45s（2 块，pm） | 56.3s | 57.3s | +1.8%（批量≈持平） |
| 150s（4 块，pm） | 193.3s | 198.4s | +2.6%（批量略慢） |
| 150s dec 段 | infer 172s（enc+flow ≈66s，dec ≈106s） | prep_dec 66s + decode_batch 110s | 计算主导，批量无计算削减 |

结论：dec GPU 计算（conv_t1d+ResBlock）是主导，P1-6 resident 后每块已"级间
驻留、一次 commit"，批量仅省提交/上传固定开销——块数少（2~4）时收益 ≈0 且
引入 prep_dec 解耦开销。**默认 RVC_DEC_BATCH_N=0（关）为保守正确选择**；
批量能力面向多块场景（切块更细/超长音频），启用时数值逐位一致（maxdiff=0）。

### 4. 超限分组 / commit 策略（汇总）

| 阶段 | dispatch/块 | 组大小 | commit |
|---|---|---|---|
| conv_pre（含 cond 融合） | 1 | 全部 | async |
| 每级 ups+ResBlock+平均 | 61 | ≤6 块 | async + wait（组间） |
| 尾部 lrelu+conv_post | 2 | 全部 | async |

## 数值要求

- `decode_batch(prep_list)` vs 逐块 `dec.forward`：maxdiff=0（同 kernel 同参数，
  vulkan）；numpy 后端回退路径恒等。
- pipeline 端到端（45s / 150s）批量 vs 逐块：int16 完全一致或 ≤1 LSB。
- `tests_vits.py`：新增 N 块不等长批量 vs 逐块对照用例（vulkan 后端逐位一致、
  超限回退用例）；`tests_pipeline.py` 回归全绿。

## 性能目标

- 150s 端到端 < 131.6s（dec 段 -30%+）；45s 同步下降。
- GPU 占用提升（多块同时驻留）。

## 遗留

- enc_p/flow 仍逐块（enc_p 已有块内逐层 batch；flow 轻量）；进一步批量是后话。
- `RVC_DEC_BATCH_N` 默认 0=关（保守）；数值验证 + 基准通过后再评估默认开。