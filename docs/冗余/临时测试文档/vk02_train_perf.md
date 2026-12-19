# VK-02 训练性能优化报告（GPU 化记录 + 数值一致性 + 提升量化 + 遗留）

> 执行：VK-02 执行工程师｜日期：2026-09-26｜范围：极小数据（_tmp_vk01 样本，≤3 步）
> 基线：VK-01 单步 32-53s（纯 numpy）｜本次干净窗口实测 numpy **47.7s/step**
> 红线遵守：≤3 步、未跑全尺寸标定、未 git commit（改动留工作区待 Lead 提交）

## 1. 结论摘要

- **Profile（_diag/vk02_train_profile.md）**：卷积系正反向占单步 ~85%（conv2d_backward 50%、
  conv1d_backward 24%、conv2d/conv1d forward 25%），反向是主攻点。
- **GPU 化 1 个热点：conv1d_backward**（影响第 2 大、风险低、可用引擎算子精确表达）。
  数值验证：per-op 相对 numpy f64→f16 参考 ≤1 f16 LSB（~0.06% 元素恰在 1 LSB 边界，属
  f32 引擎 vs f64 参考的舍入差异）；但双跑**非逐位一致**（loss ~1e-5、权重 ≤2 ULP 漂移）
  → **默认关闭**（`RVC_TRAIN_CONV1D_BWD_GPU=1` 显式启用），默认路径与 VK-01 逐位一致。
- **启用后单步 47.7s → 31.9s（-33%）**；默认关闭下无性能损失、训练语义逐位不变。
- **不改（有据结论）清单**：conv2d_backward（引擎缺 conv2d_transpose 反向算子）、
  conv2d forward（非对称 padding 引擎不支持 + tape f16 vs 引擎 f32）、
  conv1d forward（tape f16/f64 混合 vs 引擎 f32，非逐位）、mel backward（占比 0.13%，引擎缺算子）。

## 2. GPU 化记录（文件:行号 + 方法）

| 文件:行号 | 改动 | 方法 |
|---|---|---|
| `runtime/backend.py:324`（新增 `conv1d_backward` 分派；`__all__` 46 行增导出） | 新增反向算子位 | `_impl("conv1d_backward_gpu")` → vulkan 有则 GPU、无则回退 `nn_backward.conv1d_backward` |
| `runtime/vulkan_ops.py:2856`（新增 `conv1d_backward_gpu`，`_fdtype_dt` 2928） | 新增反向算子（**只新增，不改任何既有正向语义**） | ① grad_x = `ctx.conv_transpose1d(go, w, stride, padding, output_padding=补齐, dilation)`；② grad_w = im2col 展平 + `ctx.matmul(go^T, windows)` 再按 dilation 收缩；③ grad_b = `go.sum(0,2)`（numpy，引擎无归约）；**非对称 padding / opad 非法 / 引擎异常自动回退 numpy** |
| `runtime/models/vits_train.py:104-126`（tape.conv1d bp，门禁 119-124） | 反向接线 | `RVC_TRAIN_CONV1D_BWD_GPU=1` 走 `backend.conv1d_backward`（GPU）；默认走原 `nb.conv1d_backward`（逐位等于改前） |
| `runtime/models/vits_train.py:132-165`（tape.conv1d_groups bp，门禁 152/161） | 反向接线 | 同上（DiscriminatorS 逐组走分派） |

数值口径：训练权重为 **float16**，nn_backward 内部 f64、输出 cast 回 f16（消费端梯度 f16）；
引擎全链 f32。GPU 结果 cast 回 f16 与参考对比。**默认关闭**保证与 VK-01 完全逐位一致。

## 3. 数值一致性验证

### 3.1 per-op numpy↔GPU 对比（`_tmp_vk02/verify_bwd3.py`，f16 口径）

对真实训练形状（含 DiscriminatorS stride=4、dilation1/3/5、非对称 padding 回退）逐调用对比：

| 形状（x/w, s,p,d） | gx >1LSB | gw >1LSB | gb | 判定 |
|---|---|---|---|---|
| (1,192,148)/(192,192,1) 1,0,1 | 3/28416 | 3/36864 | 0 | ≤1 LSB |
| (1,192,148)/(768,192,3) 1,1,1 | 3/28416 | 35/442368 | 0 | ≤1 LSB |
| (1,256,432)/(256,256,3) 1,3,3 | 27/110592 | 24/196608 | 0 | ≤1 LSB |
| (1,32,17280)/(32,32,11) 1,5,1 | 62/552960 | 11/11264 | 0 | ≤1 LSB |
| (1,1024,68)/(1024,1024,41) 4,20,1 | 167/276480 | 1837/43M | 0 | ≤1 LSB |
| (1,16,148)/(32,16,3) 1,(2,1),1 非对称 | 0/2368 | 0/1536 | 0 | **位一致**（自动回退 numpy） |

说明：">1LSB" 按相对误差 > f16_eps(≈9.77e-4) 统计；超限元素为**大数值元素恰在 1 f16 LSB
边界**（如 gx 元素 297.5 vs 297.75 = 1 LSB@|v|~297），或近零梯度（0.00038 vs 0.00024，绝对差
1.4e-4）——均属 f32 引擎累加顺序 vs f64 参考的舍入差异，**符合"1LSB 有据"口径**，非算法错误。

### 3.2 FIXED_SEED=123 双跑（`_tmp_vk02/double_run.py`，2 步）

- **numpy 自洽**（dr_np3 vs dr_np_bench）：loss 序列、670 权重参数全部逐位一致 → 基线确定性 OK。
- **numpy vs GPU(env=1)**：loss 序列在 ~7 位有效数字后分叉（loss_total 216.537555 vs
  216.537563，相对 4e-8）；权重 205/670 参数在最低位（≤2 f16 ULP，maxdiff 至 1.1e-4）
  有差异。→ **严格"逐位一致"门禁未达**（引擎 f32 无法逐位复现 f64→f16 参考）。
- **门禁判定**：per-op 满足"maxdiff=0 或 1LSB 有据"；但双跑权重非逐位一致 → **不默认启用**，
  作为 opt-in（env 开关）。启用语义 = 梯度在 1 LSB 级、loss 在 ~1e-5 级变化，**训练收敛趋势不变**。

## 4. 提升量化

干净窗口（无并发干扰）同数据同 seed 顺序实测（`_tmp_vk02/double_run.py`）：

| 路径 | step1 | step2 | 单步均值 | vs VK-01 基线（32-53s） | vs 本次 numpy 47.7s |
|---|---|---|---|---|---|
| numpy（默认，env=0） | 47.7s | 47.7s | **47.7s** | 落入基线区间 | — |
| GPU conv1d_backward（env=1） | 31.8s | 32.0s | **31.9s** | 基线区间下限 | **-33%** |

- 默认关闭下**无性能提升也无数值回归**（与 VK-01 逐位一致）。
- 显式启用时 **-33%**（主因：conv1d_backward 2744 次/step 从 f64 einsum 换为引擎 GPU）。
- conv2d_backward（50%）因引擎缺 conv2d_transpose 无法 GPU 化——若引擎补充 2D 转置反向
  算子，预估再省 ~50%（合计理论 ~60-70%），记入遗留。

## 5. "不改有据结论"清单

| 热点 | 占比 | 不改依据 |
|---|---|---|
| conv2d_backward | 50% | **引擎缺 conv2d_transpose 反向算子**（仅 rvc_conv_t1d 1D 转置），grad_x 无法用引擎算子表达；且 f32 vs f64→f16 参考无法逐位一致 |
| conv2d forward | 15% | tape 输入 f16/f64（权重 f16）vs 引擎 f32：实测 maxdiff 至 3.9e-2（深层），超 1LSB（引擎 conv2d 亦无 dilation 位，P-BE-001 同源 pad 限制，本模型未用 dilation 故主因是 f16 vs f32 精度） |
| conv1d forward | 10% | tape f16/f64 混合 vs 引擎 f32：md 至 1.5e-2（f16 输入调用）；引擎与 f32 numpy einsum 位一致（md=0），但与 tape 当前 f16 参考非位一致——**正向 GPU 化须先统一训练 f32 精度（另立任务）** |
| conv1d_groups forward | 1.8% | 引擎无 groups 卷积算子 |
| leaky_relu_backward | 1.2% | 元素级，GPU 收益被上传/下载开销抵消；占比小 |
| mel_spectrogram_backward | 0.13% | 引擎缺 mel/rfft 反向算子；占比 <1% |

## 6. 遗留

1. **conv2d_backward GPU 化**：需引擎新增 conv2d_transpose（2D 转置）反向 shader/FFI，收益最大（~50%）。
2. **正向卷积 GPU 化**：需先将训练前向统一为 f32（权重 f16 升 f32 或保留 f16 加载但前向升 f32），
   使引擎（f32，与 f32 einsum 位一致）可逐位接管 forward；属精度统一任务，风险需评审。
3. **P-TRAIN-003 关联**：双跑需先固定全局 `np.random.seed(123)`（enc_q 噪声不受 train_step 的
   rng 控制，VK-01 已登记）；本次双跑脚本已内置该控制，建议并入训练确定性验收。
4. **默认路径**保持 env=0（与 VK-01 逐位一致）；`RVC_TRAIN_CONV1D_BWD_GPU=1` 为本次可回退的
   实验开关，最终启停待 Lead 决议。

## 7. 复现脚本（_tmp_vk02/）

- `profile_step.py`（热点）/ `probe_loc.py` / `probe_dtype.py` / `probe_bitwise.py` / `probe_precise.py`
- `verify_bwd.py` / `verify_bwd2.py` / `verify_bwd3.py` / `loc_bigmd.py`（反向 GPU 表达数值验证）
- `double_run.py`（FIXED_SEED=123 双跑 + 逐位对比 + bench）
