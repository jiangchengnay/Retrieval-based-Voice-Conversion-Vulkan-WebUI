# T5 评估报告：conv_transpose1d 引擎化（T1.1 后评估）

- 日期：2026-09-23
- HEAD：162cbca（T1.1 Step5 收尾），工作区干净（除测试产物 wav）
- 机器：AMD Radeon Pro VII，`.tmp_torch_venv`（py3.11）
- 结论：**T5 无剩余可做工作——conv_transpose1d 已在 T1.1 Step4/Step5 事实上全部引擎化（含超限 GPU 内分段），0 CPU 回退，dec 段 GPU 化收益 ≈50×（远超验收线 ≥30%）**

---

## 1. conv_transpose1d 现状全景（代码证据）

### engine 层（已完整，含 output_padding/dilation/分段）
| 组件 | 位置 | 说明 |
|---|---|---|
| shader | `engine/shaders/conv_t1d.comp`（73 行） | 逐输出点 gather 式；push 含 stride/padding/output_padding/dil + T1.1 seg 字段（in_off/l_seg/lo_off/l_out_full） |
| ffi | `engine/src/ffi.zig:260` `rvc_conv_t1d` | 单算子整段（含 output_padding、dil 参数） |
| ffi | `engine/src/ffi.zig:483` `rvc_batch_add_conv_t1d_seg` | 分段版（batch op 5 的 seg 子入口，view_offs） |
| ffi | `engine/src/ffi.zig:743/826` | batch op code=5（conv_t1d），9 维度参数+out 句柄 |
| engine | `engine.zig:731` convTranspose1d（单算子）；`1187` batchAddConvT1d；`1246` batchAddConvT1dView（T1.1 分段，绝对寻址） | 上限 65535×256 点，超限报 DimensionsTooLarge |

### runtime 层（VulkanContext / BatchRunner / 模块级）
| 函数 | 位置 | 分支逻辑 |
|---|---|---|
| `VulkanContext.conv_transpose1d` | `vulkan_ops.py:742` | `x.size<1024(_THRESHOLD)` → numpy；`B*C_out*oL>_GRID_POINTS_MAX` 且非 split 态 → `_conv_t1d_split_gpu`（GPU 时间维切分拼接，**不回退 CPU**）；否则直接 GPU |
| `_conv_t1d_split_gpu` | `vulkan_ops.py:2584` | 超限 GPU 内切分（含 output_padding 反解 i_min/i_max，修复历史错位缺陷） |
| `BatchRunner.conv_transpose1d` | `vulkan_ops.py:1703` | batch 录制 op5；超限抛 `vulkan_batch_too_large` 由模型层接 seg |
| `BatchRunner.conv_t1d_seg` / `conv_t1d_seg_multi` | `vulkan_ops.py:1767/1825` | T1.1 超限级 GPU 内分段（父 buffer 整段分配、绝对寻址写回、x 保持 BatchTensor 零 numpy 往返） |
| 模块级 `conv_transpose1d` | `vulkan_ops.py:2524` | 转调 VulkanContext |

### vits.py dec 三条路径（全部 GPU）
| 路径 | 调用点 | conv_t1d 走向 |
|---|---|---|
| A. `_dec_resident_forward`（默认，_dec_batch+_dec_resident） | `vits.py:1181-1197` | 超限（12s ups1/2/3）→ `br.conv_t1d_seg_multi`；否则 `br.conv_transpose1d` |
| B. `_dec_ups_batch`（resident 回退）→ `_dec_ups_seg` | `vits.py:1017/1047/1068` | 超限 RuntimeError → `_conv_t1d_batch_or_seg`（seg/普通）；异常才降级 C |
| C. `_dec_ups_single`（非 batch 兜底）→ `_conv_t1d_opt` | `vits.py:1094/272` | 权重常驻+f32 → `vulkan_ops.conv_transpose1d`（内部超限 GPU 切分，小张量才 numpy） |
| 辅助 `_conv_t1d_batch_or_seg` | `vits.py:306` | 超限 → `br.conv_t1d_seg_multi`；否则 `br.conv_transpose1d` |

### nn.py 通用入口（仅非改造路径）
`nn.py:351` `conv_transpose1d`：f32+f32 → `backend.conv_transpose1d`（vulkan 可用时 GPU）；其余/ValueError → numpy。**dec ups 不经过此入口**（走 `_conv_t1d_opt`/BatchRunner 直连）。

## 2. 实测数据（12s pm，chi01_12s_16k.wav，gan1_e50_s4100，FIXED_SEED=123）

| 项 | 值 |
|---|---|
| vc_single 稳态 wall | **2.64-2.86s**（Step4 记录 3.20s，Step5 后更佳；旧基线 6.689s） |
| dec.forward wall（GPU resident） | **947ms**（4 级 ups+ResBlock+尾部全 GPU 单 commit） |
| dec.forward wall（纯 numpy 后端） | **47.2s** → GPU 化收益 **≈50×**（远超 T5 验收线 ≥30%） |
| 搬运（稳态） | 177.2MB（<1.5GB 达标） |
| conv_t1d 分支实测 | `BR.conv_transpose1d` ×1（ups0）；`BR.conv_t1d_seg_multi` ×3（ups1/2/3，各 2 段 dispatch）；**Vctx/seg/numpy 分支 0 次** |
| CPU 回退 | **0 次，numpy 累计 0.0ms**（无热点） |
| conv_t1d seg vs 整段（verify_t11_seg） | **maxdiff=0** PASS |
| FIXED_SEED=123 双跑 | **maxdiff=0** PASS（两次独立运行均 PASS） |
| 10 套件（tools/run_all_tests.py） | **ALL PASS**（10/10） |
| gate_f4 | **ALL PASS**（30-60s mel 0.8497 / 全长 0.8324） |

> 注意：`diag_t11_step4_check.py` 的 ②（稳态 vs `_t11_baseline_v2.npz`）当前 **maxdiff=1**。已判定为 **Step5 hubert conv 栈 seg 扩围引入的已知差异**（Step5 提交自述 hubert 特征 maxdiff=1.6e-7 → 输出 1 LSB；`docs/优化主线计划.md` 2026-09-23 Step5 行已记录"12s vs v2 基线 maxdiff=1（≪486 旧缺陷）"）。conv_t1d 自 Step4（当时 vs v2 =0）后**零改动**，maxdiff=1 与 conv_transpose1d 无关。

## 3. T5 结论

**T5 已完成 / 无剩余可做**，证据：
1. engine 侧 kern_conv_t1d（含 output_padding/dilation/seg）早已存在并被 dec 全路径使用；
2. dec 推理链 4 级 ups 的 conv_t1d 实测 100% GPU（1 普通 + 3 seg，12s 场景超限级自动 GPU 内分段，零 numpy 往返）；
3. 0 次 CPU 回退、numpy 0ms，无热点可挖；
4. dec 段 GPU 化收益 ≈50×，远超原验收线 ≥30%（该收益由 T1.1 Step4 及既有 P1 系列实现，非 T5 新增）；
5. 数值正确性：seg vs 整段 maxdiff=0、FIXED_SEED 双跑 maxdiff=0、10 套件 ALL PASS、gate_f4 ALL PASS。

原 T5 前提"现状=dec 计算大头，CPU 实现"已过时（T1.1 前已被 P1/T1.1 改造覆盖）。

## 4. 遗留建议（非 T5 范围，供父代理裁决）

1. **backend.py vulkan 后端从未注册**：`_BACKENDS` 仅含 numpy，`_probe()` auto 返回 'vulkan' 但 `_impl()` 恒返回 None → `nn.py` 通用算子（matmul/layernorm/softmax/conv1d 等）实际全部 numpy；`RVC_BACKEND=vulkan` 强制时也会因"未知后端"回退 numpy（实测 wall 50.5s）。模型推理因 vits/hubert/rmvpe 直连 `vulkan_ops` 不受影响，但 backend 分派层是断链状态，建议独立任务接线（`register_backend("vulkan", "runtime.vulkan_ops", ...)`）。
2. **tests_vits.py 6c（test_resblock_fallback）断言过时**：T1.1 Step4 起 `_resblocks_batch` 超限级自动 GPU 内 seg（不再抛 `vulkan_batch_too_large`），该测试单独运行 FAIL。不在 10 套件内（10 套件不含 tests_vits），但建议更新断言为"超限级被 seg 吸收且输出与正常路径一致"。
3. **参考基线更新**：若需"输出 vs 参考 maxdiff=0"的严格口径，需用 Step5 后路径重新生成 `_t11_baseline_v2.npz`（当前 1 LSB 差异为 hubert seg 已知副作用）。
4. **step4_check 脚本 wall 打印 bug**：`[稳态] wall={w1:.3f}s*` 打印的是首跑 w1（含初始化）而非稳态 w2；`[wall]` 行 `st2.get('wall', w1)` 同样兜底首跑，建议改为记录 w2。
