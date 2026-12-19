# T0：环境与现状确认（训练图下沉 Zig 层）

> 目标 goal-b9365551 第一阶段｜日期：2026-10-01｜状态：完成
> 上游指令：训练图下沉 Zig 层——设计并实现 Zig 层训练图执行器，替代 Python 逐算子驱动，训练轮时间压到 CUDA 参考 3 倍以内。

## 1. 环境确认

| 项 | 结果 | 依据 |
|---|---|---|
| Zig 版本 | **0.14.0 可用** | `zig version` |
| 引擎源码 | `engine/src/{ffi,engine,recorder,pipeline,buffer,vk,main}.zig`（ffi 1590 行、engine 2832 行、recorder 513 行） | 目录检查 |
| 引擎产物 | `engine/zig-out/bin/rvc_core.dll` 1.79MB（2026-09-28） | 文件检查 |
| **构建可用性** | **✅ 受控重构建 EXIT=0**：`zig build --cache-dir D:\tmp_zig_build\cache --global-cache-dir D:\tmp_zig_build\global -p D:\tmp_zig_build\out` → 产出 rvc_core.dll 1.79MB + pdb；随后清理 D:\tmp_zig_build（用完即删） | 实测 |
| 构建依赖 | glslc（Vulkan SDK 或 PATH），`--target-env=vulkan1.3` | build.zig |
| 磁盘保护 | E 盘仅 1.1GB/C 0.9GB/Y 0GB → 构建缓存**全部重定向 D 盘**（139.7GB 空闲），不触碰 E/C/Y；内存空闲 11.69GB（>4GB 阈值）✅ | 预检 |
| Python 侧 | numpy 2.4.6、无 torch；加载 DLL 经 `runtime/_vulkan.py`（ctypes，查找顺序 RVC_CORE_DLL → 包内 engine/zig-out/bin → cwd） | _vulkan.py |

## 2. 训练热路径算子清单（Python 侧现状）

### 2.1 训练循环结构（train_step，runtime/train/train.py L411-580）

分段（env `RVC_TRAIN_STEP_PROFILE=1` 计时）：
`g_fwd → wave → prep → d_step → g_disc → kl → melcalc → mel → g_bwd → opt_g → tail`

- **g_fwd**：`net_g.forward(...)`（SynthesizerTrnTrain）→ AutogradTape 录制生成器全前向，返回 tape + y_hat + 中间量（z/z_p/m_p/logs_p/m_q/logs_q）
- **wave**：真实 waveform/mel 目标切片（ids*hop）
- **d_step**（判别器步）：独立 `AutogradTape` 录制 MultiPeriodDiscriminator 前向（对真实波 + y_hat detach）→ `tape_d.backward(seeds)` → 逐参数梯度 → `opt_d.step(grads_d)` → `wpers_refresh("d")`（判别器权重 GPU 常驻刷新）
- **g_disc**：判别器（可导）对 y_hat → loss_gen + loss_fm（feature loss）→ seeds_gen/seeds_fm
- **kl**：KL 损失（tape 内标量，seed 注入 c_kl）
- **melcalc/mel**：`mel_spectrogram_torch`（numpy 实现）→ L1×c_mel → `nn_backward.mel_spectrogram_backward` 产生 g_mel
- **g_bwd**：`tape.backward(seeds_all)`（逆序 bp 回放）→ 逐参数梯度 → `opt_g.step(grads_g)` → `wpers_refresh("g")`
- **tail**：释放链式/共享 BatchRunner

### 2.2 AutogradTape 算子面（runtime/models/vits_train.py L155-1041）

forward 录制算子（每个带闭包 bp）：

| 算子 | 方法 | bp 反向后端（现状） |
|---|---|---|
| linear | `linear` | numpy（nn_backward.linear_backward） |
| conv1d | `conv1d` / `record_conv1d` | GPU（conv1d_backward_gpu，env RVC_TRAIN_CONV1D_BWD_GPU） |
| conv1d_groups | `conv1d_groups` / `record_conv1d_groups` | GPU（conv1d_groups_backward_gpu op24/25/26） |
| conv2d | `conv2d` / `record_conv2d` | GPU（conv2d_backward_gpu，T2） |
| conv_transpose1d | `conv_transpose1d` / `record_conv_transpose1d` | numpy（T-J22 曾 GPU 化，现状待确认） |
| layer_norm | `layer_norm` | numpy |
| softmax | `softmax` | numpy |
| relu / leaky_relu | `relu` / `leaky_relu` / `record_leaky_relu` | numpy（leaky_bwd 引擎算子存在但接线待确认） |
| gelu / sigmoid / tanh | `gelu` / `sigmoid` / `tanh` | numpy |
| embedding | `embedding` | numpy |
| einsum / matmul | `einsum` / `matmul`（含 trans_b） | numpy（BLAS） |
| elementwise | add/mul/sub/div/mul_const/add_const | numpy |
| deweight_norm | `deweight_norm` | numpy |
| 数学函数 | exp/log/sqrt/pow | numpy |
| 张量操作 | reshape/slice/transpose/pad_const/pad_reflect/flip/concat/repeat/sum/mean | numpy |

### 2.3 backward 数学清单（runtime/nn_backward.py，822 行）

已 GPU 化：conv1d_backward（gx=GPU conv_t1d、gw=host im2col+matmul）、conv1d_groups_backward（三模式）、conv2d_backward。
仍 numpy：linear/layer_norm/softmax/relu/leaky/gelu/sigmoid/tanh/embedding/einsum/mul/add/div/exp/log/sqrt/pow/pad/slice/flip/repeat_interleave/mel_spectrogram_backward。

### 2.4 Py↔Zig 边界现状

- 单发 API：`rvc_mem_upload/download/free`、`rvc_matmul/conv1d/conv_t1d/conv2d/conv_t2d/...`（每次调用 = mutex+submit+fence，AMD 实测每调用 8-25ms 固定开销）
- 批量 API：`rvc_batch_begin → rvc_batch_add(op,a,b,c,p0..p9) × N → rvc_batch_commit/commit_async → rvc_batch_wait`（一次 submit + 单 fence-wait）
- Python 封装：`VulkanContext`（单例）+ `BatchRunner`（录制式，tensor 链复用）+ `PersistentBuffer`（权重常驻）+ `wpers_refresh`（每步更新 GPU 权重）
- **瓶颈本质**：录制/回放在 Python 侧逐算子循环（tape.backward 逆序 bp_fn 逐个调用），中间梯度每层 host↔device 往返；Python 簿记/传输/同步 ~1.5s/步固定开销（J27 诊断），batch=3 摊薄后 2.33s/样本

## 3. Zig 引擎已有算子覆盖（engine/ffi.zig + engine/engine.zig）

### 3.1 batch op 码全集（rvc_batch_add，ffi.zig L944-1207）

| op | 算子 | 说明 | 训练用途 |
|---|---|---|---|
| 1 | matmul | a@b，M/K/N | forward attn、backward matmul |
| 2 | conv1d | 含 TILE 16/32/64 | forward |
| 3 | add_inplace | | elementwise |
| 4 | mul_inplace | | elementwise |
| 5 | conv_t1d | 转置卷积（conv1d backward gx 用） | **backward** |
| 6 | leaky_relu | 就地 | forward |
| 7 | copy | | 数据移动 |
| 8 | softmax | | forward |
| 9 | layer_norm | | forward |
| 10 | gelu | 就地 | forward |
| 11 | bias_add | | forward |
| 12 | attn_qk | | forward |
| 13 | attn_sv | | forward |
| 14 | relu | 就地 | forward |
| 15 | group_norm | | forward |
| 16 | banded_attn_qk | | forward（流） |
| 17 | banded_attn_sv | | forward（流） |
| 18 | gating | | forward（流） |
| 19 | transpose | tiled | forward/backward |
| 20 | transpose_b | [B,C,P]→[C,B*P]（backward gw 的 go_r） | **backward** |
| 21 | reduce_rows | 行归约（gb 归约） | **backward** |
| 22 | leaky_bwd | leaky 反向 elementwise | **backward** |
| 23 | conv1d_groups | 判别器 S 前向 | forward |
| 24 | conv1d_groups_bwd mode0 | gx（x 梯度） | **backward** |
| 25 | conv1d_groups_bwd mode1 | gw（权重梯度） | **backward** |
| 26 | conv1d_groups_bwd mode2 | gb（bias 梯度） | **backward** |

另有单发 API：matmul_f16、conv2d、conv_t2d、im2col_1d/2d、embed、insert_zeros_2x、gru、rmsnorm、batch_add_gru/gru_sync（推理侧）。

### 3.2 引擎内部能力（engine.zig / recorder.zig）

- 30+ pipeline kernel 全部存在（kern_matmul16/32/64、conv1d 系列、conv_t1d/t2d、conv2d、conv1d_groups(+bwd 3-mode)、attn、gn、transpose、leaky_bwd、gru 等）
- **batch 状态机**：`batch_ops: ArrayList(BatchEntry)`（kern/bufs/write_idx/push/gx/gy/gz/view_offs）→ `batchCommitInternal` 一次 `begin→dispatch×N→endAndSubmit(Async)`
- **异步流水线**：recorder 持 MAX_INFLIGHT=4 帧（cmd+fence+desc pool），`endAndSubmitAsync` 不等待前进帧，`waitAll` 统一阻塞；队列顺序执行 → 后续 async batch 读前批输出安全
- **依赖跟踪屏障**（P1-9）：raw/war/waw 跟踪 → 屏障 O(dispatches)→O(真依赖边)
- **suballocator**（J25）：DEVICE_LOCAL 大块内切块（默认 6144MB 上限，env RVC_SUBALLOC_MB），训练输出 buffer 高频复用
- **view_offs**：BatchEntry 支持每 binding 字节偏移视图（batchAddConvT1dView 等）→ 子张量不拷贝直接寻址

### 3.3 结论：引擎覆盖 vs 训练热路径

| 训练算子 | 引擎已有？ | 缺口 |
|---|---|---|
| forward conv1d/conv_t1d/conv2d/conv_t1d/attn/layernorm/softmax/relu/leaky/gelu/embed | ✅ 全部 | 无 |
| backward conv1d/conv1d_groups/conv2d（gx/gw/gb） | ✅ conv1d_groups_bwd 3-mode + conv_t1d/transpose_b/reduce_rows/leaky_bwd | conv1d_bwd 的 gw/gb 组合（transpose_b+im2col+matmul+reduce_rows 可拼） |
| backward layer_norm/softmax/gelu/linear | ❌ 无 | 需新增 shader 或组合 |
| AdamW 优化器 | ❌ 无 | 需新增（J23 曾做 flat 版本回滚） |
| mel_spectrogram backward | ❌ 无 | 需新增（rfft 伴随，高成本）或留 Python |

## 4. 关键设计输入（T1 前置）

1. **引擎 batch 已是"图执行器"雏形**：rvc_batch_add 录制任意算子序列 → 一次 commit/async → wait。缺的是：Zig 侧常驻图结构（而非 Python 逐次 add）、状态管理（中间张量 buffer 生命周期）、异步提交编排。
2. **中间张量不出引擎**是收益核心：conv1d_groups_bwd 三模式 + transpose_b + reduce_rows + conv_t1d 已可拼出判别器整链 GPU 内流（leaky_bwd 已解决 11 号文档的挡路问题！）。
3. **精度红线**：训练链目前 f64 numpy 精确计算；图执行器走 f32 引擎需逐段 maxdiff 验证（容差 ≤2 f16 ULP 先例），mel/kl 敏感链高风险 → T3 每步验证。
4. **wpers_refresh 机制**：权重常驻 GPU，每步更新——图执行器需承接（或让更新也在 Zig 侧）。
5. **回退/混合模式**：非引擎算子（layer_norm_bwd/softmax_bwd/AdamW/mel bwd）在 GPU 链中间需回落 host 或引擎化——混合模式复杂，T2 POC 先选纯引擎可覆盖子图。

## 5. 附录

- 子代理盘点报告（权威输入，均已落地）：
  - `_diag/zig_engine_cap.md`——引擎能力全景（54 个 FFI 导出、26 个 batch op、batch 机制上限、内存管理、训练线索、构建、F16）
  - `_diag/zig_train_ops.md`——训练热路径算子清单（A 算子矩阵、B tape 机制、C BatchRunner、D backward 数学、E 训练循环、F Py↔Zig 边界与引擎 8 项能力限制）
- 引擎核实关键事实（zig_engine_cap.md）：batch op 上限 **8192**（engine.zig:570，recorder.zig:44 注释 384 为历史值）；commit_async 真异步但 FFI 全局 mutex 串行；引擎侧无权重常驻（wpers 在 Python vulkan_weights.py）；无 AdamW/优化器/梯度累加；conv1d_groups_bwd 3-mode + leaky_bwd + transpose_b + reduce_rows + im2col + insert_zeros_2x + conv_t2d 均为训练辅助算子。
- **引擎 8 项能力限制**（zig_train_ops.md F.3，T1 设计已按此校正）：①conv_t1d 仅对称 pad ②conv_t2d 无 bias/dilation=1 ③无通用归约（gb 恒 numpy）④无标量乘/超越函数（mul_const、exp/log/sqrt/pow/sigmoid/tanh/gelu 无单算子）⑤add_inplace 无广播 ⑥buffer 恒 f32 ⑦grid.x≤2^31 ⑧batch>1 需 batch-major 展平。
- 历史文档：`docs/参考/11-训练图整体GPU化评估.md`（阶段 C 曾跳过：leaky 挡路/精度/复杂度——本方案已解决 leaky（引擎 leaky_bwd op22），精度走分段验证）；T1 设计：`docs/参考/11-训练图下沉Zig设计.md`。
- 基线：J27 后 batch=3 → 2.33s/样本（wall 7.0s/步）；目标 CUDA 参考 3 倍以内。
