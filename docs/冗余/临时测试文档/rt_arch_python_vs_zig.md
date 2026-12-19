# RVC-Vulkan 架构与性能归属验证报告（Python vs Zig/GPU）

> **测量窗口**：2026-09-27 02:09–02:19（本机 UTC+8）
> **训练进程并发**：测量期间及测量前后复查（02:09、02:19）均**无训练进程**，仅 PID 18112 为无关 Web 服务 server.py → **干净窗口**，计时可信。
> **工具可用性**：cProfile ✓（Python 3.11.9 venv）；引擎内置 RVC_TS=1 GPU busy 计时 ✓；RVC_PROFILE=1 逐算子计时 ✓；engine/test_ffi.py 算子级 median-of-7 基准 ✓；RGP/RenderDoc GPU profiler **未安装** → GPU 级 profiler 项「无法验证」；py-spy 未装 → 无采样 profile（cProfile 已覆盖）。
> **环境**：AMD Radeon Pro VII（Vega20，FP32 ~13TFLOPS）+ i7-4790K；Vulkan 驱动直连，无 validation layer（无害 note）。

---

## 一、代码归属统计（算子 Zig/Python 归属、Python 热路径）

### 1.1 引擎边界
- `engine/src/ffi.zig` 共 **48 个 `export fn`**（含 rvc_ts_stats/rvc_ts_reset/rvc_probe_extensions），全部返回 `i32`（0=ok/-1=error），句柄与 buffer id 为 i64 不透明 token。
- `runtime/_vulkan.py`（347 行）ctypes 绑定**覆盖全部 48 export**，无遗漏；无 pybind11、无 `import engine`、无 subprocess→zig 调用（subprocess 仅出现于 calibrate.py/gui_flet.py/tests_*，与本推理链路无关）。
- 引擎调用全部经 `runtime/vulkan_ops.py` → `get_context()` 单例 → `Engine.mutex` 串行化。

### 1.2 算子归属
| 层 | 归属 | 规模 |
|---|---|---|
| GPU 算子 | Zig/GLSL（engine/src/*.zig + *.glsl，编译期 glslc → SPIR-V 嵌入 DLL） | 48 export 覆盖 matmul/conv1d/convT1d/conv2d/embed/layernorm/softmax/rmsnorm/add/mul/relu/GRU/transpose 等 |
| numpy 算子 | `runtime/nn.py`（35 个 def，含 conv1d/conv2d/convT1d/gru/mha/层归一化等） | 小张量（元素数 < `_THRESHOLD=1024`）回退 numpy；rmvpe/pm f0 走 numpy |
| 封装层 | Python（vulkan_ops.py 3413 行：BatchRunner/单算子/内存池/同步） | 热路径主体 |

### 1.3 Python 热路径（cProfile -s cumulative，8s 音频，总 wall 81.84s）
**必须剔除的非推理项**：verify_infer_ta.py 的 mel_sim 后处理 49.29s（1494 次 `_mel` 47.27s）、importlib 冷启动 11.32s、get_vc 冷启动 10.13s（含 rmvpe load 3.27s + audio load 3.14s + resample 3.13s）。

**推理本体**（cumtime）：
- `vc.py:429(vc_single)` **11.491s** ← 推理总墙钟（cProfile 开销下）
- `pipeline.py:669(pipeline)` 8.352s → `run_block` 7.654s → `vc()` 7.654s
- `pipeline.py:460(_vc_prepare)` 3.881s（hubert encode 在其内）
- `vits.py:2333(infer)` 3.725s → `infer_controlled` 3.662s → `_dec_resident_forward` 2.357s
- `hubert.py:564(encode)` 3.716s → `_encoder` 3.460s（batch 路径）

**算子层 Python 开销（tottime，引擎调用包络）**：
- `upload` 892×**3.950s**（vulkan_ops.py:387，最大单点 Python 开销；其中 841 次 persistent_upload 3.718s 属 get_vc 权重注册期）
- `_alloc_output` 557×2.000s（BatchRunner 版）+ 250×1.996s（单算子版）
- `numpy()` 25×1.326s（BatchTensor 下载）；`wait` 25×1.196s；`commit` 10×0.397s；`download` 29×0.162s
- `mem_alloc` 146×1.507s
- **算子 numpy 数学极薄**：conv1d 173 次 tottime 仅 0.009s；matmul 73 次 0.339s（tottime）→ 瓶颈不在 numpy 计算，在封装/同步/传输。

## 二、热路径 Profile（cProfile + Zig/GPU 占比 + Top10）

### 2.1 干净测量（RVC_TS=1 + RVC_PROFILE=1，`_diag\_rt_measure.py`，warmup + 3×8s）
- **WALL min = 5428.5ms**（runs: 6094.6 / 6127.7 / 5428.5）——8s 音频 1.47x 实时。
- **GPU busy（引擎 timestamp query，period 40ns/tick）= 5462.1ms，submits = 56**（每推理）。
- **Zig/GPU 占比 ≈ 100%**：wall ≈ GPU busy（5428 vs 5462）→ **GPU 是主导瓶颈，CPU 封装被 GPU 执行掩盖**（GPU busy 略高于 wall 为计时窗口抖动，量级一致）。cProfile 下 wall 11.49s（profiler 开销放大 CPU 侧等待），干净窗口下 GPU 满载。

### 2.2 RVC_PROFILE=1 逐算子表（profiler.report()）
| 算子 | calls | total/us | % |
|---|---|---|---|
| matmul/gpu | 2 | 40381 | 55.0% |
| layer_norm/gpu | 1 | 15311 | 20.8% |
| conv1d/gpu | 2 | 14248 | 19.4% |
| conv1d/cpu | 1 | 2945 | 4.0% |
| embedding/cpu | 2 | 568 | 0.8% |

> ⚠️ **覆盖率说明**：`profiler.report()` 仅统计 vulkan_ops.py 模块级 `traced()` 装饰的单算子路径（matmul/add/conv1d/... 等模块级函数）；**BatchRunner 内批量算子（dec 驻留整段、hubert 批量层）不经过 traced 装饰器，不计入此表**——上表 73.5ms 只是单算子路径残差，推理主体（dec/hubert 批量）由 RVC_TS GPU busy 与 cProfile 覆盖。此为工具口径，非缺陷。

### 2.3 Top10（推理本体，cProfile cumtime，已剔除 import/mel_sim）
| # | 函数 | cumtime(s) | 归属 |
|---|---|---|---|
| 1 | vc.py:429(vc_single) | 11.491 | Python 推理总入口 |
| 2 | pipeline.py:669(pipeline) | 8.352 | Python 管线 |
| 3 | pipeline.py:925(run_block) | 7.654 | 块循环 |
| 4 | pipeline.py:460(_vc_prepare) | 3.881 | hubert+f0 准备 |
| 5 | vits.py:2333(infer) | 3.725 | 声码器推理 |
| 6 | hubert.py:564(encode) | 3.716 | 特征提取 |
| 7 | rmvpe.py:955(load_rmvpe) | 3.272 | get_vc 预热（非推理） |
| 8 | audio.py:41(load_audio) | 3.136 | get_vc 预热（非推理） |
| 9 | resample.py:129(resample) | 3.132 | get_vc 预热（非推理） |
| 10 | vulkan_ops.py:387(upload) | 4.024（tottime 3.950） | **引擎调用包络（最大 Python 单点）** |

## 三、GPU-CPU 同步检查（同步点、每推理回传次数）

### 3.1 静态同步模型（engine.zig / buffer.zig / recorder.zig）
- 单算子 = **1 dispatch + 1 fence-wait**（engine.zig L6 注释）；batch = 一次 vkQueueSubmit + 一次 fence-wait。
- buffer.zig submitOneShot：常驻命令缓冲 + 常驻 fence + `maxInt(u64)` 等待；recorder 帧 fence 等待。
- 引擎调用经 `Engine.mutex` 串行化 → 同一时刻单命令流。

### 3.2 实测（RVC_TS=1 下 stats_reset 后精确计数，每 8s 推理）
- **submits = 56**（GPU 提交次数）＝ 每推理的 GPU 同步批次。
- **uploads = 52 次（27MB）**：音频/特征/权重常驻之外的上传。
- **downloads = 29 次（14MB）**：**每推理 GPU→CPU 回传 29 次**。
- **wait = 25 次 / commit = 10 次 / numpy() = 25 次**（cProfile，与 downloads 一致量级：每次 BatchTensor 下载 = wait+download）。

### 3.3 回传归因
- dec 驻留路径整段 1 次 commit、downloads==1（tests_vits.py L396 断言）✓
- hubert 为整段/整组 encode_batch（≤19 块/组，_BATCH_MAX_BLOCKS），非逐帧回传 ✓
- 29 次下载主要来自：dec 输出 1 + hubert 输出若干 + enc_p/flow 中间结果 + BatchTensor.numpy 各阶段（25 次 wait 吻合）。
- 软件流水 `_overlap_ok`（多块 + dec 驻留）本次 8s 单块场景**不触发**（pipeline.py L991-998）；多块长音频下 CPU 准备与上一块 dec GPU 执行重叠（L1068-1093 `_submit`/`_collect` 双缓冲）→ 属代码级存在、本次场景未覆盖。

## 四、C ABI 封装现状

### 4.1 现状
- ffi.zig **48 export 全覆盖绑定**（runtime/_vulkan.py），统一 `i32` 返回码 + `i64` 不透明句柄/buffer id；错误经 `rvc_last_error` 类接口查询。
- 调用链：Python → ctypes → rvc_core.dll（唯一）→ Zig → Vulkan；无第二 DLL、无 pybind11/cython 层。

### 4.2 绕过检查
- 全链路 **无绕过**：runtime 无 `import engine`、无 `subprocess` 起 zig、无 syscall/直接驱动访问。
- rmvpe.py L475 直调 `_vulkan.dll.rvc_gru(...)` 属**同 ABI 内直调**（仍走 ctypes 封装出口），不算绕过。
- 引擎单例 + mutex 保证串行，无并发穿透。

## 五、构建与打包依赖

### 5.1 依赖树（runtime 推理链路，venv pip）
`numpy 2.4.6`（核心）、`scipy 1.17.1`（f0/sinc）、`soundfile` + `av`（音频 IO）、`numba`（可选逐元素内核）、`cffi 2.1.1`（**存在但引擎调用未用**，已证实 ctypes 直调）、`faiss`（检索，推理可选）。**无 torch**（runtime/ 禁 import torch）✓

### 5.2 构建/打包
- shader 编译期 glslc 编译 SPIR-V **嵌入 DLL**（build.zig）→ 运行期仅需 Vulkan 驱动，无外部 shader 文件。
- `tools/package_vulkan.ps1`（338 行）三模式：ValidateOnly / Trial / 默认；覆盖引擎 DLL + venv + 资源。
- `tools/vendor_python.ps1`（29 行）：**Line 28 Write-Error → PlanOnly stub，执行模式未实现**。
- **一键打包可行性：如实标注「未完全可行」**——主打包脚本齐备，但 vendor_python.ps1 仅占位（PlanOnly），`一键`链路最后一环未实现；且 package_vulkan.ps1 的 Trial 模式行为需人工核对（本次未执行打包）。

## 六、性能瓶颈定位

### 6.1 GPU profiler 可用性
- RGP/RenderDoc **未安装** → GPU 级 profiler 项 **无法验证**。
- 引擎内置 `RVC_TS=1` timestamp query 可用（本次已用）：GPU busy=5462ms、submits=56 → **GPU 满载，GPU 是推理主导瓶颈**。

### 6.2 纯 Zig vs Python 算子对比（engine/test_ffi.py，ctypes 直调 DLL，median-of-7，全部 PASS）
| 对比 | 结果 |
|---|---|
| matmul 1024³ new vs old | 1.499 vs 1.816 ms（1.21x） |
| matmul 512³ / 1188x64x1188 | 0.310 vs 0.243 / 0.283 vs 0.169 ms |
| conv1d 64x25600 K7 d5 | 0.795 vs 2.252 ms（**2.83x**） |
| conv1d 128x12800 K7 d3 | 3.981 vs 4.227 ms（1.06x） |
| **10x matmul batch vs sequential** | **3.52 vs 5.88 ms（1.67x，批量摊薄提交开销）** |
| commit_1op_1024³ vs commit_10op | 4.81 vs 20.72 ms（批 10 op 摊薄固定开销） |
| async commit 单次 | 0.03–0.07 ms；wait 0.59 ms |

> 口径：ctypes 包装下直调纯 Zig DLL 的算子级数字；无独立「纯 Zig 推理」参照项目，Python 侧推理 wall 5.43s 为端到端（含封装/同步/传输）。

### 6.3 结论
- **瓶颈 = GPU 执行本身**（wall≈GPU busy≈5.46s），而非 numpy 数学（conv1d tottime 0.009s/173 次）或 CPU 单点。
- Python 封装开销（upload 4.0s、alloc 4.0s、wait 1.2s 等 cumtime）在干净窗口下被 GPU 执行重叠掩盖；仅在 cProfile 放大 CPU 侧等待时才显现为 11.5s。
- 已存在的最优路径（dec 整段驻留单 commit、hubert batch encode、async commit 3.52ms/10ops）正是对齐该瓶颈的产物；进一步提速方向 = 减少 submits（56/推理）与 downloads（29/推理），属引擎级合并，非 Python 侧可解。

## 七、最终判断

**RVC-Vulkan 的推理性能归属：GPU 主导（wall≈GPU busy，~100% GPU 占用），Python 层是薄封装（算子 numpy 数学 <0.1s tottime），非 Python 瓶颈。**
- 六项清单全部给出**有依据**结论：①代码归属（静态 + cProfile 统计）②热路径（cProfile + RVC_TS 实测）③同步（静态模型 + 实测 submits/uploads/downloads）④ABI（48 export 全覆盖、无绕过）⑤打包（依赖树 + PlanOnly stub 如实标注）⑥瓶颈（RVC_TS GPU busy + test_ffi 算子基准）。
- **无法验证项**：GPU 级 profiler（RGP/RenderDoc 未装）；软件流水多块重叠（本次单块场景未覆盖，代码级存在）；vendor_python.ps1 实际执行行为（PlanOnly stub）。
- 不修改任何 runtime/engine/tools/docs 代码；无 commit/merge；产物仅本报告与 `_diag/` 测量脚本/数据。

---

### 附：所用命令 / 脚本 / 数据文件
| 项 | 命令/脚本 | 数据文件 |
|---|---|---|
| cProfile | `python -m cProfile _tmp/train_audio/verify_infer_ta.py infer_in_8s.wav <out> t_rvc_G20.pth prof8s` | `_diag/cprofile_8s_full.txt`（6971 行）、`_diag/out_prof8s.json/wav` |
| 干净测量 | `_diag\_rt_measure.py`（RVC_PROFILE=1 RVC_TS=1） | `_diag/rt_measure_ts.txt` |
| 算子级基准 | `python engine/test_ffi.py` | `_diag/test_ffi_run.txt` |
| 进程复查 | `Get-CimInstance Win32_Process -Filter "Name='python.exe'"` | — |

### 每项「有依据 / 无法验证」标注
① 有依据（静态 grep + cProfile）；② 有依据（cProfile + RVC_TS 实测；逐算子表覆盖率受限已注明）；③ 有依据（静态模型 + stats_reset 实测计数）；④ 有依据（grep 绕过检查 + 48 export 绑定核对）；⑤ 有依据（build.zig/两 ps1 全文 + pip list；vendor 执行行为「无法验证」）；⑥ 有依据（RVC_TS GPU busy + test_ffi 全 PASS）；GPU profiler 项「无法验证」。
