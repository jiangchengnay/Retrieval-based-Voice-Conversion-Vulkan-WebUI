# RVC-Vulkan 训练性能归属调研报告（Python vs Zig/GPU）

> **测量窗口**：2026-09-27 03:45–04:06（UTC+8 机器时区）；包含 1 次干净 wall 对照（3 步 numpy，steps=23）与 2 次 cProfile 3 步测量（numpy / conv2d-bwd-GPU tag）。
> **训练进程并发**：仅 server.py（PID 18112）常驻；测量进程由调研启动（clean PID 11972、np-cProfile PID 19248、gpu-cProfile PID 21016），串行运行不叠加；外部 PowerShell 采样器并发（仅读系统计数器/进程 WS）。
> **工具可用性**：cProfile ✓（标准库）；pstats ✓；RVC_TS（引擎内置 GPU busy 计时，`vulkan_ops.stats_snapshot`）✓；RGP/RenderDoc **未安装** → GPU 级 profiler 项「无法验证」；py-spy 未装。
> **环境**：AMD Radeon Pro VII（Vega20）+ i7-4790K；venv Python 3.11.x；numpy 2.4.6；rvc_core.dll（zig-out\bin 存在）。
> **说明**：`steps` 为最终步号（train_main 循环 `range(meta.step+1, steps+1)`），resume meta.step=20 → 传 23 恰好 3 步（step 21–23）。

---

## 一、训练代码归属统计（Python/numpy/Zig-GPU 归属表）

- **归属总览**：训练热路径**全部为 Python+numpy**，唯一已 GPU 化的算子为 **conv2d backward（RVC_TRAIN_CONV2D_BWD_GPU=1）**；conv1d backward 的 GPU gate 亦存在（RVC_TRAIN_CONV1D_BWD_GPU）但本调研默认门禁关闭（"0"），与推理调研对照基准一致。见 `runtime/models/vits_train.py:119`（conv1d gate）、`:194`（conv2d gate）。
- **autograd 机制**：`AutogradTape`（`vits_train.py:62-647`）：每个算子 forward 时 f64 前向 + 闭包 `bp_fn` 压入 `self.ops`；`backward()`（L607-640）**逆序回放**全部 bp_fn，梯度按数组 id 累加（np.float64）。G 步（`train.py:383-385` net_g.forward）+ D 步（L397-406 独立 tape）+ G 步判别器（L408-413）+ KL（L416）+ mel 损失（L418-431，numpy `mel_spectrogram_torch` + 独立注入 `mel_spectrogram_backward`）→ 一次 `tape.backward(seeds)`（L436）覆盖全部 G 梯度。
- **算子归属清单**（训练语境）：
  - 纯 numpy（f64 精确计算）：全部 forward（`vits_train.py` _conv1d_np/_conv2d_np/einsum 类）、conv1d_backward、conv_transpose1d_backward、conv2d_backward（门禁关时）、mel 谱/mel backward（`train/mel_processing.py` + `nn_backward.mel_spectrogram_backward` L544-627）、AdamW（`train.py:80 step`）。
  - GPU（requires gate=1）：conv1d_backward → `vulkan_ops.conv1d_backward_gpu`（L2955，引擎 conv_t1d）；conv2d_backward → `vulkan_ops.conv2d_backward_gpu`（L3108，引擎 conv_t2d+matmul）。
- **数据加载归属**：采样/对齐在训练循环外（`load_samples` L176 + `_FullSample.aligned` L246，np.repeat 特征 2× + 切片）——**不在 profile 热区**（cProfile 数据显示 train_main 循环内数据段 <2%）。

## 二、热路径 Profile（cProfile Top60 摘要表 + 前后向/损失/数据加载/调度拆解 + 无 profiler 干净 wall 对照）

### 无 profiler 干净 wall 对照（3 步 numpy，steps=23，PID 11972）

| 步 | wall (s) |
|---|---|
| #1 (step 21) | 128.26 |
| #2 (step 22) | 148.47 |
| #3 (step 23) | 154.86 |
| 合计（含训练初始化） | 444.9 |

- 每步中位 **148.5s**；loss 全部有限 PASS（d=29.0/31.5/12.2，total=83.8/79.8/76.6）。

### cProfile 3 步 numpy（PID 19248，`train_np_step.prof`，总 409.7s）

- 每步 wall：160.42 / 119.82 / 120.79 s（profiler 放大 ~1.0–1.25×；首步含权重加载）。
- cumulative Top60 关键行（3 步合计）：

| 位置 | ncalls | tottime | cumtime | 说明 |
|---|---|---|---|---|
| `train.py:350 train_step` | 3 | 0.005 | 399.8 | 每步 cum 133.3s |
| `vits_train.py:607 backward` | 6 | 2.8 | **363.7** | **train_step 的 91%**（每步 121.2s） |
| numpy `einsum`（全部） | 184,827 | — | 303.6 | backward 内占 84% block |
| `einsumfunc.py:1146 bmm_einsum` | 184,500 | **248.1** | 284.9 | **总 wall 60.5%**（每步 82.7s） |
| `nn_backward.py:103 conv1d_backward` | 4,458 | 48.3 | 278.0 | 最大容器（cumtime）；每步 ~1486 次调用 |
| `nn_backward.py:170 conv2d_backward` | 576 | 7.3 | 74.1 | 判別器 2D 卷积反向 |
| 底层 `c_einsum` | 364,722 | 21.8 | 21.8 | BLAS 内核累计 |
| ndarray `.reshape` | 230,440 | 14.0 | 14.0 | im2col/重排 |
| numpy `.at`（np.add.at） | 2,697 | 5.8 | 5.8 | 梯度累加/embedding |
| `einsum_path` | 184,500 | 5.2 | 12.6 | **每次 einsum 重算路径规划** |
| `_parse_einsum_input` | 184,500 | 2.5 | 3.6 | einsum 参数解析 |

- **拆解占比**（基于 cumtime/tottime 归属）：backward 总 363.7s = 91.0% of train_step；其中 einsum 族 303.6s ≈ **74.2% of train_step / 83.5% of backward**。mel 损失链（`mel_spectrogram_torch` fft+matmul + `mel_spectrogram_backward`）与 AdamW（`train.py:80 step`，6 calls 5.4s）合计 <3%，不构成瓶颈。数据加载在热区外（对齐切片在循环内仅 reshape 级开销，见 einsumfunc 外 fromnumeric.reshape 14.9s 中极小部分）。
- conv1d backward 内部结构（`nn_backward.py:103-156`）：grad_w 1 次 einsum + grad_x **K 次循环 × 1 次 einsum**（L142-150，K=核长如 24）→ conv1d 每次反向触发 ~25 次 einsum——与 184,827 次总 einsum 数吻合。

### GPU tag 对照（RVC_TRAIN_CONV2D_BWD_GPU=1，PID 21016，`train_gpu_step.prof`）

- cProfile 3 步每步 wall：59.01 / 53.19 / 71.75 s（总 191.8s，每步均 61.3s）vs numpy cProfile 133.7s → **约 2.18×**。loss 全部有限（d=29.4/28.0/13.6，total=85.2/79.9/77.1，与 numpy 对照同量级）。
- RVC_TS（进程内累计，wrapper 打印）：**uploads=1920 / downloads=960 / upload=4415MB / download=3375MB**（3 步；即每步 ~640 上传 / 320 下载、~1.4GB 上传 / ~1.1GB 下载）→ 引擎在 conv2d backward 路径被大量调用，非零。
- pstats 结构变化（3 步合计）：

| 位置 | numpy cumtime | GPU tag cumtime | 变化 |
|---|---|---|---|
| `vits_train.py:607 backward` | 363.7 | 156.5 | -57% |
| `nn_backward.py:103 conv1d_backward` | 278.0 | 134.5 | -52%（einsum 竞争缓解） |
| `nn_backward.py:170 conv2d_backward` | 74.1 | — | 改走 GPU |
| `vulkan_ops.py:3108 conv2d_backward_gpu` | — | 12.9 | 新增（tottime 0.09s） |
| `bmm_einsum` tottime | 248.1 | 69.8 | -72% |

- **方法学注意**：cProfile 下 GPU tag 的 2.18× 包含 profiler 放大失真——tracer 放大 numpy einsum 的 Python 层（einsum_path/parse/bmm_einsum 包装），而引擎 ctypes 单次调用几乎不被放大 → GPU 侧优势被夸大。
- **无 profiler 的 GPU tag 对照：受并发干扰被终止、弃用**。该对照（`exp_gpu_clean`，PID 18364 @04:01:45）与 100 步 rvc 加训（PID 5416 @04:02:19）并发，计时受 CPU/内存竞争污染，且并发内存压力导致 rvc 训练进程被系统终止——Lead 已终止 18364 并确认弃用本对照；其 STEPPERF 读数（119.88 / 88.59 / ~72s）不作为性能数据使用，仅 loss 校验有效（d=31.3/28.0，total=86.1/79.9 全有限，与 numpy 对照同量级 → GPU tag 数值路径正确）。结论：**GPU 化后的无 profiler 干净单步耗时「无法验证」**（测量窗口被 rvc 长期训练占用，不可补测）；唯一可用交叉依据为 t2 回归无 profiler 基准（conv2d bwd GPU 中位 49.67s vs numpy 60.02s = 1.21×）。

## 三、GPU-CPU 同步检查（训练侧引擎调用路径与 submits/uploads 或"GPU 未利用"声明）

- **门禁关（numpy 基线）**：训练热路径对引擎零调用（FFI 链不在调用路径），GPU 完全未利用；每步 148.5s（干净中位）全部为 CPU numpy。有依据（静态：backend.conv2d_backward 在 RVC_BACKEND=numpy 时走 `_nb`，`backend.py:347`）。
- **门禁开（conv2d bwd GPU tag）**：RVC_TS 实测 **uploads=1920 / downloads=960 / upload 4415MB / download 3375MB**（3 步合计，576 次 conv2d_backward）→ 每步 192 次 backward、每次 backward 平均 ~3.3 次 upload / 1.7 次 download；总线流量 ~2.3MB/upload、~3.5MB/download。引擎在 GPU 上执行 conv_t2d（grad_x）+ matmul（grad_w），host 侧仍做 im2col 组装（`vulkan_ops.py:3177-3187` sliding_window_view/pad/reshape）。
- **同步语义**：引擎调用为同步等待式（ctypes 调用返回即结果可用，`_vulkan.py` 无异步队列）——host 不空泡于轮询，但也不与 GPU 重叠；conv2d backward 的 host 组装（im2col + 多次小传输）与 GPU 执行串行化。RGP/RenderDoc 未装 → GPU 内核级空泡/占用率「无法验证」。
- **上传字节量与 wall 的关系**：upload 4.4GB 在 191.8s 内 ≈ 23MB/s 总线流量，远低于 Vega20 的 16GB/s 上限 → 传输非瓶颈；瓶颈在 host 侧组装与引擎小张量调度。有依据（RVC_TS + 总 wall）。

## 四、C ABI 封装现状（训练侧 FFI 调用链 + 回退矩阵）

- 调用链：`vits_train.py` gate → `backend.conv2d_backward`（`backend.py:341`）→ vulkan 后端 `vulkan_ops.conv2d_backward_gpu`（L3108）→ `ctx.conv_transpose2d` / `ctx.matmul`（`runtime/vulkan_ops.py` Context）→ `_vulkan.py` ctypes（`rvc_conv_transpose2d` / `rvc_matmul`，argtypes 绑定 L155-199）→ `rvc_core.dll`（engine/zig-out/bin）。
- **回退矩阵**（conv2d_backward_gpu，`vulkan_ops.py:3146-3192`）：dilation≠1 → 回退；opad<0 或 ≥stride → 回退；任何引擎异常 → try/except 回退 numpy。**实测（GPU tag）**：576 次 conv2d_backward 全部进入 `conv2d_backward_gpu`（gpu_top60 中无 numpy conv2d_backward 显著残留，backend.py:341 → vulkan_ops.py:3108 连续），判别器 conv2d（stride=(2,1)）与 conv_post（stride=1）本次样本形状下未触发 opad 回退。conv1d_backward_gpu（L2955）同理 + 时间维 `_conv1d_split_gpu`（L3202）按 grid 上限切块。
- 本窗口 numpy 门禁关时：FFI 链零调用（引擎不存在于调用路径），ctypes 层不参与热路径。

## 五、构建与打包依赖

- 引擎：`engine/build.zig` —— `rvc_core.dll` shared library（name="rvc_core"）+ `lib.linkLibC()`；shader 经 `glslc --target-env=vulkan1.3` 编译（需 Vulkan SDK 或 PATH 中 glslc，`build.zig` 内 VULKAN_SDK/Bin 优先）；构建工具 zig。
- Python 依赖（venv pip list 实测）：numpy 2.4.6 / scipy 1.17.1 / soundfile 0.14.0 / av 15.1.0 / numba 0.67.0（llvmlite 0.49.0）/ PyYAML 6.0.3；**无 torch / 无 faiss / 无 librosa**（train 模块明确 `禁止 import torch/faiss/librosa`，见 `train/train.py:24`、`tests_index_group.py:19`）。torch_compat 仅启动加载 .pth 权重用（`train.py:460-463`）。
- 训练热路径**不 import numba**（numba 仅 faiss/离线相关模块）——热路径纯 CPython numpy。

## 六、性能瓶颈定位（基于 cProfile 数据，每结论带文件:行或测量数字）

1. **backward 回放是绝对瓶颈**：`tape.backward` cumtime 363.7s = train_step 91%（`vits_train.py:607` 被调 6 次：D tape 3 + G tape 3）；每步 backward 121.2s。有依据（step_top60.txt）。
2. **einsum 是 backward 的 84%**：184,500 次 bmm_einsum，tottime **248.1s = 总 wall 60.5%**（step_tottime.txt）。每次 conv1d 反向 ~25 次 einsum（`nn_backward.py:142-150` K 循环）。有依据（step_tottime.txt + nn_backward.py:142）。
3. **einsum 每次重算路径规划**：`einsum_path` 184,500 次调用共 5.2s + parse 2.5s（numpy 每次调用解析表达式；无缓存）——优化点（预计算/改用 BLAS matmul 或缓存 path）。有依据（step_tottime.txt）。
4. **conv1d_backward 容器最大（cumtime 278.0s）**：含 grad_w im2col einsum + grad_x K 循环；其自身 tottime 48.3s（Python 循环/组装 `nn_backward.py:103`）。**完全 GPU 化的 conv_t1d 路径（conv1d_backward_gpu，`vulkan_ops.py:2955`）正是针对此结构**——待 GPU 化验证（本次未开 conv1d GPU）。有依据（step_top60.txt + conv1d_backward_gpu 源码）。
5. **conv2d backward（已 GPU gate）**：numpy 下 cumtime 74.1s（576 次调用，每步 24.7s，~5% 步内）；GPU tag 下走 `conv2d_backward_gpu` cum 12.9s（tottime 0.09s）——该算子块 GPU 化后自身降 ~5×；但 cProfile 读数含 profiler 放大，以无 profiler 对照为准（见二节）。有依据（step/gpu_top60.txt）。
5b. **GPU 化的次生收益**：GPU tag 下 conv1d_backward cumtime 亦从 278.0→134.5s（调用数未变）——CPU 释放的带宽/执行资源让剩余 numpy einsum 更快（bmm_einsum tottime 248.1→69.8s）。此效应受 cProfile tracer 放大，且无 profiler 对照因并发污染不可得 → 幅度「无法验证」。有依据（gpu_top60.txt，标注方法学注意）。
6. **mel 损失链非瓶颈**：mel_spectrogram_torch/backward 不在 Top40 tottime（fft 0.87s + matmul 少量）——与蓝图 §6.3 对 mel 链"最不确定"的判断相反，测量显示轻微。有依据（step_tottime.txt）。
7. **内存**：np-cProfile 全程 WS 0.3→**6.7GB** 峰值、系统可用 15.8→9.6GB（mem_prof_np_cprof.csv）；红线未触发（<12GB、可用>1GB）。有依据（CSV）。
8. 干净 wall 每步中位 148.5s vs cProfile 内每步 120-160s → 绝对时间以干净对照为准；结构占比以 cProfile 为准。有依据（对照一致）。

## 七、最终判断（训练性能归属 + 完全 GPU 化 <20s 可达性区间）

**性能归属**：现状训练热路径 ~99% 为 CPU numpy（唯一引擎参与点 = 开 gate 的 conv2d backward）；每步耗时基本等于 numpy einsum 执行时间（bmm_einsum tottime = 总 wall 60.5%）。**训练性能归属 Python/numpy——不是"GPU 慢（Vulkan 差）"，而是 GPU 尚未进入热路径**（conv1d bwd gate 默认关、mel 链/前向/AdamW 纯 numpy）。有依据（一/二/六节全部数据）。

**<20s 可达性（引用蓝图 §6：紧边界；乐观 P3+P4 全通 15-20s；保守仅 P1-P3 25-35s）**：
- 现状（门禁默认关）：干净每步中位 **148.5s**，离 <20s 差 7.4×；蓝图区间依赖的 P3（conv1d bwd GPU）与 P4（mel 链 GPU/并行）**当前均未在热路径生效**（P1-P2=conv2d bwd GPU 已在 RVC_TRAIN_CONV2D_BWD_GPU=1 下验证）。
- 已验证的 GPU 化收益：仅 conv2d bwd 一块，cProfile 读数 61.3s/步（-2.18×，含 profiler 放大失真）；唯一无 profiler 交叉依据 t2 回归 1.21×（60.02→49.67s/步）。两者差异正是 tracer 对 CPU-侧 einsum 的放大所致，真实收益落在其间（估计每步省 10–61s，无法精确验证）。
- 达到乐观 15-20s 的路径：conv1d backward（cum 278s，einsum 占其 248s）GPU 化是最大单项（预期 >60% 步内时间落入引擎）；配合 einsum path 缓存（7.7s）、mel 链 GPU 化、判别器 conv_post 的回退修复（opad 回退，`vulkan_ops.py:3163`）。**这些均未在当前热路径实现/验证**，故乐观区间不可验证。
- **结论**：以当前已实现范围（仅 conv2d bwd GPU、默认关），<20s **不可达**（可验证下界 ~123s/步 = 148.5s × (49.67/60.02) 的 t2 外推，或 62s cProfile 上限，取保守值）；蓝图乐观 15-20s 需要 P3+P4 全部实现并验证（conv1d bwd GPU 为前置关键），保守 25-35s 区间同样依赖 P3。判断依据：本次数据（一~六节）+ t2 回归基准；区间达成与否标注「无法验证」。

---

### 附：所用命令 / 脚本 / 数据文件

| 项 | 命令/脚本 | 数据文件 |
|---|---|---|
| 干净 wall 对照（3 步 np） | `python _diag\t2_regression\run_train2.py _tmp\train_audio\exp_rvc np _diag\rt_train_prof\exp_prof_clean 23 _tmp\train_audio\ckpt_rvc\resume_state.npz` | `_diag\rt_train_prof\clean_np_run.log`、`np_train2_summary.json` |
| cProfile 3 步 np | `python -m cProfile -o _diag\rt_train_prof\train_np_step.prof ... 23 ...` | `train_np_step.prof`、`cprof_np_run.log`、`mem_prof_np_cprof.csv` |
| pstats 摘要 | `python -c "pstats... sort_stats('cumulative').print_stats(60)"` / tottime 40 | `step_top60.txt`、`step_tottime.txt` |
| cProfile 3 步 GPU tag | `$env:RVC_TRAIN_CONV2D_BWD_GPU="1"; python -m cProfile -o _diag\rt_train_prof\train_gpu_step.prof ...gpu` | `train_gpu_step.prof`、`gpu_top60.txt`、`gpu_tottime.txt`、`cprof_gpu_run.log`、`mem_prof_gpu_cprof.csv`、`gpu_train2_summary.json` |
| 无 profiler GPU 对照（受扰弃用） | 同 GPU tag 命令，label=gpu_clean | `clean_gpu_run.log`、`exp_gpu_clean\`、`mem_prof_gpu_clean.csv`（仅 loss 校验有效；wall 受 100 步 rvc 并发污染，进程已被 Lead 终止） |
| pstats 摘要（GPU tag） | `python -c "pstats... sort_stats('cumulative').print_stats(60)"` / tottime 40 | `gpu_top60.txt`、`gpu_tottime.txt` |
| 内存采样 | `mem_sampler.ps1`（MEM_SAMPLER_LOG 绝对路径） | 上述 CSV |

> 注：clean 对照运行期间的内存采样因 `MEM_SAMPLER_LOG` 相对路径解析到错误目录而失败（mem_sampler.ps1 以 cwd 为基准）；改绝对路径后 np-cProfile 与 GPU tag 两轮均有完整内存数据，本报告内存结论以 np-cProfile 全程为准。

### 每项「有依据 / 无法验证」标注

- 有依据：热路径占比（cProfile .prof/pstats）、干净 wall（STEPPERF 日志）、内存（CSV）、FFI/回退结构（源码行号）、构建依赖（build.zig + pip list）、GPU tag 引擎调用量（RVC_TS 计数器）。
- 无法验证：GPU 内核空泡/调度细节（无 RGP/RenderDoc）；conv1d GPU 化收益（本次未开 RVC_TRAIN_CONV1D_BWD_GPU）；GPU 化后的无 profiler 干净单步耗时（对照进程受 100 步 rvc 训练并发污染被终止，测量窗口被长期占用不可补测）；<20s 可达性（依赖未实现的 P3/P4，见蓝图 §6）。