# GC-C3 conv1d_backward GPU 化真实性复核（VK-02）

独立核查日期/环境：vulkan: AMD Radeon Pro VII（`runtime.backend.get_backend() == "vulkan"`）
复核对象：commit `8cfc59e`（feat: VK-02 训练性能优化——conv1d_backward GPU 化）
方法：git 证据 + 源码逐条核对 + 运行时插桩实测（不改源码、不 commit、极小张量、≤1 次反向）。

## 核查项 1：代码真实存在 —— ✅ 真实

| 声明位置 | 实测位置 | 证据 |
|---|---|---|
| backend.py 约 :324 分派位 | backend.py:324-331 | `def conv1d_backward(...)` :325 `fn = _impl("conv1d_backward_gpu")`，有则调用，无则 `_nb.conv1d_backward` |
| vulkan_ops.py 约 :2856 实现 | vulkan_ops.py:2856-2925 | grad_x :2898-2900 `ctx.conv_transpose1d(go, w, None, stride, pad_l, opad, dilation)`（output_padding 补齐到 T，:2892-2897 校验 opad 合法性）；grad_w :2902-2911 im2col（`sliding_window_view` 展平 `[B*oL, C*K_dil]`）+ `ctx.matmul(go_r, xw)`，dilation!=1 时 :2912-2915 抽稀还原；非对称 pad :2880-2883 回退 numpy；异常 :2916-2918 try/except 回退 numpy；grad_b :2922-2923 numpy 归约 |
| vits_train.py 约 :104/:132 接线 | vits_train.py:104-130（conv1d）、132-177（conv1d_groups） | tape.bp 内 :119 `os.environ.get("RVC_TRAIN_CONV1D_BWD_GPU","0")=="1"` 决定走 `_be.conv1d_backward` 或 `nb.conv1d_backward`（:119-124）；conv1d_groups 同开关 :152，逐组调用 :160-171 |
| env 开关默认关 | vits_train.py:119/:152 | `get(...,"0")`——未设置时走 numpy 原路径；`git show 8cfc59e --stat` 与描述一致（backend.py +17 / vulkan_ops.py +89 / vits_train.py +36 / 2 个 _diag md）|

工作区核实：`git diff` 仅涉及 `_diag/vk05_faiss_writer.md`、`_diag/vk07_packaging.md`，三个源码文件与 8cfc59e 完全一致（零漂移）。

机制澄清（非缺陷）：`backend.conv1d_backward` 本身无 env 检查，只要 vulkan 后端存在 `conv1d_backward_gpu` 即走 GPU；"默认关"由 tape 层（vits_train）开关实现。全仓 grep 确认 `backend.conv1d_backward` 调用点仅 vits_train.py:120/:161 两处，均受开关控制 → 训练路径上"默认关"语义成立。

## 核查项 2：默认路径零回归 —— ✅ 实测逐位一致

用例：B=1, C=2, T=32, K=3, O=3, stride=1, pad=0, dil=1, bias 有（f16 输入，与训练 dtype 一致）；env 未设，经 `AutogradTape.conv1d` 前向 + bp 反向，参考 = `nn_backward.conv1d_backward`（f64 精确）。

```
[A-default-off] env=None be_calls=0 gpu_calls=0 dt=1.46ms
    gx lsb_max=0 lsb_n=0 f32max=0
    gw lsb_max=0 lsb_n=0 f32max=0
    gb lsb_max=0 lsb_n=0 f32max=0
```

**默认路径 maxdiff = 0（f16 位模式逐位一致）**；`backend.conv1d_backward` 与 GPU 实现零调用（be_calls=0, gpu_calls=0）→ 默认关确实完全走 numpy 原路径，数值零影响。

## 核查项 3：开启路径真实性 —— ✅ 真实，差异 ≤1 f16 LSB 有据

同一用例设 `RVC_TRAIN_CONV1D_BWD_GPU=1`：

```
[B-gpu-on] env=1 be_calls=1 gpu_calls=1 dt=124.5ms（含首次引擎单例初始化）
    gx lsb_max=0 lsb_n=0 | gw lsb_max=0 | gb lsb_max=0（极小张量，ctx 内部 <1024 元素走 numpy）
```

**引擎真实调用**（超阈值探针 B=1,C=4,T=256,O=8,K=3；go 2032 元素）：

```
stats: mm_engine=1 mm_numpy=0 | ct_engine=1 ct_numpy=0   ← rvc_matmul / rvc_conv_transpose1d 真实调用
gx lsb_max=1 lsb_n=1 f32max=3.9e-3 | gw lsb_max=0 | gb lsb_max=0
```

- 走 GPU 确认：`VulkanContext.matmul`/`conv_transpose1d` 引擎分支各命中 1 次（超阈值），非死代码
- 数值：gx 有 1 个元素差 **1 f16 LSB**（f32max 3.9e-3 = 恰好 1 LSB），gw/gb 逐位一致——与 commit 声明的"≤1 f16 LSB 有据"完全吻合
- 无崩溃；dilation=2 超阈值用例（[C-engine-dil2]）同样 lsb=0 通过

## 核查项 4：接线有效性 —— ✅ 有效（插桩实测非死代码）

| 场景 | be_calls（backend.conv1d_backward） | gpu_calls（conv1d_backward_gpu） | 输出 |
|---|---|---|---|
| env 未设 | 0 | 0 | 与 numpy 逐位一致 |
| env=1 极小张量 | 1 | 1 | lsb=0 |
| env=1 超阈值引擎 | 1 | 1 | gx ≤1 LSB |
| env=1 非对称 pad=(1,2) | 1 | 1（函数进入后内部回退） | 逐位一致（回退正确） |
| env=1 注入引擎异常 | 1 | 1（函数进入后 try/except 回退） | 逐位一致（回退正确） |

tape 反向时确实分派到新路径；非对称 padding 与引擎异常两条回退分支实测均正确落到 numpy 且输出逐位等于参考。

## 总体结论：**真实有效**

4/4 核查项通过。声明全部落实：分派位、GPU 实现（grad_x=conv_t1d+opad / grad_w=im2col+matmul）、tape 接线、env 默认关均真实存在且经插桩实测工作；默认路径逐位一致（maxdiff=0），开启路径与 numpy 参考差异 ≤1 f16 LSB（gx 单元素 1 LSB，gw/gb 0），非对称 pad/异常回退实测正确。未发现虚假或死代码。

附：实测脚本 `_diag/gc_c3_conv1dbwd_check.py`（插桩主核查）、`_diag/gc_c3_engine_probe.py`（引擎调用探针）。
