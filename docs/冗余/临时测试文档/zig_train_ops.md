# RVC-Vulkan 训练热路径算子盘点（T0 阶段权威输入）

> 本文档是 T0 阶段的权威技术输入，供后续 Zig 移植（rvc_core.dll 训练侧算子）参考。
> 所有行号基于以下源码文件（已通读）：
> - `runtime\models\vits_train.py`（2503 行）——AutogradTape / 训练算子 / 生成器 / 判别器
> - `runtime\nn_backward.py`（870 行）——纯 numpy/f64 反向参考实现（**禁止 import torch**）
> - `runtime\vulkan_ops.py`（4528 行）——VulkanContext / BatchTensor / BatchRunner / GPU 反向
> - `runtime\backend.py`（365 行）——后端分派
> - `runtime\backend_vulkan.py`（217 行）——推理侧 adapter（非训练热路径）
> - `runtime\_vulkan.py`（354 行）——rvc_core.dll ctypes 绑定（唯一 C ABI 入口）
> - `runtime\train\train.py`（814 行）——train_step / AdamW / 训练主循环
>
> 路径前缀：`E:\valkyr-api-python\projects\rvc-vulkan\`（下文省略）。

---

## A. 训练热路径算子清单表

### A.1 算子总表（forward / backward 的 GPU 化状态）

| # | 算子 | tape 方法 | forward GPU 化 | backward GPU 化 | Zig 侧已有算子/备注 |
|---|------|-----------|----------------|------------------|---------------------|
| 1 | conv1d | `vits_train.py:200`；纯记录 `record_conv1d` `vits_train.py:504` | ✅ `VulkanContext.conv1d` `vulkan_ops.py:1006` / 模块级 `vulkan_ops.py:3671`；BatchRunner 录制 op=2 `vulkan_ops.py:2324` | ✅ `conv1d_backward_gpu` `vulkan_ops.py:3725`，经 `backend.py:337` 分派；开关 `RVC_TRAIN_CONV1D_BWD_GPU=1`（默认 1）`vits_train.py:514`；链式（go 为 BatchTensor）走 J21/J24 三合一 cg_bwd（见下） | rvc_conv1d（_vulkan.py:16）、rvc_batch_add op2（_vulkan.py:47-52）；rvc_conv_t1d（_vulkan.py:20）用于 gx |
| 2 | conv1d_groups | `vits_train.py:236`；纯记录 `record_conv1d_groups` `vits_train.py:535` | ✅ BatchRunner op=23 `vulkan_ops.py:2331`（DiscriminatorS 整链 BR_FWD=1 时，`vits_train.py:2300-2302` / `forward_br` `vits_train.py:2311`） | ✅ `conv1d_groups_backward_gpu` `vulkan_ops.py:3915`（op24/25/26 = gx+gw+gb 一个 batch 录制；`RVC_TRAIN_C1D_CG=1` 默认开 `vulkan_ops.py:3796`）；numpy 回退 `_cg_bwd_numpy_fallback` `vulkan_ops.py:4010` | op23（fwd）、op24/25/26（bwd 三合一）已进 C ABI |
| 3 | conv_transpose1d | `vits_train.py:381` | ✅ `VulkanContext.conv_transpose1d` `vulkan_ops.py:1097` / BatchRunner `vulkan_ops.py:2622`（op=5）；dec ups 段用 `RVC_TRAIN_BR_FWD_DEC` 链 `vits_train.py:2108` | ⚠️ 数学上由 GPU 承担：dec/enc 的 convT 出现在 **conv1d_backward_gpu 的 gx=conv_t1d(go, w)** 内（`vulkan_ops.py:3730`）；**convT 自身的 backward（对 x/w 求导）仍是 numpy** `nn_backward.py:267` | rvc_conv_t1d（_vulkan.py:20）；引擎仅对称 padding（非对称回退 numpy `vulkan_ops.py:3758-3761`） |
| 4 | conv2d | `vits_train.py:345`；纯记录 `record_conv2d` `vits_train.py:446` | ✅ `VulkanContext.conv2d` `vulkan_ops.py:1289` / BatchRunner `vulkan_ops.py:2395`；DiscriminatorP 整链 BR_FWD=1 `vits_train.py:2400-2444` | ✅ `conv2d_backward_gpu` `vulkan_ops.py:4127`，经 `backend.py:357` 分派；开关 `RVC_TRAIN_CONV2D_BWD_GPU=1`（默认 1）`vits_train.py:455`；仅 dilation=1（判别器恒 1，`vulkan_ops.py:4168`） | rvc_conv2d（_vulkan.py:24）、rvc_conv_t2d（无 bias、dilation=1，_vulkan.py:28-34）；gw=matmul(go^T, im2col_2d) |
| 5 | matmul | `vits_train.py:758`（bp 走 `linear_backward`） | ✅ `VulkanContext.matmul` `vulkan_ops.py:824` / 模块级 `vulkan_ops.py:3623` / BatchRunner op=1 `vulkan_ops.py:2266` | ❌ numpy `nn_backward.py:105 linear_backward`（gx=go64@w64；gw=(x2.T@go2).T；gb=sum）；**gx/gw 的 matmul 本身可在 GPU 表达**（引擎有 rvc_matmul）但当前未接线 | rvc_matmul（_vulkan.py:11）；无 bias 归约算子（gb 恒 numpy） |
| 6 | leaky_relu | `vits_train.py:433`；纯记录 `record_leaky_relu` `vits_train.py:477` | ✅ BatchRunner op=6 就地 `vulkan_ops.py:2919` / `VulkanContext.leaky_relu_inplace` `vulkan_ops.py:1661`；分段 `leaky_relu_seg_multi` `vulkan_ops.py:3031` | ✅ 链式 GPU：`BatchRunner.leaky_relu_backward` op=22 `vulkan_ops.py:3333`，go 为 BatchTensor 时 `vits_train.py:439/485` 走 GPU；numpy 参考 `nn_backward.py:349` | rvc_leaky_relu（_vulkan.py:39）、op6（_vulkan.py:53-54）、op22 |
| 7 | relu | `vits_train.py:425` | ✅ 模块级 `relu` `vulkan_ops.py:3659`（= `relu_inplace` `vulkan_ops.py:3654`） | ❌ numpy `nn_backward.py:344` | rvc_relu（_vulkan.py:15，in-place） |
| 8 | gelu | `vits_train.py:708` | ✅ 分段 GPU `gelu_seg_multi`（`vulkan_ops.py:2880-3080` 区间，T1.1 hubert 栈）；引擎 rvc 无独立 gelu FFI，走 seg 变体 | ❌ numpy `nn_backward.py:355` | rvc_batch_add_gelu_seg（_vulkan.py:250-252） |
| 9 | sigmoid / tanh | `vits_train.py:716 / 726` | ❌ numpy（引擎 FFI 表无 sigmoid/tanh 算子） | ❌ numpy `nn_backward.py:367 / 374` | 无 |
| 10 | embedding | `vits_train.py:735` | ⚠️ 引擎有 `rvc_embed`（_vulkan.py:35，ids=int32）但 BatchRunner 无录制方法；当前 tape 内 numpy 路径为主 | ❌ numpy `nn_backward.py:384`（ids+grad_out → table 形状 scatter） | rvc_embed（_vulkan.py:35）；emb_g 仅 1 次/步（`vits_train.py:2231`） |
| 11 | einsum | `vits_train.py:745`（bp 内部） | ❌ numpy（bp 用 einsum，如 deweight bp `vits_train.py:840-897`） | ❌ numpy `nn_backward.py:482 einsum_backward`（逐输入重排 expr，要求输入标签互不共享） | 无；einsum_optimize_path lru_cache `nn_backward.py:64` |
| 12 | deweight_norm | `vits_train.py:840`（weight_norm 还原 W） | ❌ numpy（但 **f32 化**：`RVC_TRAIN_DW_F32=1` 默认开 `vits_train.py:1446`；per-step 缓存 `_DWN_CACHE` `vits_train.py:1436`；通用还原 `_deweight_any` `vits_train.py:1426`） | ❌ numpy `vits_train.py:840-897`（bp 内部 einsum "ok,ok->o"） | 无；dec GPU fwd 前一次性还原 `vits_train.py:1934/1951/2105` |
| 13 | layer_norm | `vits_train.py:402` | ✅ 模块级 `vulkan_ops.py:4502`（rvc_layernorm，_vulkan.py:41） | ❌ numpy `nn_backward.py:306` | rvc_layernorm（_vulkan.py:41） |
| 14 | softmax | `vits_train.py:414` | ✅ 模块级 `vulkan_ops.py:4515` / BatchRunner（op=8，`vulkan_ops.py:2880-3080` 区间） | ❌ numpy `nn_backward.py:336` | rvc_softmax（_vulkan.py:43） |
| 15 | 元素级 mul/add/sub/div | mul/add `vits_train.py:784/803`、sub `:821`、div `:830` | mul/add：✅ 模块级 `vulkan_ops.py:3643/3633` + 就地 op3/op4（`vulkan_ops.py:2900/2910`）+ 分段 seg_multi；sub/div：❌ numpy（引擎无子/除算子） | ❌ numpy `nn_backward.py:437-454`（mul_backward go*b/go*a；add_backward copy；div_backward） | rvc_add/rvc_mul（_vulkan.py:13-14）、add_inplace/mul_inplace（_vulkan.py:37-38） |
| 16 | 标量 mul_const / add_const | `vits_train.py:794/812`、记录版 `record_mul_const` | ❌ numpy（**引擎无标量乘**；dec 段 ÷3 用 numpy 断链 `vits_train.py:2059/2153-2155`） | ❌ numpy | 无（zig 可加：折叠进 kernel 或通用 mul） |
| 17 | exp/log/sqrt/pow/neg | `vits_train.py:899-950` | ❌ numpy（引擎无这些超越函数算子） | ❌ numpy `nn_backward.py:456-478` | 无 |
| 18 | 形状算子 reshape/transpose/slice/concat/flip/pad/sum/mean | `vits_train.py:951-1075` | reshape `:951`、transpose `:941`、slice `:960`、concat `:972`、flip `:984`、pad_const `:993`、pad_reflect `:1005`、sum `:1044`、mean `:1058` —— 全部 numpy 簿记（BatchTensor.reshape 纯簿记 `vulkan_ops.py:2000-2064`） | ❌ numpy（`nn_backward.py:510 pad_backward` 裁剪、`518 slice_backward` scatter、`528 flip_backward`）；但 **transpose_b / reduce_rows 已 GPU 化**（见 C 节 op20/op21） | BatchTensor.reshape/transpose/copy `vulkan_ops.py:1963-1966`；slice_batch `:2028` |

### A.2 训练热路径权重形态与数据流

- 生成器权重以 **weight_norm 双参数** `weight_v + weight_g` 加载并直接训练（`load_g_weights` `vits_train.py:1515`；`_reparam_weight_norm` `:1487`）；判别器保持普通权重（`load_d_weights` `vits_train.py:1528`，`_deweight_dict` `:1462`）。
- 判别器权重键：`discriminators.<i>.<convs|conv_post>.<j>.weight|bias`（`vits_train.py:26` 附近 / `:2474-2490`）。
- 训练数据为 f32 磁带（`RVC_TRAIN_TAPE_F32=1` 默认开，`vits_train.py:68-81` `_td/_td_dtype`）；f64 供数值测试。GPU buffer 恒 f32（`_as_f32` `vulkan_ops.py:2160` 等）。

---

## B. AutogradTape 机制

### B.1 数据结构（`vits_train.py:155-198`）

- `class AutogradTape`（`vits_train.py:155`）：记录式自动微分。
  - `self.ops`：`(bp_fn, out)` 列表（`_push` `vits_train.py:181` 追加）。
  - `self.grads`：`{id(array): grad}` 按数组对象 id 累加（同名同对象多算子梯度叠加）。
  - `self.constants`：`mark_const`（`vits_train.py:177`）标记的常数 id 集合——不累梯度、不参与 backward 回传。
  - `reset` / `mark_const` / `_push`（`vits_train.py:155-198`）。
- `backward(seeds=None)`（`vits_train.py:1078-1173`）：
  - seeds 为 `{id(array): grad}` 注入（如 KL 种子 `train.py:537`、mel 种子 `train.py:538`）；无 seeds 时默认最后 op 输出全 1。
  - **逆序遍历 `self.ops`**，逐 op 调用 bp_fn，梯度按 `id` 累加进 `self.grads`。
  - BatchTensor 链式：go 为 BatchTensor 时 GPU 录 gx 留 GPU 传下一层；gw/gb 段末统一下载（T-H7）。
  - 尾部 `_commit_chain_br()` + `_batch_download`（`vits_train.py:1141-1154`）。
  - **常数/广播错误检测**（`vits_train.py:1115-1121`）：同一 ref 收到不同梯度形状 → `RuntimeError("请用 tape.mark_const 标记广播常数")`。
- `grad_of(arr)`（`vits_train.py:1166`）：查 `self.grads[id(arr)]`。
- `release_brs()`（`vits_train.py:1156`）：J15，判别器 BR_FWD 链已下载后释放。

### B.2 记录式 vs 回放式

- 常规 forward：tape 方法内 `_push(bp, out)`，同时算 forward 值（numpy 或 GPU 结果）。
- BR_FWD 阶段（dec/判别器）：**forward 由 BatchRunner 录制并一次 commit 完成**，之后用 `record_*` 纯记录方法只压 bp 不重算 forward（`record_conv1d` `:504`、`record_conv2d` `:446`、`record_leaky_relu` `:477`、`record_identity` `:493`、`record_mul_const`、`record_conv1d_groups` `:535`）。
- 回放：`_br_rec`（`vits_train.py:1814`，把 BatchTensor 输出、输入引用、权重引用打包进 recs）+ `_play_recs`（`vits_train.py:1829`，按录制序调 record_* 并保持 BatchTensor 引用链）。

---

## C. BatchTensor / BatchRunner / 共享机制

### C.1 BatchTensor（`vulkan_ops.py:1895-2064`）

- GPU buffer 句柄包装：持有 `_buf`（底层 buffer id）、`_runner`（归属 BatchRunner）、`shape`。
- `.numpy()`（`vulkan_ops.py:2044`）：未 commit 时**自动 commit + wait + download**（`download` `:690`）；已 commit 直接下载。
- `.reshape()` 纯簿记（`:2000-2064` 区间）；`.slice_batch(lo, hi)`（`:2028`）带 `_view_off` 段视图；`.transpose`/`.copy`（`:1963-1966`）。
- 跨 runner 混用 tensor 会抛 `ValueError`（`_resolve_input` `:2148-2149`）。

### C.2 BatchRunner（`vulkan_ops.py:2066-3546`）

录制式执行：`__init__` 持引擎批次独占锁并 `rvc_batch_begin`（`:2091-2126`）；`add` 系列录制算子 → 一次 `rvc_batch_commit`（`:3364`，一次 submit + 一次 fence-wait；`async_=True` 走 `rvc_batch_commit_async` `:3383`）；`wait` `:3396`；`discard` `:3409`。

**不做 `_THRESHOLD` 回退**——训练路径显式强制 GPU（推理路径才有 `vulkan_ops.py:79` 小张量回退 numpy）。

核心方法：
- `_ensure_begin`（`:2129`）：commit 后再次 add 自动开新批次（懒重置）。
- `_resolve_input`（`:2137`）：`buf`（PersistentBuffer 常驻权重）优先 → BatchTensor/PersistentBuffer 直接用其 buffer → numpy 上传（记入 `_owned`；`RVC_TRAIN_IN_POOL=1` 时走输入池 `_pooled_reserve` `:528`）。
- `_record`（`:2203`）：通用录制 `(op, a_id, b_id, c_id, p0..p9)`，返回 BatchTensor。
- `_alloc_output`（`:2190`，本地池 `_local_pool`；`tensor_done` `:3421` 录制期归还复用；release 时归还全局池）。
- `_flush_up_q`（`:3356`）+ commit 前 `_batch_upload`（J9：录制期攒批上传，一次 `rvc_mem_upload_to_batch` = 一次 staging memcpy + 一次 submit + 一次 fence）。
- `release`（`:3448`）：释放上传/分配 buffer 并作废 tensor、归还引擎批次锁（幂等）。

**算子 → op 编号表**（对应 C ABI `rvc_batch_add`，_vulkan.py:47-55）：

| op | 算子 | 录制方法/行号 |
|----|------|--------------|
| 1 | matmul | `vulkan_ops.py:2266` |
| 2 | conv1d | `vulkan_ops.py:2324`（a=x b=w c=bias，p0..p8 维度 p9=out） |
| 3 | add_inplace | `vulkan_ops.py:2900`（a=a+b） |
| 4 | mul_inplace | `vulkan_ops.py:2910` |
| 5 | conv_t1d | `vulkan_ops.py:2622` |
| 6 | leaky_relu（就地） | `vulkan_ops.py:2919` |
| 7 | copy | `vulkan_ops.py:2934` |
| 8 | softmax | （`vulkan_ops.py:2880-3080` 区间） |
| 19 | transpose（tiled 2D，含 scale 折叠） | `vulkan_ops.py:3286` |
| 20 | transpose_b（[B,C,P]→[C,B*P]，backward gw 用） | `vulkan_ops.py:3308` |
| 21 | reduce_rows（行归约求和，bias 梯度用） | `vulkan_ops.py:3327` |
| 22 | leaky_relu_backward（gx=go*(x>=0?1:slope)） | `vulkan_ops.py:3349` |
| 23 | conv1d_groups fwd | `vulkan_ops.py:2331` |
| 24/25/26 | cg_bwd gx / gw / gb（三合一反向） | `vulkan_ops.py:3915`（FFI `rvc_batch_add_cg_bwd` 等） |

分段/辅助算子：`conv1d_seg`（`:2797`）、`conv1d_seg_multi`（`:2854`）、`copy_seg_multi`（`:2964`）、`add_inplace_seg_multi`（`:2988`）、`mul_inplace_seg_multi`（`:3010`）、`leaky_relu_seg_multi`（`:3031`）、`im2col_1d`（`:2559`，gather 窗）、`im2col_2d`（`:2590`）、`copy_off`（`:3196`）、`conv_t1d_seg`（对应 `rvc_batch_add_conv_t1d_seg`，_vulkan.py:226-233）、`gelu_seg`（`rvc_batch_add_gelu_seg`，_vulkan.py:250-252）、`gru`/`gru_sync`（_vulkan.py:220-225，推理侧 hubert）。

### C.3 链式/共享 BatchRunner

- **chain BR（T-H7/J 系列）**：模块级 `_CHAIN_BR` 共享 BatchRunner（`vits_train.py:109-152`），`_chain_br()` 惰性创建/重建；backward 尾部 `_commit_chain_br()` 一次 commit（替代 1486 次同步往返）；`_release_chain_br()` 每步末释放并清 `_DWN_CACHE`（deweight_norm 缓存，`vits_train.py:559-560`）。
- **共享 BR（阶段H）**：`_BR_SHARED = threading.local()`（`vulkan_ops.py:3558`），`get_shared_br`（`:3561`）/`release_shared_br`（`:3569`），`RVC_TRAIN_BR_SHARED=1` 时训练每步末归还（`train.py:562-565`；默认 0 保零回归）。
- **进程级单例**：`get_context()`（`vulkan_ops.py:3600-3616`，`_context/_context_lock` 双检锁；失败不缓存）。

### C.4 权重常驻（wpers）

- `wpers_get(w, br, tag)`（`vulkan_ops.py:336`）：按 `id(w)` 取 `_WPB` 常驻 PersistentBuffer；miss 时 `persistent_upload`（`:812`）。tag="d"/"g"。
- `wpers_refresh(tag)`（`:354`）：optimizer step 后把 tag 匹配权重最新内容按 VulkanContext 分组、复用 `_batch_upload` 一次刷新（替代 ~200 组逐权重同步；挂在 d_step/opt_g 段，`train.py:499/551`）。
- 用途：判别器 P conv2d fwd 权重 `wpers_get(cwt, br, "d")`（`vits_train.py:2417/2422`）；conv1d/conv2d backward 的 w 用 `wpers_get(w, br, "d")`（`vulkan_ops.py:3965-3968`、conv2d 侧 `:4127` 附近）。

### C.5 缓冲池

- 输出池：`_alloc_output`（`vulkan_ops.py:739`）复用 + `rvc_mem_fill_zero`；**默认 `RVC_OUT_NO_POOL=1` 不复用**（池复用污染高频音质，QF 2026-09-21）。
- 输入池：`_in_pool`（`vulkan_ops.py:163-168`）+ `RVC_TRAIN_IN_POOL=1`（BatchRunner 训练路径 `_pooled_reserve` `:528`）。
- 池化语义：池命中 → reserve + 攒批 `_batch_upload` 补 copy；miss → 新建 buffer（`_pooled_reserve` `:537-549`）。

---

## D. backward 数学清单

### D.1 numpy/f64 参考（`runtime\nn_backward.py`，全部禁止 torch）

| 行号 | 函数 | 数学 |
|------|------|------|
| `:105` | linear_backward | gx=go64@w64；gw=(x2.T@go2).T；gb=g2.sum(axis=0) |
| `:127` | conv1d_backward | im2col `sliding_window_view(x_pad, K_dil)` → gw=`einsum("bctk,bot->ock")`；gx 逐 kk `einsum("bot,oc->bct")` scatter；gb=go64.sum(axis=(0,2))；dilation 插零展开 |
| `:186-194` | _im2col2d / conv2d_backward | 2D im2col + 同型 einsum 收缩 |
| `:267` | conv_transpose1d_backward | 转置卷积对 x/w 求导 |
| `:306` | layer_norm_backward | 均值/方差链 |
| `:336` | softmax_backward | y 参考（前向输出） |
| `:344` | relu_backward | x>=0 掩码 |
| `:349` | leaky_relu_backward | x>=0?1:slope |
| `:355` | gelu_backward | erf 链 |
| `:367` | sigmoid_backward | y(1-y) |
| `:374` | tanh_backward | 1-y² |
| `:384` | embedding_backward | ids 行 scatter 到 table 形状 |
| `:403` | interpolate_linear_backward | 线性插值转置 |
| `:432` | clamp_min_backward | x<min 处 0 |
| `:437-478` | mul/add/div/exp/log/sqrt/pow/neg_backward | 逐元素公式 |
| `:482` | einsum_backward | 逐输入重排 expr_i = out_sub + "," + others + "->" + subs[i]，要求输入标签互不共享 |
| `:510` | pad_backward | 裁剪 |
| `:518` | slice_backward | 零填充 scatter |
| `:528` | flip_backward | 反向 |
| `:532` | repeat_interleave_backward | 累加 |
| `:570-648` | **mel_spectrogram_backward** | reflect pad → 加窗帧 → rfft（余弦/正弦实矩阵转置 `_FFT_COS/_FFT_SIN` 缓存 `:598-604`）→ mag=sqrt(re²+im²+2e-7) → mel 基 matmul 转置 → log(clamp(*,2e-6))；逐 batch 循环 + `np.add.at` 散回 |

f64 参考前向：`nn_conv1d`/`nn_convT`/`nn_layer_norm`/`nn_softmax`/`nn_relu`/`nn_leaky`/`nn_gelu`/`nn_sigmoid`/`nn_interp`（`:788-857`）；`_self_test`（`:691`）在 `__main__` 退出码（`:869`）。

### D.2 GPU 化反向（`runtime\vulkan_ops.py` 外挂）

**conv1d_backward_gpu**（`:3725-4015`，经 `backend.py:337` 分派）：
- gx = conv_transpose1d(grad_out, w, stride, padding, output_padding=opad, dilation)（`vulkan_ops.py:3730`）；opad 补齐量非法（<0 或 ≥stride）回退 numpy（`:3772-3775`）；非对称 padding 回退 numpy（`:3758-3761`）。
- gw = matmul(go^T 展平, im2col(x) 展平)（`vulkan_ops.py:3731-3732`）。
- gb = numpy 归约（引擎无归约算子，`:3733`）。
- **链式分支**（go 为 BatchTensor，`:3786-3800`）：`RVC_TRAIN_C1D_CG=1`（默认）时走 `conv1d_groups_backward_gpu`（groups=1 三合一 op24/25/26，gx (B,C,T)/gw (O,C,K)/gb (O,)）；否则原五算子录（transpose_b op20 + convT op5 + im2col + matmul op1 + reduce_rows op21）。

**conv1d_groups_backward_gpu**（`:3915-4008`）：
- op24/25/26 = gx+gw+gb 一次 batch 录制；p9=out、p10=dilation（`vulkan_ops.py:3965-3968` 附近）；dilation≠1 时 gw 直接出 (O,C,K)。
- `_resolve_input`：x/`cg_bwd x`、w/`cg_bwd w`+`wpers_get(w, br, "d")`、go/`cg_bwd go`。
- 回退：`_cg_bwd_numpy_fallback`（`:4010`，组循环 conv1d_backward）；`RVC_DEBUG_BWD_FALLBACK=1` 打印 traceback（`:3999-4001`）。
- 数值单测 ≤1.3e-5（gx）；`RVC_TRAIN_C1D_CG=0` 关闭（`:3796`）。

**conv2d_backward_gpu**（`:4127-4314`，经 `backend.py:357` 分派）：
- gx = conv_transpose2d(go, w)——**w 原样不转置**（引擎 conv_t2d 权重布局 [C_in,C_out,KH,KW]，取 C_in=O 即 go 通道，`vulkan_ops.py:4134-4138`；曾误加 `w.transpose(1,0,2,3)` 导致恒回退，已修）。
- gw = matmul(go^T 展平, im2col_2d(x) 展平)；go_r 列序必须 batch-major (b,oh,ow)（`:4189-4198`）。
- gb = numpy 归约（`:4313`）。
- 仅 dilation=1（判别器恒 1）；sh/sw<1、ph/pw<0 回退（`:4168-4172`）；opad 非法回退（`:4185-4188`）。
- B==1 时 go [1,O,OH,OW] 直接 reshape 为 [o][oh][ow]（零 copy 视图，`:4196-4198`）。

**leaky_relu_backward**（op22，`:3333`）：gx = go * (x>=0 ? 1 : slope)；x numpy 上传（每层小上传）、go 可 BatchTensor 链上。

### D.3 仍为 numpy 的 backward 清单（Zig 后续可 GPU 化的候选）

linear/conv_transpose1d/layer_norm/softmax/relu/gelu/sigmoid/tanh/embedding/einsum/mel_spectrogram（mel 为 f64 大循环，`:610-648`）/全部形状算子（reshape/slice/concat/flip/pad/sum/mean）/deweight_norm bp/标量 mul、add、sub、div、exp、log、sqrt、pow、neg。

---

## E. 训练循环结构（train_step）

### E.1 主循环（`train.py:614-789`）

`train_main`：加载 G/D 底模 → `AdamW`（`:662-663`）→ 续训恢复（`:666-693`）→ `load_samples`（`:695`）→ 每步采样 batch_size 个样本（默认 3，`RVC_TRAIN_BATCH_SIZE` 可调，`:646`）→ `_cat_batch` 对齐（`:388-408`）→ `train_step` → 每 log_interval 打印、每 save_every 存 `G_{step}.npz` + `resume_state.npz`（`:719-768`）。短样本跳过计数（`:740-741`）。

### E.2 train_step 分段（`train.py:411-580`，RVC_TRAIN_STEP_PROFILE=1 输出）

段序（`train.py:568-569`）：`["g_fwd","wave","prep","d_step","g_disc","kl","melcalc","mel","g_bwd","opt_g","tail"]`。

1. **g_fwd**（`:460-464`）：`net_g.forward(...)` 返回 `(tape, y_hat, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q))`；tape 贯穿 G 步全部反向（VK-01 断链修复：直接用 forward 返回的 tape，`:457-459`）。
   - 生成器结构（`vits_train.py`）：`SynthesizerTrnTrain.forward`（`:2214-2261`）＝ emb_g embedding（`:2231`）+ enc_p TextEncoderTrain（`:1670/1682`）+ enc_q PosteriorEncoder（`:1623/1634`）+ flow ResidualCouplingBlockTrain（`:1795/1801`，层 `:1773`）+ dec GeneratorNSFTrain（`:1970/2019`，dec GPU 段式 `_forward_br` `:2055-2183`）。WN（`:1564`）被 enc_q.enc（16 层）/flow.flows.<i>.enc（3 层）使用。
   - dec 段式前向（`RVC_TRAIN_BR_FWD_DEC=1` 默认，`:2028`）：段1＝conv_pre（`:2076`）+ cond（`:2084-2092`）+ n_ups×(leaky+convT+noise conv1d+add+3×ResBlock Σ/3)（`:2095-2155`）；段2＝leaky(0.01)+conv_post（`:2166-2176`）；`mul_const(1/3)` numpy 断链（`:2153-2155`，引擎无标量乘）；`_play_recs` 纯记录（`:2179`）；ResBlock `_forward_br`（`:1914-1967`：copy+leaky+conv1d+copy+leaky+conv1d+add_inplace 每级）。
2. **wave/prep**（`:470-483`）：`wave_r`/`y_mel` 按 ids*hop 切片（F1 逐样本 slice+concat，`:2246-2255`）；`tape.mark_const(wave_r)/mark_const(y_mel)`（detach 监督目标）。
3. **d_step**（`:485-501`）：独立 `tape_d`（detach_fake=True 复制 y_hat 并 mark_const，`_disc_loss` `:287-289`）→ `_disc_loss`（`:282-309`）算 LSGAN 种子 seeds_d → `tape_d.backward(seeds=seeds_d)` → `net_d.parameters()` 逐参 `grad_of` → `opt_d.step`（`:496`）→ `wpers_refresh("d")`（`:499`）。判别器 BR_FWD 链 J15 释放（`:495`）。
4. **g_disc**（`:504-510`）：G 步**可导**判别器 `_disc_loss(detach_fake=False)` → `_gen_disc_loss`（`:312-368`，J20 对 s_g/fmap 全 BatchTensor 一次性 `_batch_download` `:338-345`；gen=(1-dg)² `:352`；fm=mean|fr-fg|×2 `:364-367`）→ seeds_g/seeds_fm。
5. **kl**（`:512-515`）：`_kl_tape`（`:371-385`）＝ sub/add_const/pow/exp/mul_const/mul/sum/div 链，seed=c_kl 注入（`:537`）。
6. **melcalc/mel**（`:518-534`）：`y_hat_mel = mel_spectrogram_torch(y2)`（f64，`:521-523`）→ `diff=(y_hat_mel-y_mel)*c_mel` → `loss_mel=mean|diff|` → `g_mel = _nb.mel_spectrogram_backward(y2, c_mel*sign(diff), ...)`（`:529-532`，seed 注入 y2 `:538`）。
7. **g_bwd**（`:536-541`）：`tape.backward(seeds=seeds_all)`（seeds_g + seeds_fm + kl + mel 合并）。
8. **opt_g**（`:543-553`）：逐参 `grad_of` → `opt_g.step`（AdamW）→ `wpers_refresh("g")`（`:551`）。
9. **tail**（`:555-573`）：`_release_chain_br()`（`:560`）+ `tape.release_brs()`（`:561`）+ `release_shared_br()`（若 RVC_TRAIN_BR_SHARED=1，`:562-565`）+ 分段计时输出（`:566-573`）。

### E.3 AdamW（`train.py:57-128`）

decoupled weight decay；`params_dict` 原地更新；m/v 全 f32；逐参数 numpy 循环（`:87-104`）：wd → m/b1 → v/b2 → mhat/vhat → `p -= lr*mhat/(sqrt(vhat)+eps)`。`opt_g`/`opt_d = AdamW(...)`（`:662-663`）；`load_state` 续训（`:689-690`）；`lr_now`（`:580`）。

### E.4 判别器（`vits_train.py:2267-2503`）

- `DiscriminatorS`（`:2280`）：6 层 conv1d_groups（`DISCRIMINATOR_S_CONVS` `:2267-2274`）+ post conv1d；BR_FWD=1 时 `forward_br`（`:2311`）整链 op23 录制（`RVC_TRAIN_BR_FWD=1`，`:2300-2302`）。
- `DiscriminatorP`（`:2368`）：reshape 周期（b,c,t//p,p）→ 5 层 conv2d（stride (3,1) pad (2,0)）+ post（pad (1,0)）；BR_FWD=1 时整链录制（`:2400-2444`），权重走 `wpers_get(..., "d")`（`:2417/2422`），record_conv2d/record_leaky_relu 纯记录（`:2430-2441`）。
- `MultiPeriodDiscriminator`（`:2470`）：v2 periods `[2,3,5,7,11,17,23,37]`（v1 无 23/37），discs = S + 8×P（`:2479-2484`）；`forward` 返回 (scores, fmaps)（`:2492-2499`）。
- `discriminator_flatten`（`:2502`）：reshape 展平。

### E.5 损失公式汇总

- D 步：r_loss=mean((1-dr)²)（`:299`）、g_loss=mean(dg²)（`:304`）；种子 dr=-2(1-dr)/n（`:300`）、dg=2dg/n（`:308`）。
- G 步：gen=mean((1-dg)²)（`:352`）；fm=mean|fr-fg|×2（`:364-367`）。
- mel=mean|Δ|×c_mel（`:525`）；KL 链（`:371-385`）× c_kl（`:537`）。
- 返回 loss dict（`:574-580`）。

---

## F. Py↔Zig 边界（ctypes / C ABI）

### F.1 唯一入口：`runtime\_vulkan.py`

- DLL 查找顺序：`RVC_CORE_DLL` 环境变量 → 包内 `engine/zig-out/bin/rvc_core.dll` → 项目根同路径（`:105-116`）。加载失败模块可导入（`has_dll=False`），调用方回退 numpy（`:69-74, 281-286`）。
- 全部 C ABI 签名（`_vulkan.py:6-61` + `:148-270`）：
  - 引擎：`rvc_engine_create/destroy`、`rvc_device_name`、`rvc_probe_extensions`、`rvc_last_error`。
  - 内存：`rvc_mem_upload`（`:8`）、`rvc_mem_download`（`:9`）、`rvc_mem_free`（`:10`）、`rvc_mem_fill_zero`、`rvc_mem_alloc`、`rvc_mem_upload_to`、`rvc_mem_upload_to_batch`、`rvc_mem_download_batch`（`:585` 用法）。
  - 单算子：`rvc_matmul`（`:11`）、`rvc_add`/`rvc_mul`（`:13-14`）、`rvc_relu`（`:15`，in-place）、`rvc_conv1d`（`:16-19`，b=0 无 bias）、`rvc_conv_t1d`（`:20-23`，w=[C_in,C_out,K]）、`rvc_conv2d`（`:24-27`，对称 pad、dilation=1）、`rvc_conv_t2d`（`:28-34`，**无 bias**、w=[c_in,c_out,kh,kw]、dilation=1）、`rvc_embed`（`:35`，ids=int32 原始字节）、`rvc_add_inplace`/`rvc_mul_inplace`（`:37-38`）、`rvc_leaky_relu`（`:39`，slope=f32 位模式）、`rvc_copy`（`:40`）、`rvc_layernorm`（`:41`）、`rvc_softmax`（`:43`）、`rvc_rmsnorm`（`:44`）。
  - 批次：`rvc_batch_begin`（`:46`，重置丢弃未提交）、`rvc_batch_add`（`:47-55`，op 1=matmul 2=conv1d 3=add_inplace 4=mul_inplace 5=conv_t1d 6=leaky_relu 7=copy，其余见 A.1/C.2）、`rvc_batch_add_im2col_1d`（`:216-219`）、`rvc_batch_add_im2col_2d`（`:218-219`）、`rvc_batch_add_gru/gru_sync`（`:220-225`）、`rvc_batch_add_conv_t1d_seg`（`:226-233`，23 参数）、`rvc_batch_add_conv1d_seg`（`:234-239`，17 参数）、`rvc_batch_add_copy_seg/add_seg/mul_seg/leaky_seg/gelu_seg`（`:240-252`）、`rvc_batch_commit`（`:253-254`）、`rvc_batch_commit_async`（`:255-256`）、`rvc_batch_wait`（`:257-258`）、`rvc_batch_discard`（`:259-260`）、`rvc_ts_stats/rvc_ts_reset`（`:261-264`）。
- 错误处理：`_check`（`:312-316`）rc==-1 抛 RuntimeError 带 `last_error`（`:305-309`）。

### F.2 调用拓扑与成本模型

- **逐算子路径**（推理侧/旧训练路径）：upload(1) + dispatch(1) + download(1) ≈ 3+ 次 FFI，每次 submit+fence 同步。
- **BatchRunner 路径**（训练主路径）：N 个算子全部 `rvc_batch_add` 录制（每次 1 次 FFI，零同步）+ `rvc_batch_commit` 一次（1 次 submit + 1 次 fence）→ 同步开销摊薄；J9 上传队列 `rvc_mem_upload_to_batch` 一次 staging memcpy + 一次提交（`vulkan_ops.py:551-595`）；J18 下载 `rvc_mem_download_batch` 一次（`:597-610`）。
- **每次 PCIe 往返**：上传一次、下载一次；wpers 常驻权重省上传（每步 refresh 一次批量覆写，`vulkan_ops.py:354-377`）。
- 引擎批次状态机：`begin → add... → commit` 全程持 `_BATCH_LIFECYCLE_LOCK`（`vulkan_ops.py:2114-2126`），GPU 提交被串行化、CPU 录制/检索可并行（模块 docstring 语义）。

### F.3 引擎能力限制（Zig 移植必须知道）

1. `conv_t1d` 仅对称 padding（非对称 → 回退 numpy，`vulkan_ops.py:3758-3761`）。
2. `conv_t2d` 无 bias、dilation 恒 1（`_vulkan.py:28-34`；判别器恒 1，`vulkan_ops.py:4168`）。
3. **无归约算子**：bias 梯度 gb 恒 numpy 归约（`vulkan_ops.py:3733/4142/4313`）；行归约另有专用 op21 reduce_rows（`:3314`）仅对 [M,N] 行求和。
4. **无标量乘/超越函数**：mul_const（dec ÷3、KL 链）、exp/log/sqrt/pow、sigmoid/tanh、gelu 均无单算子 FFI（gelu 走 seg 变体）→ dec 段 ÷3 用 numpy 断链（`vits_train.py:2059/2153`）。
5. `add_inplace` 不支持广播（cond 段须 repeat 到全形状，`vits_train.py:2081-2088`）。
6. 引擎 buffer 恒 f32；输入数组经 `_as_f32` 转换（`vulkan_ops.py:2160`）；输出经 `_maybe_cast`/`_fdtype_dt`（`vulkan_ops.py:4038-4046`）回输入 dtype。
7. grid.x 上限 `_GRID_POINTS_MAX = 1<<31`：conv1d 输出超限抛 `vulkan_batch_too_large` 由模型层捕获回退（`vulkan_ops.py:2304-2308`；时间维切分 `_conv1d_split_gpu` `:4317` / `_conv2d_split_gpu` `:4410` / `_conv_t1d_split_gpu` `:4360` 用于推理超长音频）。
8. 训练 batch>1（F1，默认 3）→ conv bp 的 go 含 batch 维，gw 的 im2col/transpose_b 需 batch-major 展平（`vulkan_ops.py:4190-4198`）。

### F.4 backend 分派（`runtime\backend.py`）

- `__all__`（`:28-48`）含 conv1d_backward/conv2d_backward 等；`register_backend`（`:57`）；`_probe_vulkan`（`:73`）；模块级注册 `register_backend("vulkan", "runtime.vulkan_ops", probe=_probe_vulkan)`（`:93-97`）。
- `_probe`（`:111`）：`RVC_BACKEND` env 指定 numpy/vulkan/注册名/auto。
- conv1d_backward（`:337-348`）：`_impl("conv1d_backward_gpu")` → vulkan_ops；否则 `_cg_bwd_numpy_fallback`。
- conv2d_backward（`:357-365`）：`_impl("conv2d_backward_gpu")` → vulkan_ops；否则 `nb.conv2d_backward`。
- 推理侧 `backend_vulkan.py`（217 行）是独立 VCBackendBase adapter（policy()="gpu"；pool=True、persistent=True、batch=False、async=False、f16=False，`:209-216`），与训练热路径无关。

---

## 附：关键环境变量开关（Zig 移植验证用）

| 变量 | 默认 | 位置 | 作用 |
|------|------|------|------|
| RVC_TRAIN_TAPE_F32 | 1 | vits_train.py:68-81 | 磁带 f32（1）/ f64（0 供数值测试） |
| RVC_TRAIN_BR_FWD_DEC | 1 | vits_train.py:2028 | dec 前向 GPU 段式（0 回 f64 numpy） |
| RVC_TRAIN_BR_FWD | 0 | vits_train.py:2300/2400 | 判别器 S/P 前向整链 BR 化 |
| RVC_TRAIN_CONV1D_BWD_GPU | 1 | vits_train.py:514 | conv1d bp GPU |
| RVC_TRAIN_CONV2D_BWD_GPU | 1 | vits_train.py:455 | conv2d bp GPU |
| RVC_TRAIN_C1D_CG | 1 | vulkan_ops.py:3796 | conv1d_groups 三合一反向（op24/25/26） |
| RVC_TRAIN_BR_BWD | 1 | vulkan_ops.py:3857（vits_train.py:460/518） | backward 逐算子走 BatchRunner |
| RVC_TRAIN_BR_SHARED | 0 | vulkan_ops.py:3553-3557 | 进程级共享 br（每步末归还） |
| RVC_TRAIN_BR_CHAIN | 1 | train.py:556 | 链式 br 每步末归还 |
| RVC_TRAIN_IN_POOL | 1 | vulkan_ops.py:528 | 输入池化上传 |
| RVC_OUT_NO_POOL | 1 | vulkan_ops.py:739 | 输出池禁用（防污染） |
| RVC_TRAIN_STEP_PROFILE | - | train.py:443-454/568-573 | 分段计时 |
| RVC_TRAIN_BWD_PROFILE | - | vits_train.py:49-65 | bp 分桶计时（退出 stderr top40） |
| RVC_TRAIN_UPLOAD_STATS | - | vulkan_ops.py:3577-3589 | 上传字节统计 |
| RVC_TRAIN_DW_F32 | 1 | vits_train.py:1446 | deweight_norm f32 化 |
| RVC_DEBUG_BWD_FALLBACK | 0 | vulkan_ops.py:3999 | bp 回退打印 traceback |
| RVC_TRAIN_BATCH_SIZE | 3 | train.py:646 | F1 batch 数 |
