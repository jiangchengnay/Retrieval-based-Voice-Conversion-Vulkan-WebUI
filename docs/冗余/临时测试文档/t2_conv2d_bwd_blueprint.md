# T2 Blueprint: GPU-izing `conv2d_backward` (DiscriminatorP 5×conv2d + conv_post)

- 作者：侦察子代理（read-only，未改任何源码）
- 依据 profile：`conv2d_backward` 占 step 50.2%（15.6s / 47.7s），numpy f64 参考 `runtime/nn_backward.py:170-237`
- 先例：VK-02 `conv1d_backward` GPU 化（env gate `RVC_TRAIN_CONV1D_BWD_GPU=1`，vulkan_ops `conv1d_backward_gpu` L2856-2925，backend dispatch L324-331，f32 vs f64 ≤2 f16 ULP 已文档化）
- 结论先行：**推荐 Path B（新增 `conv_t2d.comp` shader + `conv2d_backward_gpu`）**；gw 复用现有 `matmul.comp`，不新增 shader。

---

## 1. 引擎 conv2d 兼容性：**能**

引擎 `conv2d`（engine.zig L889-962，push 见 Conv2dPush L55-70）逐字段核对 DiscriminatorP 参数：

| 判别器参数 | 引擎字段 | 支持情况 |
|---|---|---|
| `stride=(3,1)` | `stride_h=3, stride_w=1` | ✅ 独立双轴字段 |
| `padding=(2,0)` | `pad_h=2, pad_w=0` | ✅ 独立双轴字段（每轴对称、值可不同） |
| `dilation=1` | 无 dil 字段（恒 1） | ✅ |
| `groups=1` | 无 groups | ✅ |
| `output_padding=0` | 无（前向不需要） | ✅ |
| 核 `KH=5, KW=1`（实测，见 §2） | `kh, kw` | ✅（校验 `kh > h + 2*pad_h` 在判别器形状下恒不触发：H≥1 时 5 ≤ H+4） |

shader 侧 `conv2d.comp` load_x（L78-91）对 H/W 双轴独立计算 `ph = oh*stride_h + kh - pad_h`、`pw = ow*stride_w + kw - pad_w`，越界补 0 —— 完全支持 `pad_h≠pad_w`。历史印象"引擎不支持非对称 pad"是误读：引擎限制仅是**每轴内左右对称**，双轴取值可不同。

**结论：判别器 P 的前向 conv2d 已完全落在引擎能力内**（该前向本就通过 vulkan_ops.conv2d 走 GPU，本次只缺反向）。

---

## 2. 权重形状（实测 `assets/pretrained_v2/f0D48k.pth`）

生成器 `f0G48k.pth` 不含判别器；判别器在 **`f0D48k.pth`**（9 个判别器：0=DiscriminatorS，1..8=DiscriminatorP，periods 2,3,5,7,11,17,23,37）。权重以 weight_norm 双参数（`weight_g`/`weight_v`）存储，训练侧 `deweight_norm`（vits_train.py L359-385 / L842-850）还原出实际 `W = g * v/||v||` 后走 `tape.conv2d`。

**DiscriminatorP 核形（weight_v 4D `[O, C, KH, KW]`，全部 period 一致）：**

| 层 | 形状 | stride | padding |
|---|---|---|---|
| convs.0 | `[32, 1, 5, 1]` | (3,1) | (2,0) |
| convs.1 | `[128, 32, 5, 1]` | (3,1) | (2,0) |
| convs.2 | `[512, 128, 5, 1]` | (3,1) | (2,0) |
| convs.3 | `[1024, 512, 5, 1]` | (3,1) | (2,0) |
| convs.4 | `[1024, 1024, 5, 1]` | (3,1) | (2,0) |
| conv_post | `[1, 1024, 3, 1]` | (1,1) | (1,0) |

**关键发现：KH=5、KW=1 —— W 轴核宽为 1**（不是 5×5）。输入平面 `[B,C,H=t//p, W=p]` 的 W 轴（period 宽，2..37）在 W 方向 stride=1、pad=0、KW=1 → **OW=W=p，W 轴无下采样、无混合，逐点线性变换**。真正的卷积/上采样全在 H 轴（stride_h=3, KH=5, pad_h=2）。这使转置卷积的 W 轴成为平凡映射，但引擎 conv_t2d 仍按通用 2D 实现（KH、KW 均支持，不写死）。

conv_post 为 `[1,1024,3,1]`，stride=(1,1), padding=(1,0) → H 轴 stride=1、pad=1、KH=3，W 轴仍逐点。反向时 H 轴 stride=1 不产生上采样插零，更简单。

---

## 3. 反向数学（`nn_backward.conv2d_backward` 的 GPU 等价式）

设前向 `out[b,o,oh,ow] = Σ_{c,kh,kw} x[b,c, oh*sh+kh-ph, ow*sw+kw-pw] * w[o,c,kh,kw]`（+bias），`x` 形状 `[B,C,H,W]`，`w` 形状 `[O,C,KH,KW]`，`go` 形状 `[B,O,OH,OW]`。

**gx**（输入梯度，形状 `[B,C,H,W]`）：
```
gx[b,c,i,j] = Σ_{o,kh,kw} go[b,o,oh,ow] * w[o,c,kh,kw]
  其中 i = oh*sh + kh - ph + ph' ... 整理：
  i = oh*sh + kh（j = ow*sw + kw 同理），仅当 0≤i<H, 0≤j<W
```
即 **gx = conv_transpose2d(go, w, stride, padding, output_padding, dilation=1)**，权重按 `[C_in(=O), C_out(=C), KH, KW]` 布局 —— 对 `w[O,C,KH,KW]` 做 `transpose(1,0,2,3)`。输出长度：
```
len_h = (OH-1)*sh - 2*pad_h + KH         （转置卷积标准式）
opad_h = H - len_h   ∈ [0, sh) 必须成立，否则回退 numpy（同 conv1d 先例 L2892-2897）
len_w 同式；判别器 KW=1, sw=1, pw=0 → len_w = OW = W → opad_w = 0 ✓
```
判别器实际值：H=t//p≈341、OH=114 → `len_h = 113*3-4+5 = 340`，`opad_h = 1 < 3` ✓ 合法。

**gw**（权重梯度，形状 `[O,C,KH,KW]`）：
```
gw[o,c,kh,kw] = Σ_{b,oh,ow} go[b,o,oh,ow] * x_pad[b,c, oh*sh+kh, ow*sw+kw]
```
= im2col(x_pad) 的 GEMM。host 侧：`x_pad = pad(x, H轴(ph), W轴(pw))` → `sliding_window_view((KH_dil,KW_dil))` → stride 切片 → reshape `[B*OH*OW, C*KH_dil*KW_dil]`；`go_r = go.reshape(O, B*OH*OW)`；**`gw = matmul(go_r, xw)` 用现有 `matmul.comp`**（与 conv1d 先例 L2902-2915 完全同构；dilation≠1 时窗口展开 + `::dilation` 压缩还原）。判别器最大一层 `[1024,1024,5,1]`：B*OH*OW ≈ 8×114×2..37 ≈ 2K..34K 行，GEMM 尺寸 ~1024×34K @ 34K×5120，完全在引擎 matmul 能力内。

**gb**：`go.sum(axis=(0,2,3))` numpy 归约（引擎无归约算子，同 conv1d 先例）。

---

## 4. Path A vs Path B

**Path A（gx 用普通 conv2d + 输入翻转/插零）** —— 评估：**劣于 B，不推荐**。
- 数学上 conv_transpose2d 等价于「对 go 按 stride 插零上采样 → 对 w 做空间翻转 → 普通 conv2d」，但：① 引擎现仅 `insert_zeros_2x`（P15b，仅 stride-2，无 stride-3）；② 权重翻转需 CPU 每步一次（O×C×KH×KW 复制，判别器最大 1024×1024×5=5.2M 元素，可接受但多余）；③ 关键：插零后 go 变 `[B,O,3OH,3OW]`（3×3=9 倍点），对 8/9 稀疏输入做普通 conv2d，**MAC 浪费 ~9 倍**，而判别器 OW=p 仅 2..37、OH≈114，稀疏平面下引擎 TILE=16/32/64 几乎全在算零；④ 还需一个普通 conv2d 的调用与中间 buffer 往返。

**Path B（新增 conv_t2d.comp）** —— **推荐**。
- conv_t1d.comp（206 行，已通读）是**直接模板**：`gk' = k*C_in + ci` 归约序、push constant 布局、TILE×TILE 输出瓦片、naive 回退、batch 分段字段全部照抄。2D 化只需：输出平面线性化为 `L_out = H_out*W_out` 的 TILE 归约 + load_x 内把平面索引展开回 `(oh,ow)` 按双轴 stride/pad/opad 寻址（判别器 W 轴小，L_out = 341×p 仍够 TILE 利用）。增量 ~50 行 GLSL。
- 一次 dispatch 完成 gx，无中间稀疏 buffer、无翻转、无插零。
- 判别器核 KW=1 使 W 轴寻址平凡，但 shader 按通用双轴写。

**gw 复用现有 matmul.comp 已确认可行**（§3，先例 conv1d_backward_gpu 同构）——gw 侧不需要新 shader。

---

## 5. 推荐实现步骤（Path B）

> 每步含：改动文件 / 验证 / 预期增益 / 风险。总体默认**关**、env 门禁开（位一致门禁，同 conv1d 先例）。

### Step 0（前置，可选）—— 引擎 conv_t2d 仅支撑反向路径
新增引擎算子 `convTranspose2d`（只被反向调用）。文件：
- `engine/shaders/conv_t2d.comp`（**新**，~250 行，conv_t1d.comp 模板 + 双轴寻址）
- `engine/build.zig`：L37-43 附近加 3 个 `compileShaderD(b, "conv_t2d", "conv_t2d16|32|64", &.{"RVC_TILE=16|32|64"})`；L82-88 加 3 个 `wf.addCopyFile`；L122-128 `shaders.zig` 模板加 3 行 `pub const conv_t2d16|32|64 align(4) = @embedFile(...).*;`
- `engine/src/engine.zig`：新 `ConvT2dPush` extern struct（§5.1 布局）；`BatchPush` union（L92-107）加 `conv_t2d: ConvT2dPush` 成员（注释 L88 "14 u32" 需更新为 20 u32）；`Engine` 结构体加 `kern_conv_t2d16/32/64`（L265-268 区）+ `Kernel.init` ×3（L340-352 区）+ 赋值（L416-419 区）+ deinit（L493-496 区）；`pickConvT2dTile`/`convT2dTile`（仿 L225-249，env `RVC_CONV_T2D_TILE`）；`convTranspose2d`（仿 L807-883：校验 `2*ph ≤ (OH-1)*sh + KH-1`、buffer 尺寸、push、dispatch `gx=ceilDiv(L_out,tile), gy=ceilDiv(c_out,tile), gz=B`）；`batchAddConvT2d`（仿 L1355-1422）。
- `engine/src/ffi.zig`：`pub export fn rvc_conv_t2d`（L260-300 区，签名 19 个 i64：`h,x,w,out,B,c_in,oh,ow,c_out,kh,kw,sh,sw,ph,pw,opad_h,opad_w,h_out,w_out`；无 bias —— gx 无 bias 项，gb 走 numpy）。参数序与 vulkan_ops 调用约定需在 Step 3 一次对齐。
- `engine/test_ffi.py`：新单测（L754-818 conv_t1d 测试模板），构造随机小形状 vs `scipy`/手写 numpy conv_transpose2d 参考，f32 对拍（阈值 1e-3 或 ULP 计数）。
- **验证**：`zig build test`/`test_ffi.py` 全绿；位一致以「引擎 f32 输出 vs numpy f64 参考 cast f16 ≤2 ULP」为准（conv1d 先例口径）。
- **增益**：无（引擎新算子，收益在 Step 2）。
- **风险**：push union 变大（20 u32=80B，Vulkan push limit ≥128B 安全；recorder `push_bytes` 走 `kern.push_bytes` 自动正确，但注释 L88 需改）。`gk` 归约序若与 numpy `Σ_c Σ_kh Σ_kw` 嵌套序不同会有 ULP 差 —— 按 conv1d 先例，f32 引擎 vs f64 参考在 f16 cast 后 ≤2 ULP 已接受，不追求逐位。

### Step 1 —— Python 侧反向接线
- `runtime/vulkan_ops.py`：
  - `BatchRunner`：`conv_t2d`（仿 `conv_t1d_seg` L1964 的整段路径即可，判别器形状远小于 `_GRID_POINTS_MAX`，**不需分段**；`rvc_batch_add_conv_t2d`）—— 可选：先不做 batch，只做单发，判别器反向发生在 tape.backward 的收集阶段，需确认是否走 BatchRunner（conv1d_backward_gpu 用的是 `ctx.conv_transpose1d` 单发路径，conv2d 同构即可）。
  - 模块级 `conv2d_backward_gpu(x, w, go, stride, padding, dilation=1, b=None)`（仿 L2856-2925）：
    - 校验：padding 元组 `(ph,pw)`（可标量→双轴同值）；非对称（ph_l≠ph_r 或 pw_l≠pw_r）→ 回退 numpy；
    - `opad_h/opad_w` 计算 + `<0 or ≥stride` → 回退 numpy；
    - gx：`ctx.conv_t2d(go f32, w.transpose(1,0,2,3) f32, stride, (ph,pw), (opad_h,opad_w), dilation)`；
    - gw：pad + sliding_window_view((KH_dil,KW_dil)) + stride 切片 + reshape + `ctx.matmul(go_r, xw)`；
    - gb：numpy sum；
    - 整体 try/except → 回退 `_nb.conv2d_backward`；返回 cast `_fdtype_dt(x,w,go)`。
- `runtime/backend.py`：新增 `def conv2d_backward(...)`（L324-331 模板）：`_impl("conv2d_backward_gpu")` 有则用，无则 `_nb.conv2d_backward`。
- `runtime/models/vits_train.py` L179-193 `conv2d.bp`：仿 L110-128 加 env gate —— `RVC_TRAIN_CONV2D_BWD_GPU=1` 时 `_be.conv2d_backward(_x,_w,go,stride=s,padding=p,dilation=d,b=_b)`，否则原 `nb.conv2d_backward`。**默认关 → 位一致零回归**。
- **验证**：单测脚本（`_tmp/`，跑完可删）：真实判别器形状 + f0D48k 权重，`conv2d_backward_gpu` vs `nb.conv2d_backward` 对拍 gx/gw/gb（f16 cast 后 ULP 分布；预期 ≤2）；再跑一小段真实训练（`RVC_TRAIN_CONV2D_BWD_GPU=1`）对比 loss 序列（预期 ~1e-5 相对一致，同 conv1d 先例）。
- **预期增益**：判别器 6 层 conv2d 反向全部 GPU 化 —— 占 step 50.2% 的 `conv2d_backward` 主体（gx+gw）脱离 numpy f64 einsum。估算：判别器总 FLOPs（8 判别器 × 6 层）≈ step 的 ~30-40% 计算量转 GPU，step 时间 47.7s → 目标 <20s（含 host im2col 开销）。精确数字以 bench 为准（`_diag/t2_*_perf.md`）。
- **风险**：
  - host im2col（pad+view+reshape+contiguous 复制）每 step 每层一次 —— 判别器最大一层 xw 为 `B*OH*OW × C*KH*KW ≈ 34K×5120 f32 ≈ 700MB` 复制（每 step），这是**带宽瓶颈而非 FLOPs 瓶颈**，可能吃掉部分收益；同 conv1d 先例已接受此设计。缓解选项（后续）：把 im2col 也 GPU 化（新 gather shader）——列为 T2 二期，不在本期。
  - weight `transpose(1,0,2,3)` 每层每 step 一次（f0D48k 最大 1024×1024×5×1 f32 = 20MB，contiguous 复制 ~ms 级，可忽略）。
  - 判别器训练是 weight_norm 双参数：`conv2d_backward` 返回的是**还原后 W 的梯度**，传回 `weight_v/weight_g` 由 `deweight_norm` 自身反向处理（vits_train.py L359 已有手写反向）——**本任务不涉及，零改动**。

### Step 2 —— 回归 + 基准
- 验证：`engine/test_ffi.py` 全绿；`python -m pytest runtime`（若存在）；`RVC_TRAIN_CONV2D_BWD_GPU=1` 跑真实训练 20-50 step，对比无 env 双跑：loss 序列相对差、f16 权重最低位 ULP 分布（记录到 `_diag/t2_conv2d_bwd_perf.md`，含 step 时间前后对比）。
- 预期增益：见 Step 1；若 im2col 带宽瓶颈显著（>50% 剩余时间），结论里标注二期 GPU im2col 的收益上限。
- 风险：训练随机性 —— 双跑必须同 seed 同数据同顺序；判别器 logits 对 gx 的微小差异经 hinge loss 与 8 判别器求和可能放大，ULP 统计以权重差异为准（同 conv1d 先例口径）。

### 文件清单汇总（新增/改动）
| 文件 | 动作 |
|---|---|
| `engine/shaders/conv_t2d.comp` | 新增 |
| `engine/build.zig` | +3 编译 +3 copy +3 shaders.zig 行 |
| `engine/src/engine.zig` | push struct、union 成员、3 kernel 字段/init/赋值/deinit、pick/conv tile、convTranspose2d、batchAddConvT2d |
| `engine/src/ffi.zig` | +rvc_conv_t2d 导出 |
| `engine/test_ffi.py` | +conv_t2d 单测 |
| `runtime/vulkan_ops.py` | +BatchRunner conv_t2d（可选）、+conv2d_backward_gpu |
| `runtime/backend.py` | +conv2d_backward dispatch |
| `runtime/models/vits_train.py` | conv2d.bp env gate |
| `_diag/t2_conv2d_bwd_perf.md` | 新增基准记录 |

### 关键风险与位一致控制（汇总）
1. **位一致门禁**：`RVC_TRAIN_CONV2D_BWD_GPU` 默认 `"0"`，严格位一致路径不变；GPU 仅显式开启。文档化 ≤2 f16 ULP 容忍（conv1d 先例 L111-118 同口径）。
2. **回退矩阵**（conv2d_backward_gpu 内）：非对称 pad / opad 非法 / dilation 异常 / 引擎异常 / 形状不支持 → `_nb.conv2d_backward`（f64 精确）。
3. **归约序**：conv_t2d.comp `gk' = kh*(KW*C_in) + kw*C_in + ci` 与 numpy `einsum` 嵌套序不必逐位一致 —— 接受 f32 vs f64 ULP（同 conv1d）。
4. **W 轴平凡核**（KW=1, sw=1, pw=0）会在 shader 内自然退化为逐点，但实现仍通用，避免特判分支。
5. **不做的事**（本期明确排除）：GPU im2col（gw 二期）、conv_t2d 分段（判别器形状不触发）、DiscriminatorS 的 conv1d_groups（已有 GPU 路径）、判别器 weight_norm 反向（已有）。
