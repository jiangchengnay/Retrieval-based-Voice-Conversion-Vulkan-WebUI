# 训练侧 BatchRunner 适用性评估（阶段 A，A1+A2）

> 建立：2026-09-27（训练性能极限优化专项，阶段A）｜A1 调研推理侧 BatchRunner + A2 训练侧适用性评估。

## A1：推理侧 BatchRunner 机制（来源：runtime/vulkan_ops.py L1623-2844）

**机制**：录制式批量提交——积累多次算子调用 → 一次 `rvc_batch_commit`（一次 submit + 一次 fence-wait），把逐次调用的 mutex+submit+同步等待（8-25 ms）摊到整个批次。

**核心类型**：
- `BatchTensor(runner, buf, shape)`：录制期 GPU 中间结果句柄（**录制期不可读**——commit 前只是录制队列里的一笔；`numpy()` 须在 commit 后调用）。
- `BatchRunner(get_context())`：状态机 begin → add... → commit/wait/discard；构造（begin）到 release 全程持有引擎批次锁（独占 begin→add→commit 序列）；**commit 后无 wait 不可 release**。

**API 模式**（实例：hubert.py L711-733）：
```python
br = BatchRunner(get_context())
try:
    h = x[:, None, :]                     # host numpy 输入
    for i, (w, b) in enumerate(convs):     # 权重 = 预上传 buffer id（_weights.get）
        h = br.conv1d(h, w, b, stride=..., ...)   # 输入自动 upload；返回 BatchTensor
        h = br.group_norm(h, gamma, beta, ...)
        h = br.gelu_seg_multi(h)
    br.commit()                            # 一次 submit 全部 dispatch
    out = h.numpy()                        # 下载结果
finally:
    br.release()
```
- 算子方法（_record/_seg_record）：matmul/conv1d/conv2d/conv_transpose1d/leaky_relu/copy/add/mul/gelu/relu/bias_add/gating/attn_qk/attn_sv/banded_attn/transpose/group_norm + *_seg（超限 GPU 内分段）。
- 输入处理：算子方法内部对 numpy 输入自动 upload；权重可预 upload 成持久 buffer（推理侧 `_weights` 缓存）。
- 上限：引擎 batch add 上限（~384 dispatch/commit，模块 docstring 记录）；超限需分段 commit。

## A2：训练侧适用性评估

### 训练热路径算子清单（t5final.prof + 已知结构）
- forward：生成器 conv1d×N + convT1d×N（nn.py:301，3087 次）+ attn（QK/SV einsum 已 matmul）+ 判别器 conv2d×N；总 upload 13572 次/3 步（~2262 次/步）。
- backward：conv1d/conv2d backward 已 GPU（单算子调用）；attn backward numpy matmul；AdamW numpy。
- 瓶颈（T5fix 后 profile）：upload 14.1s/3 步（Python 侧含数据拷贝）、download 3.1s、reshape 7.1s、free 4.1s、einsum 残余、AdamW 3.8s。

### 关键约束（tape 语义）
AutogradTape（vits_train.py:62）记录式：forward 逐算子记 (out, bp_fn)，backward 逆序回放 bp_fn——**bp_fn 需要各算子的输入/输出 numpy 值**。
- BatchTensor **录制期不可读**：合并提交后中间张量在 GPU，commit 后才可下载——若 tape 需逐算子中间值，**必须全部下载回 host**（download 次数不变）。
- **forward 可批量化**（A3）：录一整段算子链 → commit → 逐中间值下载填 tape——省**逐次 submit/wait 包络**，但 download 次数不变、upload 总数据量不变（省的是逐次调用固定开销）。
- **backward 批量化**（A4）：backward 链若整体录制（中间梯度 GPU 内流转、不回 host），省中间 gx 往返——但需改 bp_fn 结构（不走逐 bp_fn 回放）→ 即"训练图整体 GPU 化"雏形（阶段 C）。

### 收益评估（诚实）
- **A3 forward**：省逐算子 submit/wait（GPU 空闲期）+ 部分固定 Python 开销；upload 拷贝总量不变（数据量相同）——预期收益 **中**（保守 1-3s/步，主因 GPU 利用率与 submit 包络）。
- **A4 backward**：中间梯度不落 host → 省 upload/download 往返 + 逐算子 wait——预期收益 **大**（backward 占训练大部分；保守 3-6s/步）。
- 风险：引擎 dispatch 上限（384/commit）——训练链分多段 commit；数值（GPU f32 vs numpy f64 容差——同现役 GPU 算子 ULP 口径）；超限回退（seg 或拆段）。

### 决策
按阶段 A 计划顺序实施：**A3 forward 批量提交（试点）→ 测收益 → A4 backward 批量提交**。先试点**判别器 forward 链**（conv2d 序列，独立无 attn，结构简单）+ 生成器 conv 栈；每项 env 开关可回退（RVC_TRAIN_BR_FWD / RVC_TRAIN_BR_BWD）。

## 遗留
- 推理侧权重预上传（_weights 缓存）模式——训练侧可对固定权重（生成器/判别器参数每步更新——不可预上传！）→ 训练侧输入仍是逐步 upload（参数每步变）——**A3 主要收益= submit 包络**（诚实标注）。
- 引擎 batch_add 上限与超限回退需实施中实测。