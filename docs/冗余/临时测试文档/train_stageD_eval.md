# 阶段 D：Python/内存/调度优化（进度与评估）

> 建立：2026-09-27（训练性能极限优化专项）｜目标：3-5s→2.5-4s（当前 19.5s，阶段 A 最终）。

## D1：profile 重测（A4 v1 后，d1.prof，3 步）

| 热点 | 耗时/3 步 | 次数/3 步 | 分析 |
|---|---|---|---|
| upload | 14.5s | 19752 | backward 每 bp 输入上传（go_f/xw/w）；A4 v1 未减次数（每算子输入必须传） |
| reshape | 6.5s | 53944 | im2col 组装（sliding_window+copy 为主，数据搬运必需）+download reshape |
| free | 5.1s | 29628 | **A4 v1 br 每 bp release 释放 owned buffer**（输入+输出 ~6/调用） |
| download | 3.1s | 9876 | 每 bp gx+gw 下载（必需） |
| astype | 3.0s | 33536 | f32→f64（tape 精度链，必需） |
| _conv2d_np/_conv1d_np | 3.7s | 5253 | forward numpy matmul（T3 后残余） |
| leaky_relu_backward | 1.5s | 783 | numpy elementwise |
| _pad_simple | 1.06s | 10645 | backward x_pad（np.pad） |

## D2：内存池（实测）

- **输出池（RVC_OUT_NO_POOL=0）实测无收益**（19.83/20.13/20.10s vs A4 v1 19.5s，+0.5s）——fill_zero（复用前 GPU 填零）抵消 free 节省（同 T4 评估结论）。
- **输入池（完成，默认开）**：backward 每 bp 的输入 buffer（go_f/xw/w 等 ~6584 次/步 alloc+free）池化复用——**输入全量覆写安全**（无输出池的 fill_zero 问题）——引擎 rvc_mem_upload_to（覆盖写已有 buffer）+ ctx._in_pool + BatchRunner._resolve_input 池化路径（RVC_TRAIN_IN_POOL=1 默认开）。
- **修复记录**：rvc_mem_upload_to 未绑定 ctypes argtypes（u64 bid 溢出→引擎调用异常→conv1d backward 全量回退 numpy 35s）→ 补 _vulkan.py 绑定。
- **收益（低负载 3 步中位）**：**18.17 / 18.25 / 18.13s（~18.2s）**——-1.3s vs A4 v1（19.5s），**-12% vs 20.7s 基线**；零回归（IN_POOL on/off maxdiff=0）＋ loss 全有限。

## D3：调度（评估）

- 异步提交：backward bp 间有数据依赖（go 链）→ 无法异步化；判别器 S 层间同（依赖）。
- 双缓冲/减少等待：A4 v1 已一次 commit/调用——无更多。
- **跳过**（依赖约束）。

## D3 深化：异步流水线评估（R13，GPU 瓶颈后）

- **现状**：每 bp 同步（上传→commit→wait→下载）——CPU 在 wait 中空闲；wall=GPU 执行+传输（E5 证实 CPU 有空闲）。
- **方案**：backward 的 br 用 commit_async + 下一 bp 准备时 wait——GPU 执行与 CPU 准备重叠（流水线）。
- **障碍**：
  1. bp 间 go 链依赖（判别器 S/P 层间、生成器链）——**同链无法流水**（下 bp 输入=上 bp 输出）。
  2. **可流水子集**：判别器 S conv1d_groups 的**组间**（独立）+ 判别器 P 的 **8 个判别器之间**（独立）——但 A4 v3 实测组间合并 wall 无收益（回 host 抵消）——**流水线同样受回 host 约束**（每组/每判别器输出必须回 host 才轮到下一段）。
  3. buffer 生命周期（async wait 前 buffer 在用——释放顺序复杂）。
- **结论**：**异步流水线在"回 host 约束 + 依赖链"下无安全收益**（同 A3/v3 教训）——**跳过**。GPU 瓶颈的解除需减少 GPU 工作（红线内已尽）或放开红线。

## D4：JIT（numba，评估）

- numba 0.67.0 已装（用户许可"numba 已有"）。
- **评估：收益低**——im2col 组装主成本是数据搬运（ascontiguousarray 拷贝），numba 无法省拷贝（同样要构造 xw）；Python 视图链簿记 ~0.2-0.5s/步。
- 数值风险（手动 im2col 易错）+首次编译慢（秒级）。
- **记录跳过**（收益/风险比差）。

## 决策

- 下步实施：**D2 输入池**（唯一明确收益项）。
- 之后：阶段 E（新 profile 挖 + 候选评估）或回到 upload 削减（次数层面无法减——记录）。

## 遗留候选

- upload 次数削减（引擎级/架构级——超当前范围，阶段 E 评估）。
- GPU 原子归约（C4）、引擎 leaky backward（判别器链——阶段 E 若需要）。