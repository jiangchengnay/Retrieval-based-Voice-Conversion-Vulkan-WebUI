# T1 训练遗留风险复核（TRAINING_REPORT §5 五条 + P-TRAIN-003）

> 执行：T1 训练遗留风险复核工程师｜日期：2026-09-27（续 T 会话）
> 范围：`runtime/train/TRAINING_REPORT.md` §5 登记的五条训练遗留风险（§5.1 weight_norm 简化 / §5.2 判别器 pad 近似 / §5.3 batch=1 / §5.4 性能 / §5.5 mel rfft 伴随）+ P-TRAIN-003（enc_q 采样噪声不受 seed 控制）
> 纪律：只做代码/文档级**静态复核**，未跑训练；未改动任何文件（仅产出本报告）；每条结论附 `文件:行号` 依据；无法静态确认的标注"未验证"及原因。
> 强制收尾项：验证 R-COMMON-008（`docs/风险/02-解决方案清单.md`）声称的"判别器 pad 近似与 weight_norm 简化已由 P2/dae5885+57748eb 解决"是否属实——已用 `git log --oneline dae5885 -3` / `git show --stat dae5885` / `git show --stat 57748eb` 核实两 commit 存在且改动训练侧代码，并与当前代码逐一对照（见 §1/§2）。

---

## §0 复核方法

1. **只做静态复核**：读代码（read/grep）、对照文档（TRAINING_REPORT / 01-问题清单 / 02-解决方案清单 / _diag 验收与修复报告）、git 查提交。**不跑训练**（红线）。
2. 行号口径：以 read/grep 工具输出为准（`vits_train.py` read 总行 1493 与 `Get-Content .Count` 1416 不一致，已用 grep 与 read 相互印证，结论行号均取自 read/grep）。
3. 判定口径：
   - **已解决** = 当前代码已消除报告所述近似/缺陷，且有 `文件:行号` 证据；
   - **部分解决** = 有实质改进但仍存在未消除部分；
   - **未解决** = 报告所述状态在当前代码中仍存在。
4. 数值结论（mel rel=4.3e-4、torch 对照 2e-3、单步耗时等）为**引用既有实测报告**（TRAINING_REPORT / _diag/vk0x / gb_train_recheck），本次未复测——静态复核范围不包含重跑，引用处均已注明来源。
5. P2 双 commit 核实：`dae5885`（weight_norm 训练参数化，vits_train.py +228 行）与 `57748eb`（DiscriminatorP reflect pad，vits_train.py +23 行）均存在于 git 历史并改训练侧代码 → R-COMMON-008 声称的"已由 P2 解决"在提交层面**属实**（逐条判定见下）。

---

## §1 风险① weight_norm 参数化被简化（TRAINING_REPORT §5.1）→ **已解决**

**报告原述**：`runtime/train/TRAINING_REPORT.md:97-101` —— 训练权重加载时按 `W = v·(g/‖v‖)` 还原为普通权重并以普通权重为自由参数（优化器直接更新还原权重）；转回推理格式用 `weight_v = W`、`weight_g = ‖W‖` 重新参数化（`deweight_norm(v,g) = W` 恒等）。

**当前代码现状**（逐项对照）：

| 证据点 | 位置 |
|---|---|
| 可导 `deweight_norm` 算子：前向 f32 还原 `W = v·(g/‖v‖)`（逐第 0 维通道 L2 范数），反向手写 g/v 梯度 | `runtime/models/vits_train.py:359-415` |
| `_reparam_weight_norm`（参数化工具） | `vits_train.py:866` |
| `load_g_weights` 返回 weight_v + weight_g 双参数（生成器底模） | `vits_train.py:894-904` |
| `_tape_conv`：w_g 非 None 时经 `deweight_norm` 还原后再卷积 | `vits_train.py:936-940` |
| `WNTrain`（flow/enc_q 共用）以还原权重训练 | `vits_train.py:943-996` |
| `GeneratorNSFTrain`：`up_w = tape.deweight_norm(...)`（L1272-1273） | `vits_train.py:1262-1290` |
| 推理侧 `_deweight_norm`：语义一致（逐第 0 维通道 L2） | `runtime/models/vits.py:408-434` |
| savee 转推理格式：`_WN_LAYER_RE` 把普通 `X.weight` 拆成 `X.weight_v` + `X.weight_g` | `runtime/train/process_ckpt.py:77-83` |
| 判别器 `load_d_weights` 保持普通权重（**正确**：原版判别器本无 weight_norm，非近似） | `vits_train.py:907` |

**git 层核实**：`dae5885`（P2，weight_norm 训练参数化）存在，`git show --stat` 确认 vits_train.py +228 行，与上述代码对应。

**判定：已解决（有据）**。训练侧已由可导 `deweight_norm` 算子完整还原 weight_norm 语义，梯度沿还原权重传导；savee 收尾转回 `weight_v/weight_g` 推理格式。**遗留语义差异**（非缺陷，报告自述为"以还原权重为参数"的常见移植做法）：梯度方向与原版 v/g 双参数化不同，数值代价为 torch 对照差异（m_p/logs_p 2~4e-6、enc_q m_q/logs_q 2e-4~5e-4、z/z_p/y_hat ~2e-3，`TRAINING_REPORT.md:118-120`），属已接受设计。R-COMMON-008 声称**属实**。

---

## §2 风险② 判别器 DiscriminatorP reflect pad 用常量 0 pad 近似（§5.2）→ **已解决**

**报告原述**：`TRAINING_REPORT.md:102-104` —— reflect pad 用常量 0 pad 近似（pad 长度 < period，边界帧对 loss 贡献可忽略）；判别器 S 的 groups conv 已按 groups 分块实现（无近似）。

**当前代码现状**：

| 证据点 | 位置 |
|---|---|
| DiscriminatorP 前向：`t % p != 0` 时——tape 路径 `tape.pad_reflect(x, 0, n_pad, axis=-1)`（**真 reflect**） | `vits_train.py:1422` |
| 同上，非 tape 路径 `np.pad(x, ..., mode="reflect")`（真 reflect） | `vits_train.py:1420` |
| `pad_reflect` 算子实现（bp 裁剪 pad 区、镜像映射完整） | `vits_train.py:523-540` |
| DiscriminatorS：tape 路径逐 groups 走 `tape.conv1d_groups`（L1395），非 tape 路径 `_conv1d_groups_np` 按 groups 分块（L1388） | `vits_train.py:1384-1400`、`1445-1457` |
| `conv1d_groups` tape 算子（groups 分块前向 + 逐组反向） | `vits_train.py:132-177` |

**git 层核实**：`57748eb`（P2，DiscriminatorP reflect pad）存在，vits_train.py +23 行；当前代码已无"常量 0 pad"路径（L1420/1422 均为 reflect）。

**判定：已解决（有据）**。当前代码无论 tape/非 tape 路径均为真 reflect pad；DiscriminatorS groups conv 无近似（分块实现）。R-COMMON-008 声称**属实**。

---

## §3 风险③ batch=1 固定（§5.3）→ **未解决（当前实现仍 batch=1，属已知限制）**

**报告原述**：`TRAINING_REPORT.md:105-107` —— `train_step` 与数据管线按 batch_size=1 实现；tape 算子均按 B 维广播，扩展 batch>1 只需 collate 与切片逻辑。

**当前代码现状**：

| 证据点 | 位置 |
|---|---|
| `train_step` docstring 明确"batch_size=1 约定" | `runtime/train/train.py:352` |
| `batch_size` 参数仅进入内存建议打印（注释自述"当前实现按 batch=1 采样，该值供后续批量扩展参考"） | `train.py:505-512` |
| 训练循环每步 `full[int(rng.randint(0, len(full)))]` 抽**单样本** → `fs.aligned()` | `train.py:582-584` |
| `aligned` 返回 `phone[None]/pitch[None]/...`（B=1 单样本 dict） | `train.py:274-275` |
| `sid = np.array([0], dtype=np.int64)`（B=1） | `train.py:376` |
| 切片按单样本：`ids0 = int(ids_slice[0])`、`wave_r = wave[:, ids0*hop:...]`、`y_mel = spec_mel[:, :, ids0:ids0+seg_f]`、`y2 = tape.reshape(y_hat, (1, -1))` | `train.py:388-391`、`419` |
| **已具备的 B 广播能力**：`_reduce_to` 广播归约（shape[d]==1 且 g>1 时 sum keepdims） | `vits_train.py:749-765` |
| `rand_slice_segments_np` 按 b 维循环逐样本切片（ids per-b） | `vits_train.py:780-789` |
| tape 基础算子按 B 维 numpy 广播（conv/linear/reshape 等） | `vits_train.py:90-214` |

**判定：未解决（有据）**——batch=1 固定仍是当前实现，与报告一致；但**改造面已被报告与代码确认收窄**：tape 算子与 `_reduce_to` 已按 B 广播，`rand_slice_segments_np` 已逐样本切片，真正需要改的只是**数据组织（collate）与 train_step 的前端切片逻辑**（ids0 单值 → 逐样本 ids、wave_r/y_mel 按 B 切）。具体成本评估见 §8.3。

---

## §4 风险④ 性能：单步 27-40s，纯 numpy einsum 瓶颈（§5.4 + P-TRAIN-008/R-TRAIN-008）→ **部分解决**

**报告原述**：`TRAINING_REPORT.md:108-111` —— 单步约 27~40s（P≈80-120 帧、含 D 步 9 判别器、128 维 mel backward）；瓶颈在纯 numpy einsum 的 conv 反向（判别器 kernel 41 groups conv 最贵）与 mel backward cos/sin 矩阵乘。
**P-TRAIN-008**（`docs/风险/01-问题清单.md:488-493`）：训练侧卷积/线性全部走模块内纯 numpy，不经 `runtime.backend` → 训练算子 0 个 GPU 化。

**当前代码现状**：

| 证据点 | 位置 |
|---|---|
| 前向算子：注释明确"内联 numpy，避免 backend/Vulkan 分派对 tape 干扰" → **前向仍 0 GPU** | `vits_train.py:638-640` |
| `conv1d` bp：`RVC_TRAIN_CONV1D_BWD_GPU=1` 走 `backend.conv1d_backward`（GPU），**默认走 numpy**（逐位等于改前） | `vits_train.py:110-128`（门禁 L119） |
| `conv1d_groups` bp：同上门禁（逐组走分派） | `vits_train.py:148-175`（门禁 L152） |
| `conv2d` bp：**纯 numpy**（`nb.conv2d_backward`，无 GPU 分支） | `vits_train.py:185-191` |
| `conv_transpose1d` bp：纯 numpy | `vits_train.py:204-212` |
| `linear` bp：纯 numpy（训练中占比小） | `vits_train.py:95-100` |
| backend 分派位（VK-02 / R-TRAIN-008 新增）：`conv1d_backward` → vulkan 有则 GPU、无则回退 numpy | `runtime/backend.py:318-331` |
| `nn_backward.py` 全文件无 `runtime.backend` 调用（grep 未见） | `runtime/nn_backward.py` |

**实测量化**（引用 `_diag/vk02_train_perf.md`，2026-09-26 VK-02）：

| 项 | 数值 | 出处 |
|---|---|---|
| 热点占比 | conv2d_backward ~50%、conv1d_backward ~24%、conv2d/conv1d forward ~25% | vk02_train_perf.md:9-10 |
| 默认 numpy 单步 | 47.7s（落入 VK-01 基线 32-53s 区间） | vk02_train_perf.md:4,66 |
| GPU opt-in（env=1） | 31.9s（**-33%**） | vk02_train_perf.md:67 |
| conv2d_backward 不改原因 | 引擎缺 conv2d_transpose 反向算子，grad_x 无法用引擎算子表达；f32 vs f64→f16 参考无法逐位一致 | vk02_train_perf.md:16-17,78 |
| mel backward 占比 | 0.13%（引擎缺算子，非瓶颈） | vk02_train_perf.md:83 |
| 真实 2.5s 样本实测 | 213s/步（gb_train_recheck，float32 全尺寸）→ 800 步 ≈ 47h | _diag/gb_train_recheck.md:30,109 |

**判定：部分解决（有据）**：
1. P-TRAIN-008 原文"训练算子 0 个 GPU 化"**已不成立**——当前表述应为：**前向 0 个 GPU；反向 conv1d / conv1d_groups 已具备 GPU opt-in（默认关，位一致门禁：引擎 f32 vs numpy f64→f16 参考 ≤2 f16 ULP 差异，vk02_train_perf.md:12-14,51-58），conv2d / conv_transpose1d / linear 仍纯 numpy**。
2. **默认路径性能未提升**（27-40s/步维持，真实样本 213s/步）；opt-in 提供 -33%。
3. 最大热点 conv2d_backward（~50%）**仍未解决**，需引擎新增 conv2d_transpose（VK-02 遗留，vk02_train_perf.md:87）。
4. 前向 GPU 化（conv2d/conv1d forward）受精度门禁阻塞：tape f16/f64 vs 引擎 f32 非逐位一致，需先统一训练 f32（vk02_train_perf.md:79-80,88-89）。

---

## §5 风险⑤ mel backward 的 rfft 伴随（§5.5）→ **已解决（精确伴随，非近似）**

**报告原述**：`TRAINING_REPORT.md:112-115` —— 用余弦/正弦实矩阵精确实现 rfft 转置（`grad_x = Σ gre·cos − gim·sin`）；float64 参考前向 rel=3.9e-9；float32 前向数值梯度受 f32 量化噪声限制（eps=1e-3 时 rel=4.3e-4，仍 < 1e-2 宽松阈值）；reflect pad 镜像路径在反向中完整处理。

**当前代码现状**（`runtime/nn_backward.py:544-622` `mel_spectrogram_backward`）：

| 证据点 | 位置 |
|---|---|
| `_FFT_COS/_FFT_SIN` 实矩阵全局缓存（按 n_fft 建 `theta = 2πkn/N` 的 cos/sin） | `nn_backward.py:566-578` |
| 前向链：reflect pad → hann 窗帧 → rfft → mag=sqrt(re²+im²+2e-7) → mel 基 matmul → log(clamp 2e-6)（链式反向入口） | `nn_backward.py:580-601` |
| 梯度链：`g_mag = mb64.T @ g_mel_in`；`g_re/g_im = g_mag·(S.real/im / mag)` | `nn_backward.py:603-605` |
| **rfft 精确伴随**：`grad_x = Σ gre·cos − gim·sin`（`g_frames = g_re.T @ _FFT_COS - g_im.T @ _FFT_SIN`） | `nn_backward.py:606-607` |
| reflect-pad 镜像映射散回原始 y（`np.add.at`，左右 pad 镜像索引） | `nn_backward.py:610-621` |
| 输出 cast 回消费 dtype（`_fdtype(y, grad_mel)`） | `nn_backward.py:622` |
| 训练侧消费：mel 损失梯度经该函数注入 tape（f64 参考 mel 前向） | `runtime/train/train.py:419-431` |

**判定：已解决（有据）**——rfft 伴随用 cos/sin 实矩阵**精确实现**（数学上是转置，非近似）；reflect pad 镜像路径完整；float32 下 4.3e-4 属 **f32 量化噪声限制**（报告已注明，`TRAINING_REPORT.md:114`），且有 1e-2 宽松阈值依据，非算法错误。性能占比 0.13%（vk02_train_perf.md:83）非瓶颈。R-COMMON-008 声称中本项未涉及"已解决"（其步骤 1 含"mel f32"复核项），本复核确认：**数学正确、精度局限有据、非瓶颈**。

---

## §6 附加复核 P-TRAIN-003（enc_q 采样噪声走全局 np.random.randn）→ **未解决（仍存在）**

**问题清单**：`docs/风险/01-问题清单.md:453-458` —— `enc_q` 采样噪声走全局 `np.random.randn`，不受传入 seed 控制 → 同 seed 训练不可复现。

**当前代码现状**：

| 证据点 | 位置 |
|---|---|
| **缺陷代码仍在**：`if randn is None: randn = np.random.randn(*m.shape).astype(np.float32)`（用**全局 np.random**） | `vits_train.py:1020-1021` |
| `train_step` 调用 `net_g.forward(...)` 时**未传 randn** → 触发 L1020 的全局随机源 | `runtime/train/train.py:383-385` |
| `train_step` 的 rng（`RandomState(seed)`）只控制 SineGen 噪声（`forward` L1330-1334）与 `rand_slice_segments_np`（L1345-1346） | `train.py:367-368`、`vits_train.py:1330-1334,1345-1346` |
| **修复路径已预留**：`forward` 签名带 `randn=None`（L1322）、传非 None 时 `tape.mark_const(randn)`（L1350-1351）——只差 train_step 注入或 enc_q 改用 rng | `vits_train.py:1322,1350-1351` |

**实测影响证据**（FIXED_SEED=123 双跑，均为脚本层 `np.random.seed(123)` 等效补偿）：
- 未固定全局种子：双跑 loss 不一致（d=3.7191 vs 3.5730，total=276.62 vs 278.44）；随机源定位 = vits_train.py:997 的 `np.random.randn`（`_diag/vk01_acceptance_closeout.md:19-22`）。
- 脚本层固定全局种子后：loss 6 字段 absdiff=0、G_2.npz 560 键 maxdiff=0（`vk01_acceptance_closeout.md:24-27`）；tape 修复后重验仍逐位一致（`_diag/vk01_tape_fix.md:73-74`）；独立复核双跑逐位一致（`_diag/gb_train_recheck.md:79-81`）；VK-02 记录"双跑需先固定全局 np.random.seed(123)"（`_diag/vk02_train_perf.md:90-91`）。

**判定：未解决（有据）**——代码仍存在（`vits_train.py:1020-1021`），与问题清单描述一致。工程上已由**脚本层 `np.random.seed(123)` 等效补偿**（多份验收报告实测逐位一致，且 `vk01_acceptance_closeout.md:69` / `vk01_tape_fix.md:81` 均登记为遗留）。**正式修复成本极低**（1-2 行）：train_step 传 `randn=rng.standard_normal(...)`，或 `enc_q` 前向接受 rng 参数替代全局 `np.random`——修复路径已被现有签名（`randn` 参数 + `mark_const`）预留。

---

## §7 结论汇总表

| 条 | 风险 | 状态 | 依据（文件:行号） | 影响 | 建议处置 |
|---|---|---|---|---|---|
| ① | weight_norm 参数化被简化（§5.1） | **已解决** | `vits_train.py:359-415,866,894-904,936-940,943-996,1272-1273`；`process_ckpt.py:77-83`；git `dae5885` | 梯度方向与原版 v/g 参数化有差异（已接受；torch 对照 2e-3 量级，`TRAINING_REPORT.md:118-120`） | 无需动作；若追求与原版逐位一致需重写 v/g 双参数训练（成本高、收益低，不建议） |
| ② | DiscriminatorP reflect pad 常量 0 近似（§5.2） | **已解决** | `vits_train.py:1420,1422,523-540,1384-1400,1445-1457`；git `57748eb` | 无（已真 reflect；S 的 groups conv 无近似） | 无需动作 |
| ③ | batch=1 固定（§5.3） | **未解决**（已知限制） | `train.py:352,505-512,582-584,274-275,376,388-391,419`；`vits_train.py:749-765,780-789` | 单句/步；与 P-TRAIN-015 全量预计算叠加内存压力；性能瓶颈在算子侧而非 batch | 建议维持 batch=1；若改造见 §8.3 成本评估（算子已 B 广播，改动集中在 collate+切片） |
| ④ | 性能：单步 27-40s 纯 numpy einsum 瓶颈（§5.4 / P-TRAIN-008） | **部分解决** | 前向 0 GPU：`vits_train.py:638-640`；反向 conv1d/groups GPU opt-in 默认关：`vits_train.py:110-128,148-175`、`backend.py:318-331`；conv2d/conv_t1d/linear 纯 numpy：`vits_train.py:185-191,204-212,95-100`；量化：`vk02_train_perf.md` | 默认 27-40s/步（真实样本 213s/步，gb_train_recheck.md:30）；opt-in -33%；最大热点 conv2d_backward ~50% 未 GPU 化 | 高优先：引擎补 conv2d_transpose（预估再 -50%，合计 ~60-70%）；前向 GPU 化需先统一训练 f32；opt-in 启停待 Lead 决议（vk02_train_perf.md:92-93） |
| ⑤ | mel backward rfft 伴随（§5.5） | **已解决** | `nn_backward.py:544-622`；`TRAINING_REPORT.md:112-115` | f32 梯度 4.3e-4 量化噪声（<1e-2 阈值）；占比 0.13% 非瓶颈 | 无需动作；可选 mel 前向缓存（低优先） |
| ⑥ | P-TRAIN-003：enc_q 噪声不受 seed 控制 | **未解决**（有等效补偿） | `vits_train.py:1020-1021`；`train.py:383-385,367-368`；`01-问题清单.md:453-458`；补偿证据：`vk01_acceptance_closeout.md:24-27`、`vk01_tape_fix.md:73-74`、`gb_train_recheck.md:79-81` | 同 seed 双跑依赖脚本层 `np.random.seed(123)` 补偿（已多轮实测逐位一致）；正式复现门禁需将 randn 纳入 seed 控制 | 低优先 1-2 行修复（randn 注入 rng / enc_q 接受 rng）；修复路径已被签名预留（`vits_train.py:1322,1350-1351`） |

**R-COMMON-008 强制验证结论**：声称"判别器 pad 近似与 weight_norm 简化已由 P2/dae5885+57748eb 解决"——**属实**（两 commit 存在且对应改动在当期代码中完整生效，见 §1/§2）。

---

## §8 给 T2 的输入

### 8.1 训练侧算子热点清单（引用 `_diag/vk02_train_profile.md` / `vk02_train_perf.md:9-10`，2026-09-26 VK-02 实测）

| 热点 | 单步占比 | 现状 | 出处 |
|---|---|---|---|
| conv2d_backward（DiscriminatorP 卷积反向，含 kernel 5/stride 3 与 post conv） | ~50% | 纯 numpy，无 GPU | vk02_train_perf.md:78 |
| conv1d_backward（生成器 WN/flow + 判别器 S 反向） | ~24% | GPU opt-in（默认关） | vk02_train_perf.md:26 |
| conv2d/conv1d forward | ~25%（15%+10%） | 纯 numpy | vk02_train_perf.md:79-80 |
| conv1d_groups forward（DiscriminatorS） | ~1.8% | 纯 numpy（引擎无 groups 算子） | vk02_train_perf.md:81 |
| mel_spectrogram_backward | ~0.13% | 纯 numpy（引擎缺算子，精确伴随已实现） | vk02_train_perf.md:83 |

### 8.2 可 GPU 化候选（按收益排序）

1. **引擎新增 `conv2d_transpose` 反向算子** → `conv2d_backward`（~50%）GPU 化：预估单步再降 ~50%，合计理论 ~60-70%（`vk02_train_perf.md:71-72,87`）。需同步做位一致/1LSB 门禁验证（参考 conv1d_backward 的验证流程 `vk02_train_perf.md:34-58`）。
2. **前向卷积 GPU 化**：前提 = 训练前向统一 f32（底模 float16 已升 f32，`train.py:464-474`；但 tape 内中间张量仍 f16/f64 混合，`vk02_train_perf.md:79-80`）——属精度统一任务，需评审。
3. **`RVC_TRAIN_CONV1D_BWD_GPU=1` 默认开启与否**：技术验证已完成（-33%、1LSB 有据、双跑非逐位一致但收敛趋势不变），**启停是 Lead 决策**（`vk02_train_perf.md:92-93`）；若验收门禁放宽为"loss ~1e-5 级一致"，可默认开。
4. 低优先：mel 前向缓存（占 0.13%）；conv1d_groups 引擎算子（占 1.8%）。

### 8.3 batch>1 改造成本评估

**已具备（零改动）**：
- tape 基础算子按 B 维 numpy 广播（`vits_train.py:90-214`）；
- `_reduce_to` 广播归约（`vits_train.py:749-765`）；
- `rand_slice_segments_np` 已逐样本切片（`vits_train.py:780-789`）；
- 判别器 forward 对 B 无假设（`vits_train.py:1384-1442`）。

**需改动**（估计 50-80 行，风险低）：
1. **collate 层**：`_FullSample.aligned`（`train.py:246-275`）目前返回 B=1 dict——需加"多样本堆叠"批次构造（如 `train_main` 抽 B 个样本 → stack phone/pitch/spec/mel/wave）。
2. **train_step 切片逻辑**（`train.py:388-391,419`）：`ids0 = int(ids_slice[0])` 单值 → 逐样本 ids（B 维）；`wave_r`/`y_mel` 按 B 切；`y2 = tape.reshape(y_hat, (1, -1))` → `(B, -1)`。
3. **`sid` B 广播**（`train.py:376`）：`np.array([0])` → `np.zeros((B,), dtype=np.int64)`。
4. 内存策略：batch 增大 → 单步内存 ×B，与 P-TRAIN-015 全量预计算（`train.py:559-560`）冲突，需配合 lazy 加载（`01-问题清单.md:537-542`）。

**建议**：**不改 batch，先攻算子 GPU 化**——瓶颈是 CPU 单线程 einsum（§8.2），batch 放大只提吞吐、不降单样本总耗时；GPU 化（含 conv2d_transpose）单步可降 ~60-70%，等效收益远大于 batch 改造。

---

## 附：本次复核未验证项（静态复核边界）

1. **未跑训练**：mel f32 rel=4.3e-4、单步耗时 27-40s/47.7s/31.9s/213s、torch 对照 2e-3 等数值均为**引用既有实测报告**（TRAINING_REPORT.md、vk02_train_perf.md、gb_train_recheck.md），本次未重跑复测。
2. **`git show --stat dae5885 / 57748eb`** 的详细 diff 内容未逐行比对（以当前代码 + 提交统计为准）；两提交确存在并改 vits_train.py（+228/+23 行）。
3. `_FullSample` 构造细节（`train.py:217-239` 段在压缩前已读、未重复核对本次报告所需行号之外的实现）——batch>1 评估中未依赖其内部实现。
