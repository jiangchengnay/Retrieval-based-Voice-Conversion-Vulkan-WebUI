# T2：RVC-Vulkan 训练「完全 GPU 化」实施方案蓝图

> 状态：骨架已建，本文为完整填充版（只读分析产物，未改动任何 runtime/engine/tools 代码）。
> 参考成例：`_diag/t2_conv2d_bwd_blueprint.md`（conv2d bwd 全流程）、`_diag/t2_regression/t2_conv2d_bwd_perf.md`（回归基准）、`_diag/rt_arch_python_vs_zig.md`（推理侧全 GPU）。

---

## 一、现状与目标

### 1.1 现状

| 维度 | 现状 |
|---|---|
| 训练前端 | `runtime/train/train.py` + `runtime/models/vits_train.py`（AutogradTape，纯 numpy f64 参考，单线程 CPU） |
| 反向参考 | `runtime/nn_backward.py`（45 个 `def` 前向参考 + 反向实现，f64 精确） |
| 引擎 | `engine/zig-out/bin/rvc_core.dll` 已构建可用，48 个 export fn，probe_extensions 检测 shaderFloat16 / cooperative_matrix / float16_int8 |
| 训练侧已接 GPU gate | 仅 2 处：conv1d backward（`RVC_TRAIN_CONV1D_BWD_GPU`）、conv2d backward（`RVC_TRAIN_CONV2D_BWD_GPU`，默认 "0"） |
| 推理侧 | **已全 GPU**：wall 5.43s ≈ GPU busy 5.46s（`_diag/rt_arch_python_vs_zig.md`） |
| 训练 step 性能 | conv2d bwd GPU 化后**中位 49.67s**（vs numpy 同窗口 60.02s，1.21×；vs 历史 numpy 基线 47.7s 反而 +4.1% 未超越）→ **<20s 目标未达** |

**关键结论（T2 回归教训）**：单算子 GPU 化的 host↔device 往返带宽吃掉了绝大部分收益（conv2d bwd 占 numpy step ~50% 的算力，GPU 化仅 1.21×）。因此「完全 GPU 化」必须走 **segment 批量 + 权重常驻 + 最小化拉回**，而不是逐个算子替换。

### 1.2 目标

1. **训练 step 中位 < 20s**（当前 49.67s，需 ≥2.5× 提速）。
2. forward 全算子 + backward 全算子 GPU 化（保留 numpy 参考路径与回退矩阵）。
3. 数值门禁沿用 conv2d bwd 成例：f16-cast 元素最大 ULP ≤2 全 PASS，gate 默认关，缺失/非法参数恒回退 numpy。
4. 全程不改 runtime/engine/tools 代码以外的对象、不 git commit、不删历史文件；唯一产物为本蓝图（后续实施阶段各自落盘报告）。

### 1.3 结构事实（已核实，直接采信）

- hidden=192 / filter=768 / heads=2 / layers=6 / n_ups=4 / rates=[12,10,2,2] / kernels=[24,20,4,4] / n_spk=109 / gin=256；phone_dim=768（v2）；upsample_initial=512；segment 17280。
- 判别器 DiscriminatorP：convs.0-4 核形 [32,1,5,1]/[128,32,5,1]/[512,128,5,1]/[1024,512,5,1]/[1024,1024,5,1]，stride=(3,1)、padding=(2,0)；conv_post [1,1024,3,1] stride=(1,1) padding=(1,0)。**KH=5、KW=1**（W 轴逐点平凡）。
- DiscriminatorS：conv1d_groups 6 层 [1,16,15,1,7,1]/[16,64,41,4,20,4]/[64,256,41,4,20,16]/[256,1024,41,4,20,64]/[1024,1024,41,4,20,256]/[1024,1024,5,1,2,1]。

---

## 二、训练全算子清单表

分四类：A. forward 张量算子（vits_train tape 实际调用点）｜B. backward 算子（nn_backward 反向）｜C. 损失链｜D. 杂项。每行标注引擎覆盖 / GPU 化难度 / 建议阶段。

### A. forward 算子（tape 方法，vits_train.py 实际使用）

| # | 算子 | tape 方法（行号） | 训练用途 & 形状要点 | 引擎覆盖 | GPU 化难度 | 阶段 |
|---|---|---|---|---|---|---|
| A1 | linear (matmul+bias) | `linear` | emb_phone [P,768]→[P,192]（L1080）；emb_g 投影等 | matmul+bias_add op11 ✓ | 低（直用） | P1 |
| A2 | conv1d | `conv1d`（L104） | 全部主干：enc_p q/k/v/o、ffn、flow、WN、proj、dec conv_pre/post [1,C,T] | conv1d export ✓ | 低（直用） | P1 |
| A3 | conv1d_groups | `conv1d_groups`（L132） | DiscriminatorS 6 层，groups=1/4/16/64/256 | 引擎无 groups 字段 → 逐组拆 conv1d（bp 已按组循环） | 低 | P2 |
| A4 | conv_transpose1d | `conv_transpose1d`（L207） | dec ups 4 层 + noise_convs，rate∈{12,10,2,2} | conv_t1d export ✓ | 中（见 B4） | P1 |
| A5 | conv2d | `conv2d`（L179） | DiscriminatorP convs.0-4 + conv_post（stride=(3,1)/(1,1)） | conv2d ✓；backward 已 GPU（conv_t2d） | 低（P0 已完成 bwd） | P0 |
| A6 | layer_norm | `layer_norm` | enc_p norm_layers_1，按最后一维 | layernorm export ✓ | 低 | P1 |
| A7 | softmax | `softmax` | attn scores [1,H,P,P] | softmax export ✓（batch op8） | 低 | P1 |
| A8 | embedding | `embedding`（L751） | pitch [P]→[P,768]（L1082）；sid→emb_g [1,256,1]（L1349） | embed export ✓ 仅前向；backward 引擎无（见 B7） | 低（前向可直用） | P1 |
| A9 | einsum | `einsum`（L305） | attn 4 处：`bhqd,bhkd->bhqk`（L1105）、`bhqd,md->bhqm`（L1109）、`bhqk,bhkd->bhqd`（L1115）、`bhqm,md->bhqd`（L1120） | attn_qk/attn_sv/banded_attn_qk/banded_attn_sv/transpose_tensor ✓（推理侧 D5/D5b 已验证） | 中（全部可 matmul/banded 化，无需通用 einsum） | P3 |
| A10 | relu / leaky_relu / gelu | `relu` `leaky_relu` `gelu` | ffn relu；全局 leaky（LRELU_SLOPE=0.1）；gelu **训练未用**（有定义） | relu✓ leaky_relu✓ gelu：仅 batch gelu_seg，**无独立 export**（需加） | 低 | P2 |
| A11 | tanh / sigmoid | `tanh` `sigmoid` | WN gating t/s（L996-997）、dec conv_post tanh（L1302） | **引擎无**（需新 shader） | 低 | P2 |
| A12 | exp | `exp` | PosteriorEncoder z = (m+exp(logs)·randn)·mask（L1035） | **引擎无**（需新 shader） | 低 | P2 |
| A13 | add / add_const / mul / mul_const / sub / div | `add` `mul` 等 | 残差、attn 相对位置加、mask 乘、KL 链（L333-348） | add✓ mul✓ 均有 export；sub=add(x,mul(b,-1))；div 无 | 低 | P2 |
| A14 | neg | `neg` | 内部 | `mul(-1)` 组合即可 | 低 | P2 |
| A15 | transpose / reshape | `transpose` `reshape` | attn head 拆装 [1,192,P]↔[1,H,kc,P]；view 类 reshape 零拷贝 | transpose_tensor ✓（batch op19，2D [P,C] tiled，乘 scale）；通用 N-D transpose 需组合/新 shader | 中 | P3 |
| A16 | slice | `slice` | 大量：g_cond、stats m/logs、res_skip、`_rel_to_abs`/`_abs_to_rel`（L1048-1058）、z_slice、DiscriminatorP flatten | **引擎无**（copy_seg 仅连续段）→ 需 stride 切片 shader 或 host 组合 | 中 | P3 |
| A17 | concat | `concat` | flow coupling（L1175）按通道并 | 引擎无（可两次 copy 到预分配 buffer） | 低 | P3 |
| A18 | flip | `flip` | flow（L1187）通道翻转 | **引擎无**（需拷贝 shader） | 低 | P3 |
| A19 | pad_const / pad_reflect | `pad_const` `pad_reflect`（L1434） | DiscriminatorP 尾部 reflect pad | **引擎无**（需拷贝/索引 shader） | 中 | P3 |
| A20 | sum / mean（轴归约） | `sum` `mean` | 损失内部 | **引擎无归约**（gb 现在用 numpy sum）→ 需 reduce shader | 中 | P2 |
| A21 | interpolate_linear | `interpolate_linear`（L554） | **训练路径未使用**（grep 无调用点），仅定义 | **引擎不等价**：insert_zeros_2x 是 stride-2 插零（convT x_up 用），interpolate 是 align_corners=False 线性插值（含 frac 权重分配 + np.add.at） | 中 | 暂缓 |
| A22 | sine_gen | `sine_gen`（L1251） | har 噪声输入 sin 合成，纯 numpy 不接梯度 | 无需 GPU（输入生成） | — | — |

### B. backward 算子（nn_backward.py，训练实际触发的反向）

| # | 反向 | 数学内核 | 引擎可用性 | 难度 | 阶段 |
|---|---|---|---|---|---|
| B1 | linear_backward（L81） | gx=go@w；gw=(xᵀgo)ᵀ；gb=Σgo | 全是 **matmul** ✓（含 f16 matmul） | 低 | P1 |
| B2 | conv1d_backward（L103） | gx=conv_t1d(go,w)；gw=einsum(im2col,go)；gb=Σ | **已 GPU**（`conv1d_backward_gpu`，conv_t1d + host im2col 拼装 + matmul；注意：gw 的 im2col 在 host 拼装，带宽重） | 低（gw 二期优化） | P1 |
| B3 | conv2d_backward（L170） | gx=conv_t2d(go,w)；gw=matmul(go_r,xw)；gb=Σ | **已 GPU**（T2 成例，f32，≤2 ULP PASS） | 低（P0 完成） | P0 |
| B4 | conv_transpose1d_backward（L243） | gx=conv1d(go, w)；gw=K 循环 einsum 累加 | gx 可直用 conv1d export；gw 需 matmul 化（K 次 matmul 累加，可 batch） | 中 | P1 |
| B5 | layer_norm_backward（L282） | 逐元素 + mean/var 归约 | 需新 shader（mul + reduce） | 中 | P1/P2 |
| B6 | softmax_backward（L312） | p⊙(go-Σgo·p) 逐行 | 需新 shader（softmax ✓ 前向 + 逐元素） | 低 | P2 |
| B7 | embedding_backward（L360） | **scatter-add**：g[ids]+=go | 引擎无；可新 scatter shader 或 one-hot matmul（go 逐行 × ids one-hot） | 中 | P2 |
| B8 | relu/leaky_relu/gelu_backward（L320-331） | 逐元素掩码 | 需新 shader（或 mul 掩码组合） | 低 | P2 |
| B9 | sigmoid/tanh/exp/log/sqrt/pow_backward | 逐元素 | 引擎无对应前向 → 同批新增前后向 shader | 低 | P2 |
| B10 | mul/add/div/neg_backward | 逐元素 | mul/add ✓；sub/div 组合 | 低 | P2 |
| B11 | einsum_backward（L458） | 每个输入一个 einsum（互不共享标签） | 4 处 attn einsum 反向全可 matmul/banded 化（与 A9 对称） | 中 | P3 |
| B12 | slice_backward（L492） | scatter 回 dst_shape | 需 stride 切片 reverse shader | 中 | P3 |
| B13 | pad_backward（L484） | 裁剪 | 前向 pad shader 的逆（裁剪视图） | 低 | P3 |
| B14 | flip_backward / repeat_interleave_backward | 拷贝/归约 | flip 拷贝 shader；repeat_interleave 归约 | 低 | P3/P4 |
| B15 | interpolate_linear_backward（L379） | np.add.at 权重分配 | **训练未用**（A21）→ 暂缓 | 中 | 暂缓 |
| B16 | mel_spectrogram_backward（L544） | go → mel 基 matmul → mag 链 → rfft 转置（cos/sin 矩阵）→ add.at 散回 + reflect 镜像映射 | **引擎无 STFT**；但余弦/正弦矩阵乘法可用引擎 matmul；加窗=逐元素；散回需 scatter shader；reflect 镜像=索引拷贝 shader | **高** | P4 |
| B17 | clamp_min_backward、numerical_grad | 掩码 / 测试 | 掩码逐元素 | 低 | P2 |

### C. 损失链（train.py）

| 损失 | 位置 | 计算链 | GPU 化评估 |
|---|---|---|---|
| mel loss | `train_step`（L350）：mel_spectrogram_torch → diff·c_mel → mean\|diff\| → seed 注入 id(y2) | reflect pad + hann 帧 + rfft + mag + mel 基 matmul + log/clamp | **最高优先攻坚（P4）**：rfft 矩阵化（cos/sin matmul）+ 散回 shader；引擎无 STFT，需自建 |
| KL | `_kl_tape`（L333） | logs 差、平方、exp、log —— tape 逐元素 + mean | 进 tape 即随 A13/A12 覆盖 |
| LSGAN | `_disc_loss`（L281） | mean((1-dr)²) / mean(dg²)——numpy | reduce（A20）覆盖 |
| feature loss | `_gen_disc_loss`（L311） | mean(\|fr-fg\|) | 逐元素 + reduce |

### D. 杂项

| 项 | 说明 |
|---|---|
| 优化器 step（Adam） | 权重更新逐元素，留在 numpy（P4 可选）；权重规模小，非瓶颈 |
| GRU | engine 有 gru/batch_add_gru/gru_sync，**训练模型无 GRU**（v2 relative-attn 结构）→ 不列入实施 |
| discriminator_flatten（L1504） | tape.reshape 视图，免费 |
| RNG/randn | `mark_const(randn)` 常量，输入生成留 numpy |

**统计**：forward 22 类算子（14 类引擎已可直用/组合、8 类需新 shader）；backward 17 项（3 项已 GPU、6 项可直用组合、8 项需新 shader）；损失链 4 项（2 项随算子覆盖、mel 为唯一硬骨头）。

---

## 三、引擎缺口清单

| # | 缺口 | 训练用途 | 建议实现 | 难度 | 阶段 |
|---|---|---|---|---|---|
| G1 | gelu 独立 export（当前仅 batch gelu_seg op10） | forward gelu（当前未用，备用） | 加 `rvc_gelu` export（shader 现成）或训练统一走 batch | 低 | P2 |
| G2 | tanh / sigmoid shader + export | WN gating、dec conv_post | 逐元素 shader ×2 | 低 | P2 |
| G3 | exp / log / sqrt / pow shader | PosteriorEncoder、KL、mel log/clamp 反向 | 逐元素 shader ×4 | 低 | P2 |
| G4 | reduce（sum/mean 沿轴） | gb、损失 mean、layer_norm 归约 | reduce shader（分组归约，注意跨线程累加序） | 中 | P2 |
| G5 | embedding backward scatter-add | B7 | scatter shader（按 ids 索引 add；NV/AMD 原子或串行 workgroup 归约）或 one-hot matmul | 中 | P2 |
| G6 | slice（stride 切片）/ concat / flip / pad reflect shader | A16-A19、B12-B14 | 拷贝/索引 shader 一套 | 中 | P3 |
| G7 | 通用 N-D transpose | attn head 拆装、`_rel_to_abs` | 2D transpose_tensor ✓；N-D 组合或小 shader | 中 | P3 |
| G8 | **mel STFT 全链**（rfft/mag/散回/reflect 镜像） | mel loss 前向 + B16 | cos/sin 矩阵 matmul（复用引擎）+ 加窗逐元素 + scatter 散回 + 索引拷贝 | **高** | P4 |
| G9 | 非对称 padding 的 conv1d/conv2d 通用化 | DiscriminatorP convs pad=(2,0)（已用 KH=5 特例规避）；**conv_post 恒回退** | 特例已覆盖 convs.0-4；conv_post 需 opad_w=1 合法化或新 shader 二期（见 P4） | 中 | P4 |
| G10 | conv1d_groups 引擎层 | DiscriminatorS | 不需要：python 逐组拆 conv1d 复用现有 GPU（bp 已按组循环） | — | P2 |
| G11 | im2col GPU 化（gw host 拼装消除） | B2/B4 gw 带宽瓶颈 | GPU im2col shader（二期优化项） | 高 | P4 |
| G12 | einsum 通用算子 | A9/B11 | 不需要：4 处 attn einsum 全部 banded/matmul 化（推理侧 D5b 已验证） | — | P3 |
| G13 | interpolate_linear（若未来启用） | A21 | 新插值 shader | 中 | 暂缓 |

---

## 四、forward GPU 化与 tape 兼容方案选项对比

背景：AutogradTape 的 bp 闭包保存前向中间张量（`_x=x64` 等，numpy 数组对象），`backward(seeds)` 逆序回放，梯度按数组 id 累加。任何 GPU 化都必须与这条回放链兼容。

### 选项 A：逐算子 GPU 封装（现状延伸）
- 做法：每个 tape 算子内部调 GPU 封装，返回 numpy 结果喂 tape（shape/值不变），bp 走 GPU 反向。
- 优点：改动最小、逐个验证、gate 隔离清晰。
- 缺点：**每算子一次 upload/download 往返**，host 带宽吃掉收益（T2 实证：conv2d bwd 单算子化仅 1.21×）；中间张量仍 numpy，backward 时再传一次。
- 拷贝量估算（batch=1）：每算子往返 ≈ 张量字节 ×2；enc_p 6 层 attn 仅 q/k/v/o 每层 ~1.5MB×2×6 ≈ 18MB+，全 step 累计几百 MB 级。

### 选项 B：segment 批量走 GPU（推荐过渡）
- 做法：把一串 tape 算子（如 enc_p 一整层 attn：q/k/v conv1d → reshape → banded_qk → GPU softmax → banded_sv → conv_o → layernorm → ffn）在 GPU 连续执行，**只在 segment 边界拉回 numpy 喂 tape**；p_attn 留 GPU 直喂（推理侧 D5b 同款）。tape 记录每个 segment 的输入 numpy 快照 + 输出 numpy，bp 在反向段逐算子重放（值可从 numpy 快照取）。
- 优点：搬运次数从 O(算子) 降到 O(segment)；大量复用推理侧已验证的 `_attn_gpu_layer`/`_wn_gpu`/`_dec_ups_batch` 模板；数值口径与推理侧一致（rel ~1e-6）。
- 缺点：segment 边界仍有往返；bp 需要（前向 numpy 快照 or GPU 张量句柄）二选一——若快速迭代建议快照，最终态建议句柄。
- 拷贝量：每 segment 一次输入/输出往返；enc_p 6 层 ≈ 6×(输入+输出) 次；step 全程预计 <200MB。

### 选项 C：双轨 tape（forward 全 GPU 骨架 + 轻量 numpy tape 记录结构）
- 做法：forward 在 GPU 跑完整模型（复用推理侧全 GPU 链路），同一份 numpy tape 仅记录结构（哪个算子、参数形状），backward 走 GPU 反向（bp 闭包改为 GPU 张量句柄），最终只拉回权重梯度 + 少量中间。
- 优点：搬运最小（每步理论仅 ~权重梯度大小）；最接近「训练推理同构」。
- 缺点：迁移成本最高；tape 机制需支持「闭包存 GPU 句柄」改造；backward 一旦 GPU 化后，数值门禁的 numpy 参考只能靠独立对拍（不能复用 tape 内逐位比较）；非对称 padding/非法参数矩阵要保留回退。

### 推荐路线（组合落地）
1. **P1-P2**：选项 A 方式补齐 backward 可直用算子（matmul/conv1d/convT1d/layernorm/softmax/逐元素/reduce/scatter），保持 tape 全 numpy，**先解决数值与带宽结构性验证**；同时把 A9 attention einsum 的 forward 用 banded 化预览落地（P3 前哨）。
2. **P3**：选项 B segment 化 forward（复用推理侧模板），tape 闭包改存「segment 输入 numpy 快照」，backward 先回放 numpy（简单正确优先）。
3. **P4**：选项 C 收尾——backward segment 化留 GPU、mel 全 GPU、conv_post 回退消除，最终每步仅拉回权重梯度。

### 风险对照

| 风险 | A | B | C |
|---|---|---|---|
| 数值门禁可验证性 | 高（tape 内逐位对拍） | 高 | 中（需独立反向对拍脚本） |
| 带宽收敛性 | 差（每算子往返） | 好（segment 边界） | 最优（仅梯度） |
| 迁移成本 | 低 | 中 | 高 |
| 回退矩阵维护 | 逐算子 | segment 级 | 模型级（最脆弱） |

---

## 五、分阶段实施计划表（P0→P4）

| 阶段 | 目标 | 新增引擎能力 | Python 改动 | 验证 | 预期收益 |
|---|---|---|---|---|---|
| **P0（已完成）** | conv2d backward GPU | `rvc_conv_t2d` export（conv_t2d.comp）+ conv2d_backward_gpu | backend dispatch + vits_train gate（默认 "0"） | ≤2 ULP 5 组 PASS；双跑 step：GPU 中位 49.67s vs numpy 60.02s（1.21×） | 判别器 convs.0-4 反向移 GPU（但 host 拼装仍重） |
| **P1** | backward 直用算子补齐 | 无新 shader（全复用 matmul/conv1d/conv_t1d/layernorm/softmax/embed） | linear/convT1d/layer_norm/softmax/embedding 反向走 backend；gate 默认关 | 逐算子对拍 ≤2 ULP；step 计时 | B1/B4/B5/B6/B7 中可直用部分 |
| **P2** | 逐元素家族 + 归约 + 散射 + groups | G1-G5：gelu/tanh/sigmoid/exp/log/sqrt/pow shader + reduce shader + scatter shader；conv1d_groups 复用 | tape 逐元素算子接 GPU；KL/LSGAN/feature 损失逐步走 GPU 归约 | 对拍 + 双跑 step；**结构性验证带宽收敛**（若每算子往返仍瓶颈 → 提前启动 P3 segment 化） | 消除逐元素 numpy 热点 |
| **P3** | forward 全 GPU（选项 B segment 化） | G6-G7：slice/concat/flip/pad/transpose shader | enc_p 6 层（banded attn + GPU softmax + ffn）、flow、dec ups + resblocks、判别器链全部 segment 化；4 处 attn einsum → banded/matmul（推理侧 D5b 模板）；tape 闭包存 segment 快照 | 短训 loss 对比（不可逐位，序列相对一致即可）；step 计时 | **主提速段**：forward 从 numpy 数秒级 → GPU 数十 ms 级 |
| **P4** | 决胜 <20s | G8 mel STFT 全链 + G9 conv_post 特例 + G11 GPU im2col（gw）+ backward segment 化 | mel_spectrogram_torch/backward 全 GPU（cos/sin matmul + scatter）；backward 留 GPU 只拉回梯度；优化器可选 GPU | 全链对拍 ≤2 ULP；双跑 step 计时；回归 P0-P3 全 PASS | 若 P3 后仍 >20s，此段最后攻坚 |

依赖关系：P0 → P1 → P2 → P3 → P4，各阶段 gate 默认关，可独立合并/回退。

---

## 六、目标可达性分析（<20s 判断）

### 6.1 数据锚点
- 推理侧**全 GPU forward**（同构模型、batch 等效）：wall 5.43s ≈ GPU busy 5.46s（含全部中间张量驻 GPU）。→ forward 全 GPU 化后，理论上限接近此量级（训练 batch=1 同构）。
- T2 回归：单算子 GPU 化 1.21×，证明**搬运是主瓶颈**而非计算。
- 训练 step 组成：forward（模型+判别器）+ 4 项损失（mel/KL/LSGAN/feature）+ backward（≈ forward 计算量级）+ 优化器。

### 6.2 判断
- **<20s 可达，但属于「紧边界」**，需以下全部成立：
  1. P3 forward 全 GPU segment 化（消除 forward numpy 热点；推理侧 5.4s 证明计算本身不慢）；
  2. P4 backward 全 GPU 且**只拉回权重梯度**（消除 tape 中间张量往返）；mel 全 GPU（rfft 矩阵化 + scatter）不被卡住；
  3. 判别器 conv_post 回退消除（opad_w=1 需合法化或新 shader）；
  4. host 搬运最小化 + 权重常驻（PersistentBuffer 复用，参考推理侧 `register_persistent_weights`）。
- **乐观路径**（P3+P4 全通）：GPU 计算总量 ≈ 推理 forward 5.4s ×（1+backward 系数 ~2）+ mel+判别器 ≈ 15-20s → **踩线可达**。
- **保守路径**（P4 中 mel 或 conv_post 任一受阻）：仅 P1-P3 达成时 step 预计 25-35s（比 49.67s 快 1.5-2×，但 <20s 未达）。

### 6.3 不确定性（诚实声明）
1. **FP16 收益有限**：推理侧 PERF 结论——Windows AMD 驱动未暴露 mixed float dot product，标量 FP16 仅 1.05-1.2×，未过 1.3× 门槛 → 训练 f32（conv2d bwd 已 f32 达标）即可，勿押 FP16 提效。
2. **GPU 原子累加序不可控**：scatter（B7/B16）、reduce（G4）存在累加序差异 → 必须用 ≤2 ULP 门禁 + 回退矩阵验证，不能保证逐位。
3. **mel 链是最不确定项**：rfft 矩阵化可行，但 np.add.at 反射散回语义、reflect pad 镜像映射的 GPU 等价实现复杂；且 mel_processing 当前纯 numpy 且帧数校验严格（帧数 != 前向会 raise）。
4. **loss 不可逐位同比**：短训 loss 含未持久化 RNG 噪声（T2 观察 0.04-4% 区间），性能与数值对比只能用同窗口双跑 + 形状/差幅一致性判断，不承诺 loss 序列一致。
5. **conv_post 恒回退**：opad_w=1≥stride 场景引擎 conv_t2d 语义未覆盖，需新 shader 或确认 MATLAB/参考等价（不影响 convs.0-4 收益，但拖慢 ~10% 判别器反向）。
6. **驱动/设备差异**：shaderFloat16 / cooperative matrix 依设备而异；Vega20 类老卡上限可能使 P4 目标打折扣。

---

## 七、风险与红线

### 红色底线（绝对）
- ✋ 不修改任何 `runtime/`、`engine/`、`tools/` 下现有实现（本蓝图及后续报告除外——实施阶段的新增/改动需另立独立可回退文档，且**不 git commit、不删历史文件**）。
- ✋ 不直接运行训练（本蓝图是只读分析产物）。
- ✋ 唯一允许新建：本蓝图（+ 实施阶段各自的 `_tmp` 临时脚本，用后清理）。

### 数值与回归风险
1. **位级漂移**：引擎 f32 累加 vs numpy f64 参考 → f16 域 ≤2 ULP 全 PASS 门禁；GPU 累加序（reduce/scatter）不保证逐位，需门禁放行 + 回退矩阵双保险。
2. **回退矩阵必须完整**：非对称 padding、opad 非法、dilation 异常、G6/G8 未落地算子 → 恒走 numpy，不能静默变慢或出错误。
3. **tape 兼容性破坏**：segment 化/GPU 句柄改造可能破坏 backward 逆序回放 → 每段独立验证 + 双跑。
4. **带宽陷阱复发**：T2 教训——勿逐算子替换；每阶段验证 must 含「step 计时 + 搬运量估算」两个数字。

### 过程纪律
- 每阶段：gate 默认关（环境变量开关）→ 模块级对拍 ≤2 ULP → 双跑（gate on/off）→ step 计时 → 短训 loss 形状/差幅一致。
- 报告落盘位置建议：`_diag/t2_gpu/`（阶段报告 + 验证日志），与 T2 回归目录并列。

---

## 八、产物路径

| 产物 | 路径 | 说明 |
|---|---|---|
| **本蓝图（唯一交付）** | `_diag/t2_full_gpu_blueprint.md` | 八节完整方案 |
| conv2d bwd 成例蓝图 | `_diag/t2_conv2d_bwd_blueprint.md` | P0 全过程参考（含回退矩阵/门禁口径） |
| conv2d bwd 回归基准 | `_diag/t2_regression/t2_conv2d_bwd_perf.md` | 49.67s / 1.21× 数据来源 |
| 推理侧全 GPU 架构对照 | `_diag/rt_arch_python_vs_zig.md` | 5.43s 数据 + GPU 路径模板 |
| conv1d bwd 性能参考 | `_diag/vk02_train_perf.md` | conv1d 反向成例 |
| （建议）P1-P4 实施报告 | `_diag/t2_gpu/`（新建，由实施阶段自行落盘） | 每阶段：对拍/双跑/计时/搬运量 |
| 引擎关键清单（只读引用） | `engine/src/ffi.zig`（48 export）、`engine/src/engine.zig`（shader 实现） | 本文档引用的唯一权威来源 |

---

*（蓝图正文完。@ 父代理：本文件为只读分析产物，未触碰任何受保护代码，未 commit，未运行训练。）*