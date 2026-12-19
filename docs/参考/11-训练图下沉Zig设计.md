# 11-训练图下沉 Zig 设计（训练图 Zig 表示 + 图执行器 + Py↔Zig 接口）

> goal-b9365551 第二阶段｜日期：2026-10-01｜状态：设计定稿（T1）
> 上游：T0 环境确认（_diag/zig_graph_t0.md，commit 046a0ee）
> 目标：Zig 层训练图执行器替代 Python 逐算子驱动，训练轮时间压到 CUDA 参考 3 倍以内。

## 1. 设计目标与约束

| 目标 | 说明 |
|---|---|
| 收益 | 消除 Python 逐算子驱动开销：中间张量不出引擎（省 host 往返）、录制/回放/簿记下沉 Zig、异步流水线（多步在途） |
| 精度红线 | 训练链现 f64 numpy 精确计算；图执行器 f32 引擎 → 每阶段逐段 maxdiff 验证（容差 ≤2 f16 ULP 先例，mel/kl 敏感链高风险） |
| 兼容 | env=0 / 开关关闭 → 完整回退现有 Python 路径（零回归、可回退） |
| 内存/磁盘 | 产物 ≤1GB、临时用完即删、运行前预检（内存>4GB、磁盘>10GB）、监控接近阈值自动停 |
| 范围 | 只动训练热路径；不碰实时推理/离线推理；不删历史 |

## 2. 训练图 Zig 表示（GraphSpec）

### 2.1 核心洞察：用 buffer 句柄编码数据流（SSA 形式）

Zig 引擎 batch op 已接受 `(op, a, b, c, p0..p10)` 的扁平参数——**依赖关系天然由 buffer 句柄编码**：节点 N 的输入句柄 = 某前序节点的输出句柄 ⇒ 有依赖；同一句柄 ⇒ 直接复用。这正好构成 SSA 数据流图，无需额外 DAG 结构。

```
GraphSpec:
  nodes: []GraphNode          # 静态编译一次（模型结构固定）
  inputs: []{slot, buf}       # 每步替换的输入（数据/权重引用）
  outputs: []{slot, buf}      # 每步提取的结果（下载点）
  consts: []buf               # mark_const 等价：梯度不回流 + 生命周期管理

GraphNode:
  op: u8                      # 复用引擎 batch op 码 1-26（引擎已有 dispatch）
  a, b, c: u32                # 输入 buffer 句柄（图局部表，run 时映射全局）
  out: u32                    # 输出 buffer 句柄（图局部表；-1 = 就地 op）
  p: [11]i64                  # op 专属参数（与 rvc_batch_add p0..p10 完全同构）
```

- **静态图**：RVC 训练模型结构固定（enc_p/enc_q/flow/dec/判别器形状不变）⇒ 节点表只编译一次（`rvc_graph_build`），每步 `rvc_graph_run` 只换 inputs 引用。
- **就地 op**（leaky/relu/add_inplace/mul_inplace/gelu）：out == a，无新 buffer。
- **view_offs 视图**：复用引擎 BatchEntry.view_offs 能力（batchAddConvT1dView 先例）——切片/拼接子张量不拷贝直接寻址，覆盖 tape 的 slice/concat 语义。

### 2.2 buffer 生命周期（状态管理）

- **持久权重**：复用 wpers 机制（PersistentBuffer）——权重常驻 GPU，图节点直接引用，每步 opt 后 `wpers_refresh` 更新（现已有）。
- **中间张量**：图执行器持 arena 分配器——按节点 out 的**最大形状**预分配环形缓冲池，run 时轮转复用（J25 suballocator 已提供 DEVICE_LOCAL 大块切块）；`consts`（x_mask/y_mask/randn/ns/wave_r 等）常驻不轮转。
- **下载点**：outputs 指定——run 后批量 `rvc_mem_download_batch` 一次 fence 取回（现已有）。

### 2.3 图分段（混合模式回落点）

非引擎算子（现状缺口）在 GPU 链中间时**断链回落 host**：

```
图段（segment）= 一组连续、全部可被引擎 op 覆盖的节点；
段边界 = 回落点（下载段输出 → Python 算 → 上传段输入）。
```

> ⚠️ 校正（基于 zig_train_ops.md F.3 引擎 8 项能力限制）：**mul_const/标量乘、超越函数（exp/log/sqrt/pow/sigmoid/tanh/gelu 单算子）、shape 算子（reshape/slice/concat/flip/pad）均无引擎单算子 FFI**；add_inplace 不支持广播；conv_t1d 仅对称 pad。下表按此修正。

| 段 | 覆盖算子 | 引擎 op | 缺口（需 Python 回落） |
|---|---|---|---|
| F1 enc_p 链 | conv1d/attn(matmul)/LN/softmax/relu/transpose/pad_const+slice(reshape 聚合) | 1,2,8,9,12,13,14,19 | **sigmoid/tanh 无**（enc_p 无；dec 有 tanh）→ F1 段内 none；**slice/pad 回落**（F1 头部 phone 处理走 numpy） |
| F2 enc_q + flow | conv1d/conv_t1d/leaky/mul/add + slice/concat(张量组织) | 1,2,5,6,3,4,19 | **slice/concat/mul_const 回落**（zip 切片与 ×mask 前段 numpy；flow 链纯 conv+WN 可图化） |
| F3 dec 链 | conv1d/conv_t1d/leaky/add | 1,2,5,6,3 | **mul_const(÷3) numpy 断链**（引擎无标量乘，现已在 vits_train.py:2059/2153 断链）；**dec 段内 tanh（cond 门控）回落**（vits_train.py:2084-2103 段 numpy） |
| D1 判别器 S/P forward | conv1d_groups/conv2d/leaky/conv1d | 2,6,23 | none（BR_FWD=1 已验证 op23/conv2d 整链）——**POC 首选段** |
| B1 conv1d_groups backward | gx/gw/gb 三模式 + leaky_bwd | 24,25,26,22 | **gb 归约 numpy**（引擎无通用归约，op21 reduce_rows 仅行求和）→ gb 段末下载 Python 归约或引擎补通用归约 |
| B2 其余 backward | layer_norm_bwd/softmax_bwd/gelu_bwd/linear_bwd/embedding_bwd | — | 需新增 shader 或 Python 回落（默认回落） |
| O1 优化器 | AdamW | — | Python（J23 flat 曾试 GPU 慢 3×，维持 Python） |

**分段落回策略（v1）**：只图化「段内算子全部可引擎」的段；有缺口（sqrt/pow/exp/sigmoid/tanh/mul_const/shape）的段维持现状 Python（BP 与 FWD 共用图化判定）。预期 v1 图化收益段 = **D1 + B1 + F3 主体 + F1 attn 链**（涵盖判别器全链与 dec/enc 的 conv 主体），与 Python 侧现有 BR_FWD 覆盖一致——图执行器先做**同覆盖、少往返**的替换，再图新增。

### 2.4 精度策略

- 段内 f32（引擎）；段边界回落 Python f64 精确（与现状一致）。
- B1（conv1d_groups bwd）已上线 GPU（op24/25/26，J12-J26 验证 rel 差 ~1e-6）——**精度已达标，直接复用**。
- 新引擎化算子（F1 的 LN bwd 若做）：逐段 maxdiff 验证，容差超限回退 f64 段。

## 3. 图执行器设计（Zig 侧新模块 graph.zig）

### 3.1 接口（FFI 新增，engine/src/ffi.zig + graph.zig）

```
// 构建（一次）：把 Python 侧录制的节点表拷入 Zig，编译内部映射
i32 rvc_graph_create(i64 h, GraphNode* nodes, i64 n_nodes, GraphIO* ios, i64 n_io, i64* out_handle);
// 每步运行：
i32 rvc_graph_set_input(i64 g, i64 slot, i64 buf);     // 数据引用（不拷贝）
i32 rvc_graph_run(i64 g, i32 async);                   // 连续 dispatch 全部节点
i32 rvc_graph_wait(i64 g);                             // 等待在途
i32 rvc_graph_download(i64 g, i64 slot, f32* dst, i64 n);  // 提取输出
i32 rvc_graph_destroy(i64 g);
```

- `rvc_graph_run` 内部：`batchBegin → 逐节点 batchAdd（映射图局部句柄→全局 buffer）→ batchCommitAsync`（async=1）或 `batchCommit`（sync）。
- 依赖/屏障：引擎 recorder 的依赖跟踪屏障自动处理（P1-9）——图执行器只需保证**节点拓扑序**（构建时由 Python 按录制序给定，即 tape 语义）。
- 异步流水线：run(async) 多次 → wait 一次 → 下载；recorder MAX_INFLIGHT=4 帧轮转。
- **多步流水线**（进阶）：step N 的 g_bwd + opt 与 step N+1 的 g_fwd 可重叠——fwd 节点读权重（wpers）依赖 opt 更新 ⇒ 需 barrier；保守起见 v1 步内串行，v2 再评估跨步重叠（收益 = 消除 submit+wait 往返 ~6-13ms/次）。

### 3.2 与现有 BatchRunner 的关系

- 现有 `BatchRunner`（Python）已实现录制式连续 dispatch——**图执行器是它的 Zig 侧下沉版**：录制从 Python 循环移到 Zig 结构、中间张量句柄不再回 Python、下载/上传批量。
- 兼容：v1 图执行器只接管**已引擎化的图段**（D1/B1/F3 主体/F1 attn 链）；其余沿用 Python（回落点）。
- 能力边界（zig_engine_cap.md 核实）：batch op 数 ≤ **8192**/次提交（全训练图 ~2000 节点单批可行）；单 dispatch bindings ≤4、push ≤80B（20 u32）；commit_async 真异步但 FFI 层全局 mutex 串行（异步=GPU 排队/帧重叠，非多线程）；引擎侧无权重常驻（wpers 在 Python vulkan_weights.py），图执行器权重引用需接 Python PersistentBuffer 句柄。

## 4. Python ↔ Zig 接线（runtime 侧）

### 4.1 新模块 `runtime/graph_runner.py`

```
class GraphRunner:
    - build(tape_segment) -> handle：从 AutogradTape 的算子序列生成节点表
      （tape.ops 已有完整录制序 + 参数；mark_const 表 → consts）
    - set_input(slot, np.ndarray / PersistentBuffer / BatchTensor)
    - run(async=True) / wait() / download(slot) -> np.ndarray
    - destroy()
```

- 接线点：`vits_train.py` 的 tape 录制完成后，把 tape.ops 翻译为 GraphNode 数组一次；`tape.backward` 的逆序回放同理（B1 段）。
- 数据流映射：tape 内部 `id(array)` → 图局部 slot 表（mark_const/输入/输出）；`grads` 按 id 累加逻辑保留在 Python（图执行器只给每参数梯度缓冲）。
- env 开关：`RVC_TRAIN_GRAPH=1` 启用，默认 0（零回归）。逐段灰度：`RVC_TRAIN_GRAPH_SEG=F3` 只接管 dec 链。

### 4.2 wpers_refresh 与图执行器

- opt 更新权重（Python）后 `wpers_refresh`（现有）→ 图 run 读新权重——时序不变（run 在 refresh 之后）。
- 判别器 D 步：D1 段输出（wave_r/y_hat 判别）给 Python 算 loss/seed → B1 段反向。图执行器覆盖 D1+B1 段（纯引擎覆盖），loss 计算（mean 等标量归约）留在 Python。

## 5. 性能预期（收益估算）

| 项 | 现值 | 图执行器后 | 依据 |
|---|---|---|---|
| 每步固定开销（Python 簿记/传输/同步） | ~1.5s（J27 batch=1 口径） | 目标降 50-70% | 录制/回放循环下沉 Zig、中间张量零往返 |
| submit+wait 往返 | 每 batch 一次 ~6-13ms | 异步流水线消除 | recorder MAX_INFLIGHT |
| 中间张量 host 往返（backward 链） | 每层梯度回 host（f64） | B1 段零往返 | conv1d_groups_bwd 三模式已引擎 |
| 目标 | batch=3 → 2.33s/样本（7.0s/步） | **≤2.5s/步字面（batch=1）**、batch=3 ≤1.7s/样本 | CUDA 参考 ~0.8-1s/步 → 3 倍内 |

> 注：CUDA 参考基线 = 原版 RVC (torch/cu118) 在相近硬件单步耗时。本机实测对比在 T5 执行（干净 wall、低负载窗口）。

## 6. 阶段计划（T2-T5 落地）

| 阶段 | 内容 | 验收 |
|---|---|---|
| T2 POC | **判别器 S forward 链**（conv1d_groups×6+leaky×6+conv1d post，纯 op23/6/2 覆盖，BR_FWD=1 已验证）图执行器跑通，对比 Python BatchRunner 驱动耗时（干净 wall） | 数值 maxdiff ≤ 容差（rel 1e-6 口径）；收益数据 |
| T3-a | D1 全链（S+P 5 周期）forward 图化 | maxdiff/loss 有限 |
| T3-b | B1 段（conv1d_groups bwd 三模式 op24/25/26 + leaky_bwd op22）图化；gb 归约 Python 回落 | 梯度 maxdiff ≤2 ULP/1e-6 |
| T3-c | F3 dec forward 主体链图化（conv_t1d/leaky/add；mul_const÷3、tanh 段回落） | 同上 |
| T3-d | F1 attn 链图化（conv1d/matmul/LN/softmax/relu/transpose） | 同上 |
| T4 | 训练循环 = 图执行器驱动（D1+B1+F3+F1 四段图），Python 只喂数据收结果；缺口段回落 | loss 与基线一致（容差内） |
| T5 | 完整训练 + CUDA 参考对比 + 最终轮时间 | 目标达成记录 |

## 7. 风险与回退

| 风险 | 缓解 |
|---|---|
| 精度（f32 图 vs f64 链） | 分段 maxdiff 验证；容差超限回退该段（env 关） |
| slice/concat 的 view 语义复杂 | v1 回落 Python（不图化）；view_offs 能力就绪后 v2 启用 |
| 图节点数超 max_sets（batch op 上限） | **实测上限 8192**（engine.zig:570 Recorder.init 实参；recorder.zig:44 注释 384 为历史值）——dec 链 ~300+ 节点、全训练图 ~2000 节点均远低于上限 → **单批整图可行**，无需分段；bindings≤4/次 dispatch、push≤80B 为硬约束 |
| 多步流水线权重依赖 | v1 步内串行；v2 评估 |
| 回退完整性 | RVC_TRAIN_GRAPH=0 默认关，全链 Python 路径不动 |

## 8. 决策记录（自拍板）

1. **图表示用 SSA buffer 句柄**（非独立 DAG）：复用引擎 op 扁平参数 + 现有依赖跟踪，改动最小。
2. **POC 选判别器 S forward**：纯引擎覆盖、无 attn/norm 混合、权重常驻已有、耗时可比（判别器链每步多次出现）。
3. **bwd 全链图化延后**：B1（conv1d_groups bwd）已引擎化直接入图；其余 bwd 缺口（LN/softmax/gelu/linear bwd）先 Python 回落，T3-c 后评估新增 shader 收益（阶段 D 判断）。
4. **AdamW 维持 Python**：J23 实测 GPU flat 慢 3×，无图化价值。
5. **跨步异步流水线 v2 再评估**：v1 保守。
