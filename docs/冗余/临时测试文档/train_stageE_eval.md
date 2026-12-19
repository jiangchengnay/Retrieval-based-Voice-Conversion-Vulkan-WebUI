# 阶段 E：极限优化（评估）

> 建立：2026-09-27（训练性能极限优化专项）｜目标：逼近 2.5s/步（当前 18.2s）。

## E1：新 profile（输入池修复后，e1.prof，3 步）

| 热点 | 耗时/3 步 | 次数/3 步 | 可减性 |
|---|---|---|---|
| upload | 9.1s | 10852（**输入池生效：19752→10852，-45%**） | 数据量必需（每 bp go_f/xw/w） |
| reshape | 6.2s | 53944 | im2col 数据搬运（拷贝必需） |
| AdamW.step（train.py:80） | 3.69s | 6 | 560 参数循环；合并向量化被 cat/scatter 抵消 |
| download | 3.13s | 9876 | 每 bp gx+gw 下载（tape 必需） |
| free | 3.0s | 20696（**输入池生效：29628→20696，-30%**） | 输出 buffer 真释放（fill_zero 抵消池化） |
| astype | 2.95s | 33536 | f32→f64 精度链（必需） |
| _conv1d/2d_np（forward） | 3.8s | 5253 | numpy forward（A3 教训：引擎化被 download 抵消） |
| _pooled_upload | 2.02s | 17832 | 输入池包络（复用逻辑） |
| leaky_relu_backward | 1.47s | 783 | numpy elementwise |
| _pad_simple | 1.01s | 10645 | backward x_pad（np.pad） |

## E2：候选逐项评估

- **C3 GPU im2col（蓝图 G11）**：xw 组装进 GPU shader——消除 host 组装+上传——但新 shader+FFI（高复杂度）；收益：upload 的 xw 部分 + reshape——**记候选**（P4 级，本轮不做）。
- **AdamW 合并向量化**：560 参数循环 → 大数组一次更新——cat/scatter 560 次抵消——**净≈0，跳过**。
- **GPU 原子归约（C4）**：gb 归约——收益小（gb 小数组）——**跳过**。
- **引擎 leaky backward**：判别器链 GPU 化前置——被 mask host 构造抵消（C1 已评估）——**跳过**。
- **forward 引擎化**：A3 教训（download 抵消）——**跳过**。
- **input 池扩展**（_pad 复用等）：np.pad 1.01s——预分配复用——小收益——候选。

## E3：剩余路径（用户列出）

- **减少总步数（LoRA/adapter）**：改训练算法——**红线禁**，记录。
- **batch_size > 1**：改训练语义——**红线禁**，记录。
- **其他**：多 GPU 无；引擎级上传合并=架构级——记录。

## E4：新 profile（C3 v1+v2 后，e4.prof，3 步，16.4s 状态）

| 热点 | 耗时/3 步 | vs E1（C3 前） | 可减性 |
|---|---|---|---|
| upload | 8.06s（10372 次） | 9.1s↓ | go_f/go_r 双上传（br hack 风险，放弃）；数据量必需 |
| AdamW.step | 3.70s | 3.69s | 560 参数循环；numba JIT 精度风险（红线）；合并破坏就地语义 |
| download | 3.16s（9876 次） | 3.13s | 每 bp gx+gw（必需） |
| astype | 2.94s（23249 次） | 2.95s↓ | f32→f64 精度链（必需） |
| free | 2.73s（25082 次） | 3.0s↓ | 输出 buffer（fill_zero 抵消池化） |
| reshape | 2.65s（48982 次） | 6.2s↓↓ | **C3 生效**（im2col 组装消除大半） |
| _conv1d/2d_np（forward） | 4.17s | 3.8s↑ | numpy forward（A3 教训：引擎化被 download 抵消） |
| _alloc_output | 1.53s（14742 次） | 1.04s↑ | C3 im2col 输出分配（GPU 端） |
| leaky_relu_backward | 1.49s | 1.47s | numpy elementwise |

## E5：候选评估（C3 后）

- **AdamW 优化**：3.7s/3 步（1.23s/步）——numba JIT 化整个 step：**收益 ~1s/步但精度风险**（numba 浮点序可能差 ULP——AdamW 是模型精度核心，红线"不动模型精度"→**不做**）；合并 numpy 调用破坏就地语义（逐位差）→**不做**。
- **go_f/go_r 双上传**：~1s/步空间——需手动 PersistentBuffer 包装 buffer id（hack，生命周期风险）→**放弃**（记录）。
- **forward numpy 引擎化**：A3 实测无收益（download 抵消）→**维持跳过**。
- **C3 效果确认**：reshape 6.2→2.65s、upload 9.1→8.06s——GPU im2col 组装收益落袋。
- **剩余**：无安全可挖项（精度红线 + hack 风险 + A3 教训约束）——**16.4s 为红线内当前最优**。

## 结论（诚实）

- **18.2s/步为红线内最优**（阶段 A-D 累计：20.7→18.2s，-12%）：剩余热点（upload 数据量/download/reshape 搬运/astype 精度/AdamW）在精度红线 + 数据搬运约束下**无实质可挖项**。
- 距离 2.5s 目标（7×）的路径全部超红线（架构级 BatchRunner 上传合并/训练算法变化/多 GPU）。
- 阶段 E 验收：候选记录完毕，无新收益项实施——**goal 判定：红线内优化已尽**（待 ≥3 轮阻塞确认）。