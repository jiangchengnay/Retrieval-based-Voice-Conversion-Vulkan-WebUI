# 参考目录 10 篇文档全量梳理笔记（refactor_d2 参考）

> 梳理范围：`docs/_backup_2026-09-30/参考/` 下 10 个文件（只读梳理，未改动任何源文件）
> 方法：全量通读，交叉核对数字/结论/状态｜说明：带「?」者为文档估计/推算值，未编造。

---

## 一、逐文件一行定位表

| 文件名 | 一句话定位 | 关键数字/结论/状态 | 冲突线索（数字/结论/状态/设计不一致可疑点） |
|---|---|---|---|
| 01-代码分析报告.md | 全部 P-XXX（112 条）问题的代码级依据汇总（M1-M7 七份分报告合并，静态阅读未运行） | pipeline.py 1259 行 / vc.py 659 行；hubert 批量上限 19 块、vits 6 块、引擎 dispatch 384（recorder 注释）；QUEUE_MAX=8×0.25s≈2s；训练闭环存在但 1 硬中断（<37 帧样本 raise）+2 语义缺口（续训丢 D 权重、D 对抗梯度种子缺失）；结论：实时「能跑通、不能算实时」（单块按整窗算 ≥5× 冗余）；高严重度 P-BE-005 / P-RET-001 / P-ENTRY-001/002/003 | 块长默认 0.25s（旧快照）vs 02/04 的 0.5s；dispatch 384 vs 11-Zig 的 8192；「训练 0 GPU」（P-TRAIN-008）与 11 系文档 B1 已 GPU 化为时点差 |
| 02-实时分块策略.md | 纠正块大小认知：0.5s 是「偏小」、1.0s 才是「常规」 | 默认块长 0.5s（BLOCK_SECONDS=0.5，GUI 0.25/0.5/0.75/1.0s）；窗口=extra 1.0s+overlap 0.3s≈1.3s；0.5s 块≈50 帧、1.0s 块≈100 帧；_SPLICE≈53 样本（1.3ms）不足以覆盖音素过渡；结论：建议改 1.0s（延迟+0.5s 可接受）；P-RT-019/020 可能根因=块偏小 | 块长 0.5s vs 01 的 0.25s（01 旧）；53 样本 vs 04 的 64 样本（40k vs 48k upp 缩放差异，非冲突） |
| 03-原版实时机制分析.md | 原版 RVC 实时机制四源收敛分析（官方 rtrvc.py 365 行 + 社区 VST worker 345 行全读，w-okada/2.3.260718 待合并） | 三大范式差异：① f0 增量 + 1024 帧环形缓存（cache_pitch，丢前 3 帧/末 1 帧）② vits return_length=块+SOLA 余量 ③ SOLA 归一化互相关拼接（40ms 缓冲+10ms 搜索+sin²）；官方 GUI 0.25s/extra 2.5s、VST 130ms/2.0s、w-okada 512ms/包、2.3.260718 0.25s/2.5s；结论：我们缺=f0 环形缓存+SOLA+return_length 余量 | 状态 v1 起草（子代理结果未合并）；无数字冲突 |
| 04-实时实现对比.md | 逐项对比原版 vs 当前 Vulkan 实时实现，定位范式差异与移植清单 | f0 全窗重算 vs 原版增量（范式差异·高）；SOLA 缺失（固定 64 样本 vs 40ms+10ms·高）；return_length 无余量（中高）；静音门状态机（噪声地板 P10×K、连续 3 块静音跳过合成）vs 原版 -60dB 软门；T4 优先级：P0=f0 环形缓存+SOLA+输出余量；调参基线：块 0.5s 保持可调 / extra 1.3s 保持 | 将「f0 环形缓存」列为 P0 必须 vs 06 的整窗优先+缓存需 TextEncoder 截断前提（06 有 74% 跳变实证）——06 可能对 |
| 05-MIT合规说明.md | MIT 合规声明：上游版权归属 + 自身贡献 + 新文件头部规范 | 上游 RVC-Project MIT（liujing04 等）+ RVCRealtimeVST MIT；infer/ 15 个 .py 原版拷贝未改（81eed5e 引入）；runtime/ 为自主重构非拷贝；AUTHORS 指向上游根 LICENSE、CONTRIBUTORS 待填；README 已有独立移植声明；状态：合规 ✓（T6.3 验收口径） | §2 称实时链路「SOLA 与 f0 缓存对齐官方已实现」vs 06 §7.2 增量缓存已实证回退（1fd20fe）——表述时点差，06 更准 |
| 06-实时流式推理规格.md | 实时流式推理**重写依据**（自包含规格，压缩后可独立开工） | 块长建议 1.0s（160 倍数硬约束，GUI 0.5/1.0/1.5s）；性能目标 1.0s 块推理<1.0s（推算 ~0.17s?）；f0 整窗+_TAIL_FRAMES=3 优先，增量缓存可选且需 TextEncoder skip_head 截断前提；return_length=块帧+5 帧；SOLA 40ms+10ms；三口径验收（时长±1 帧 / 平坦度<0.5 / 窄带 16-19.5kHz 能量比<5×）+ 确定性 seed=42 maxdiff=0 + 禁正弦波；旧教训：np.interp 84×→sinc 1.4×、缓存 74% 跳变回退、D1 正弦假结论 | 块长建议 1.0s vs 现状 0.5s（目标 vs 现状，非冲突）；官方参数 0.25s/2.5s 与 03/04 一致 |
| 08-UI迁移清单.md | 静态 Web UI → Flet 桌面 GUI 迁移清单（T1 完成） | 两套 UI 并存（网页保留不动 + Flet 桌面替代「正经推理」）；实时 UI 只做非网页版（Tkinter 保持，不迁移 Flet）；gui_flet.py 唯一入口；index.html 899 行 5 页签；训练页 2026-10-01 工作区化（项目/任务支持中文、exp 只读）；ACTIONS：T1 已实现 3 个（health/list_models/list_files），infer/batch=T3，训练/工具=T4 | UI 滑块 idxr 默认 0.75 vs API Form 默认 0.0（呼应 01 P-ENTRY-007）；训练页日期 2026-10-01 晚于 01（09-26），但 /projects 端点 01 已收录，一致 |
| 11-训练图下沉Zig设计.md | 训练图 Zig 表示（GraphSpec）+ 图执行器 + Py↔Zig 接口设计（2026-10-01 设计定稿 T1） | 目标 CUDA 3 倍内：≤2.5s/步（batch=1）、batch=3 ≤1.7s/样本（现值 7.0s/步）；每步固定开销 ~1.5s 目标降 50-70%；submit+wait 6-13ms/次由异步流水线消除（MAX_INFLIGHT=4）；GraphSpec SSA buffer 句柄、op 码 1-26；实测 dispatch 上限 **8192**（engine.zig:570，recorder.zig:44 注释 384 为历史值）；全训练图 ~2000 节点单批可行；B1（conv1d_groups bwd）已 GPU 化 rel 差 ~1e-6；AdamW 维持 Python（GPU flat 慢 3×）；RVC_TRAIN_GRAPH=0 默认关；POC=判别器 S forward（BR_FWD=1 已验证） | 8192 vs 01 的 384；leaky_bwd op22 就绪 vs C1 评估称「遗留候选」；目标 ≤2.5s vs C1 的 3-5s（目标收紧） |
| 11-训练图整体GPU化评估.md | 训练图整体 GPU 化评估（阶段 C1，2026-09-27）——**决策：跳过** | forward 全 numpy f64（conv 已 einsum→BLAS matmul 化）；bwd：conv1d/conv2d/conv1d_groups 已 GPU（RVC_TRAIN_CONV1D_BWD_GPU 默认开）、attn numpy、其余 numpy；每层梯度回 host（f64 链）；跳过理由：层间 leaky 断链 + f32 vs f64 精度红线（mel/kl 敏感）+ 复杂度；转阶段 D：reshape 7.1s/3 步（~5.9 万次/步）为 Python 层最大可减项、D4 numba JIT 重点、br 复用 ~9000 次/步；遗留候选：C4 GPU 原子归约 / 引擎 leaky backward / attn backward（B3） | 跳过决策 vs 11-Zig 新路线（演进非矛盾）；「leaky backward 未实现」 vs 11-Zig op22 已就绪——11-Zig 对 |
| 训练耗时测量表.md | 训练全流程耗时/CPU/GPU 占用第一版实测（J30 目标#4） | 机器 Radeon Pro VII 16GB / CPU 8 核 / 24G 内存 / 60G 分页；3 wav→78 段；六步：切分 273.4s（磁盘污染值）/ F0-rmvpe 26.8s / HuBERT 12.0s（14090 帧）/ 索引 3.0s（CPU 13.6%，唯一可靠）/ 训练 167.3s·8 步（FAIL 磁盘满）/ savee 0.1s（FAIL 无 ckpt）；≈20s/步（污染值）；用户真实 361 样本日志 ≈7s/步（batch=3 短样本，可信）；GPU 0%=测量盲区（profile_op 未包裹）非真实；CPU 低估（spawn 子进程未计入） | 20s/步（污染） vs 7s/步（11-Zig/用户日志）——7s 对；切分 273.4s 为磁盘写满放大值不可用；GPU 0% 勿误读为「训练不用 GPU」 |

---

## 二、摘要段

### 1. 技术栈（引擎能力 / 算子覆盖 / 后端）

- **引擎**：`engine/`（Zig 0.14 + GLSL 计算着色器，`rvc_core.dll`）全部自研，无上游代码（05 §2）。batch op 码 1-26：F1 段用 1,2,8,9,12,13,14,19；F2 用 1,2,5,6,3,4,19；F3 用 1,2,5,6,3；D1 用 2,6,23；B1 用 24,25,26,22（含 leaky_bwd op22、conv1d_groups bwd 三模式 24/25/26）（11-Zig §2.3）。覆盖：matmul/conv1d/conv1d_groups/conv2d/convT1d/transpose/attn_qk/attn_sv/elementwise/softmax(8)/layer_norm(9)/group_norm(15) 等；**缺口**：mul_const/标量乘、超越函数单算子（exp/log/sqrt/pow/sigmoid/tanh/gelu）、shape 算子（reshape/slice/concat/flip/pad）、add_inplace 不支持广播、conv_t1d 仅对称 pad、通用归约（gb 归约回落 Python）（11-Zig §2.3 校正段）。
- **后端两级抽象**：算子级 `runtime/backend.py`（RVC_BACKEND auto→vulkan/numpy，14 算子，register_backend 扩展点，缺实现回退 numpy）为唯一正式生效路径；后端级 `backend_api.py` ABC 为草案且 `RVC_BACKEND_API=1` 默认关；高性能路径（vits/hubert/rmvpe/pipeline）直接硬编码 vulkan_ops 具体类（BatchRunner/常驻/池化/async 无等价抽象）——**换 OpenCL 需改模型核心文件**（01 §2.5）。
- **模型 GPU 化程度**：hubert（conv 栈/attn QKV/FFN GPU，scores/softmax/LN/GELU numpy，批量上限 19 块）；rmvpe（UNet encoder 全 GPU、decoder 部分、BiGRU GPU 单 kernel）；vits（enc_p q/k/v GPU、flow 全 GPU、dec 整段驻留单 commit，批量上限 6 块，61 dispatch/块/级）；**fcpe 全 numpy 无任何 Vulkan 路径**（01 §3.1）。批量块数上限与引擎 dispatch 上限隐含绑定（P-MODEL-007）。
- **硬件基线**：AMD Radeon Pro VII 16GB、CPU 8 核、24G 内存、60G 分页（测量表）；引擎 GRID 上限 `2^31`/`0xFFFFFFFF` 为硬编码该卡实测值，无设备能力查询（P-BE-006 换卡风险）。

### 2. 训练性能相关（基线 / 优化目标 / 收益数据）

- **基线**：单步 5-10s（C1，09-27）→ 7.0s/步 batch=3（11-Zig J27 口径，与用户 361 样本日志 ≈7s/步吻合）；其中每步固定开销 ~1.5s（batch=1）；测量表 20s/步为磁盘写满污染值；CUDA 参考 0.8-1s/步。
- **优化目标**：C1 阶段 C 目标 5-10s→3-5s（**已记录跳过**，收益/风险比差）；11-Zig 新目标 = CUDA 3 倍内：≤2.5s/步（batch=1）、batch=3 ≤1.7s/样本（现状 2.33s/样本·7.0s/步）。
- **收益数据**：每步固定开销降 50-70%（录制/回放/簿记下沉 Zig）；submit+wait 6-13ms/次由异步流水线消除；B1 段中间张量零往返；reshape 7.1s/3 步（~5.9 万次/步）为 Python 层最大可减项（阶段 D 重点 D4 numba JIT）；br 对象复用 ~9000 次/步（D2）；**AdamW 维持 Python**（J23 实测 GPU flat 慢 3×，无图化价值）。
- **精度约束**：训练链现 f64 numpy 精确计算，图执行器 f32 引擎 → 逐段 maxdiff 验证（容差 ≤2 f16 ULP 先例 / rel 1e-6）；B1 已上线 rel 差 ~1e-6 达标；mel/kl 链敏感**高风险**（11-Zig §1/§2.4、11-整体GPU化 §4）。
- **现状**：forward 全 numpy（conv 已 einsum→BLAS matmul 化）；bwd conv1d/conv2d/conv1d_groups GPU、attn numpy、其余 numpy；每层梯度回 host（f64 链）（11-整体GPU化 §1）。

### 3. 实时规格（关键机制 / 验收标准）

- **必须保留的机制（M1-M8，06 §2.1）**：M1 前文上下文窗口（滚动、hubert 全窗）；M2 f0 增量+1024 帧环形缓存（官方语义）**或**整窗+_TAIL_FRAMES=3 尾帧覆盖（本项目推荐，缓存启用前提=TextEncoder skip_head 截断）；M3 vits 部分合成（skip_head/return_length，flow 24 帧前文预热）；M4 SOLA 拼接（40ms 缓冲+10ms 归一化互相关搜索+sin² 淡入淡出）；M5 return_length 输出余量（块+50ms=5 帧@10ms）；M6 静音门（状态机+自适应噪声地板 P10×K、连续 3 块静音跳过合成）；M7 抗混叠重采样（sinc，禁 np.interp 线性）；M8 设备采样率适配（sr_type，44.1k 设备）。
- **本项目设计参数**：块长建议 1.0s（16k=16000 样本=100 帧；**160 的倍数硬约束**；GUI 0.5/1.0/1.5s 默认 1.0s）；性能目标 1.0s 块推理<1.0s（参考：离线 12s pm ~2.1s → 单块 1.0s≈0.17s?）；numpy 后端仅文件模式可跑。
- **验收标准（三口径 + 确定性 + 听感，06 §6，禁正弦波）**：① 时长契约：文件流式输出时长=输入时长±1 帧；② 频谱/伪影：帧频谱平坦度<0.5（咔嗒白噪特征≈0.86、语音≈0.27）；16-19.5kHz 异常带能量比<5×（旧 np.interp 84×、sinc 修复后 1.4×）；mel 距离合理（参考 B5 咬字修复 0.829→0.8924 判据）；③ 听感：设备+文件各一次，「正常说话输出正常、无持续元音、无气泡感、无咔嗒」；④ 确定性：RVC_FIXED_SEED=42 三次运行逐位一致（maxdiff=0）。
- **验收素材**：真实人声（输入原音频_60-90s.wav / 0-30s.wav）+ 实际模型（gan1_e50_s4100.pth 40k、f0G48k.pth 48k）+ 原版对照音频；**旧实现教训**：正弦/合成测试音给假结论（D1 对比被推翻、398Hz 假信号）。

### 4. 推理 / UI / 合规要点

- **推理**：离线 pipeline/vc 语义是「正常说话输出正常」的对照基线；检索 IP 度量（IndexFlatIP/metric=0）全按 L2 检索、与 faiss 不等价且无告警（P-RET-001·高）；CLI/API 默认 index_rate 0.75 vs 0.0 不一致（P-ENTRY-007·中）；并发推理共享同一 VC 实例且无 per-model 锁、clarity_mix 模块级全局态（P-ENTRY-003·高）；/infer 上传无大小上限、同步长任务占线程池（P-ENTRY-001/002·高）。
- **UI**（08）：网页版保留不动、Flet 桌面版（gui_flet.py）为「正经推理」桌面替代、二者功能等价；实时 UI 只做非网页版（Tkinter 保持）；每个实体按钮对应 ACTIONS 动作函数、可 headless 命令行直调；训练页 2026-10-01 已改自研工作区架构（项目/任务支持中文，webui.py gradio 入口同步工作区化 deec22e）；T1 已完成 3 个动作、infer/batch=T3、训练/工具=T4。
- **合规**（05）：上游 LICENSE 原样保留；infer/ 15 个 .py 原版拷贝未修改（避免误标，保持原样）；runtime/ 自主重构不视为直接衍生；新文件头部规范（Copyright (c) 2026 RVC-Vulkan project contributors + SPDX-License-Identifier: MIT + 上游声明）；AUTHORS 指向上游、CONTRIBUTORS 待实际署名；README 已有独立移植声明；合规状态 ✓。

### 5. 冲突候选清单（同一数字/结论在不同文档不一致处，标注可能对）

| # | 冲突点 | 各方说法 | 可能对 |
|---|---|---|---|
| 1 | 块长默认值 | 01=0.25s（旧代码快照）｜02/04=0.5s（现状）｜06=建议 1.0s（目标） | 演进线 0.25→0.5→1.0；**现状 0.5s（02/04）** |
| 2 | f0 跨块策略 | 04 列「f0 环形缓存」为 P0 必须｜06 整窗+_TAIL_FRAMES=3 优先、缓存可选且需 TextEncoder 截断前提（1fd20fe 已实证回退、74% 边界跳变） | **06**（有实证、更晚定稿、为重写依据） |
| 3 | 引擎 dispatch 上限 | 01=384（recorder.zig 注释）｜11-Zig=8192（engine.zig:570 Recorder.init 实参，注明 384 为历史值） | **11-Zig**（更新+实测，全图 ~2000 节点单批可行） |
| 4 | 引擎 leaky backward | C1（09-27）称「遗留候选未实现」｜11-Zig（10-01）leaky_bwd op22 已就绪并入 B1 段 | **11-Zig**（更新） |
| 5 | 05 实时链表述 | 05 §2「SOLA 与 f0 缓存对齐官方已实现」｜06 §7.2 增量缓存已回退、整窗优先 | **06**（缓存方案已被实证否决；05 为 T6 时点表述过时） |
| 6 | 训练单步目标 | C1=3-5s（阶段 C，已跳过）｜11-Zig=≤2.5s/步、batch=3 ≤1.7s/样本（CUDA 3 倍内） | **11-Zig**（最新目标，目标收紧） |
| 7 | 训练单步现状 | 测量表 ≈20s/步（磁盘满污染）｜7s/步（用户 361 样本日志 / 11-Zig J27） | **7s/步**（20s 为污染值） |
| 8 | CLI/API 默认 index_rate | CLI=0.75｜API=0.0（01 P-ENTRY-007）｜08 UI 滑块默认 0.75 | 真实缺陷待统一（建议按 0.75 对齐） |
| 9 | 实时上下文窗口长度 | 01=1.25s（0.25s 块时代：extra 1.0s+块 0.25s）｜02/04=1.3s（extra 1.0s+overlap 0.3s） | **1.3s（02/04）**，01 为旧参数组合 |
| 10 | 测量表 GPU 占用 0% | 测量表自述「0% 是盲区非真实」（profile_op 未包裹）｜01/11 系确认 GPU 在跑 | 勿误读为「训练不用 GPU」；需补 profile_op 后复测 |
| 11 | 官方默认块长/前文 | 03/04/06 三处一致：官方 GUI 0.25s / extra 2.5s、VST 130ms / 2.0s、w-okada 512ms | 一致，无冲突（作调参基线） |
| 12 | 判别器 S 链路验证 | 11-Zig「BR_FWD=1 已验证 op23/conv2d 整链」｜C1「层间 leaky 断链」 | 11-Zig 更新（引擎已补 op22/23 能力，C1 评估时点缺口已闭合） |

---

## 三、模糊数据标注（「?」项）

- 06 §3.1「离线 12s pm ~2.1s → 单块 1.0s ≈ 0.17s」：线性折算推算值（2.1/12≈0.175），非实测。
- 06/02「0.5s 块 numpy+40k 单块 ~500-600ms > 块长」：量级估计，非精确实测。
- 11-Zig「全训练图 ~2000 节点」「dec 链 ~300+ 节点」：按模型结构估算，未逐节点统计。
- 11-整体GPU化「reshape 7.1s/3 步、~5.9 万次/步」「br ~9000 次/步」：近似量级（C1 文档自述）。
- 03 文件状态为 v1 起草（两个网络调查子代理结论「待合并」），其中 w-okada / RVC-Project 2.3.260718 行的数字以该文件表格为准，合并后可能有修订。
- 08 UI 滑块 idxr 默认 0.75 与 API Form 默认 0.0 的差异，前端若显式传值则无实际影响，需核对前端是否传默认——未在文档中确证，标注为可疑点而非定论。
