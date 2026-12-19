# AGENTS.md — 本仓协作规则

> 本文件是 `rvc-vulkan` 的**规则文档**。任何人或 AI 在本仓动手前先读这里，
> 再看 [`docs/项目总入口.md`](docs/项目总入口.md)。
> 判断真实进度一律以 `git log/show` + 代码为准，不要只信交接文档。

## 1. 目录整洁（硬规则）

**仓库根目录只允许存在正式文件**：`README.md`、`LICENSE`、`AUTHORS`、
`CONTRIBUTORS`、`MIT协议暨相关引用库协议`、`requirements*`、`AGENTS.md`、
正式入口（`webui.py`、`realtime_gui.py`、`torch_compat.py`）、
`install.bat` / `go-*.bat`、`.gitignore` / `.gitmodules`，以及正式目录。

- ❌ 禁止在根目录新增 `_xxx.py`、`_xxx.log`、临时 wav、zip、`rvc_core.cache`、
  探针脚本、pid/flag、一次性验证脚本。用完即归档，不留残骸。
- `_diag/` **只放结论性 Markdown 文档**。脚本、日志、`.npz`/`.pkl` 梯度转储、
  `.pyc`、`.pid`、`.flag`、`.err`/`.out`、临时输出一律不得留在 `_diag/`。
- `_diag/` **顶层只放当前有效的结论 + 被活跃文档引用的证据**；过期一次性诊断
  移入 `_diag/archive/YYYY-MM/`。索引见 `_diag/README.md`。新增文档前先查索引，
  确认不是重复造。
- 需要长期复用的 bench / 验证脚本放 `tools/bench/`（用法见该目录 README）。
- 一次性脚本与中间产物放 `_archive/YYYY-MM-DD-cleanup/`（已被 `.gitignore`
  排除，本地保留、不入库、不进发行版）。
- **bench 运行时产物一律写 `_archive/YYYY-MM-DD-cleanup/bench_products_YYYYMMDD/`**：
  `bf_out_*/`、`bf_steps_*.txt`、`loss_*.json`、日志。锁文件写
  `workspaces/.train_lock`。脚本改产物路径时要同步改所有 bench 脚本与
  `tools/bench_ready.py`，避免「脚本写 _diag / 门禁查 workspaces」的错位。
- 新产物写 `workspaces/` 或 `输出/`（已忽略），不要散落在源码目录。
- 收工前 `git status --short` 必须干净：临时文件要么提交、要么归档、要么删除。
- 归档时保留原相对路径，并在归档目录写 `README.md` 说明内容与恢复方式。

## 2. 进度记录与文档真实性

- `docs/` 主状态文档必须与 HEAD 同步。**禁止只写 `wip:` 提交而不更新文档**。
- **文档只做索引，代码才是事实。** 任何"当前进度/当前性能/当前默认值"的断言，
  写之前必须用 `git log` + 读代码核对一遍。历史教训：本仓多份交接文档
  长期滞后且互相矛盾（详见 `docs/项目总入口.md` §四）。
- **一份文档只有唯一"当前"段。** 状态更新时，旧内容要么删、要么显式降级为
  「历史快照（仅备查）」，**不允许两个地方都自称"最新"**。
- **被推翻的结论必须在原位留痕**，格式：
  `> 🔴 已作废（YYYY-MM-DD）：原说法 X；实测 Y；见 <新依据>`。
  不允许悄悄改数、也不允许旧数字继续躺在"当前状态"里。典型已作废项：
  `-48%` / `-55.8%` / `9.75s 当前基线` / `6.4s 当前基线` / `5.0s 地板`。
- 一份文档内部、以及同一 commit 内的多份文档，不得互相矛盾。
- **文档只能归档、禁止删除（硬规则）**：`docs/` 与 `handoffs/` 下的任何
  文档，包括历史快照、过期交接、backup 文档，一律不得用 `git rm` /
  `rm` 永久删除。作废文档要原位留作废横幅，或移入 `_archive/` 对应
  日期目录（保留原相对路径 + README 说明），绝不允许从仓库消失。
  （历史教训：`60ed1d3` 删 `docs/decouple_training.md`、`1a301ba` 删一批
  `docs/_backup_2026-09-30/` 文档，均无归档，只能从 git 历史恢复。）
- 性能数字必须带 **batch + 轮次 + 环境**；旧数字要显式划掉。
- **单步 smoke 只证明「能跑通 + loss 对齐」**，含一次性建图 / alloc 开销，
  配置间会非单调，**不得当性能结论**。至少 10 轮稳态中位数才有区分力，
  写进发布结论需 ≥20 轮（K-76）。A/B 必须同 batch、同基线、只差一个开关。
- **性能结论必须附数值等价性证据**：`bench_final.py` 会输出 `BF_LOSS_CFG`
  并落 `loss_<cfg>.json`，逐项 loss 不对齐的开关一律不许判「可默认开启」。
- 代码改了默认开关或门控链，同步更新 `docs/04-训练子系统.md`、
  `docs/11-决策记录.md`、`tools/bench/README.md`。
  （`docs/training_perf_handoff.md` 已作废，只作历史清单，不要往里加状态。）
- **训练性能结论的权威文档是 `docs/14-训练性能架构瓶颈与优化路线.md`**。
  任何新的性能判断先对齐它；要推翻它，必须带 ≥20 轮实测 + 数值等价证据。
- **瓶颈归因必须用硬件计数器**（`tools/bench/submit_probe.py` → `rvc_ts_stats`
  的 `busy_ns` / `submits`），不能用「某段 wall 很长」推断——wall 长可能只是因为
  在等主机。2026-11-07 同一天犯过两次：把 bp 算子计数当提交次数（40 vs 真实 181）、
  把主机空转算进 GPU 账（"kernel 慢十几倍" vs 真实 3.05×）。见 K-93。
- `RVC_TS=1` 的 run **不可作性能基线**（含 query 开销），只用于读 submits / busy 占比。

## 3. git

- `origin` 指向上游 RVC-Project CUDA 仓库，**禁止 push**。仓库是浅克隆，
  `ahead N` 不是"待推送提交"。
- `dec_bwd` / `encqflow` 是外部 worktree，`experiment` 分支有意不合并。
- 提交前确认不含 >100MB 文件与调试转储；`_archive/`、`workspaces/`、
  `assets/*`、`_diag/*.log`、`*.npz`/`*.pth` 已在忽略列表。

## 4. 构建与验证

- **必须用项目虚拟环境**：`.venv/Scripts/python.exe`。宿主系统 `python`
  的环境**没有 numpy**，直接跑 bench 会
  `ModuleNotFoundError: No module named 'numpy'`。
  （宿主环境是复合的，可能来自 WorkBuddy / DSH / CUCKOO 等，来源会变；
  本规则只描述「宿主 python 缺 numpy」这一环境属性，不绑定具体工具品牌。）
- 引擎：`cd engine && zig build`（**勿用 ReleaseFast**），产物
  `engine/zig-out/bin/rvc_core.dll`。bench 脚本一律用本仓 DLL，
  不要再指向 `D:/tmp_zig_build/bin/rvc_core.dll` 的旧引擎。
- 跑 bench 前先 `.venv/Scripts/python.exe tools/bench_ready.py`
  （6 项：内存 / 磁盘 / 残留 python 进程 / `.train_lock` / DLL 新鲜度 / 引擎创建）。
  「残留 python」按 **内存 ≥512MB** 判定（只有加载过模型的训练进程才抢显存；
  工具宿主 / `py_compile` 等短命进程不算，2026-11-07 修正误报）。
- 纯 CPU 回归测试：`.venv/Scripts/python.exe tools/bench/test_graph_runner_destroy.py`。
- **训练互斥锁统一用 `tools/bench/_bench_lock.py`**（`acquire` / `release`）。
  禁止再写裸 `while os.path.exists('.train_lock'): sleep(5)`：旧版把
  `import numpy` 放在 `try/finally` 之外，用错解释器时进程退出但锁残留，
  后续 bench 白等 3600 秒。所有 import 必须落在 `try` 内，异常也释放锁。
  遇到死锁先检查 `workspaces/.train_lock` 里的 pid 是否还活着，死了就删锁。
- 训练开关的**默认值一律以代码为准**（`runtime/train/adaptive.py` 的
  `_NORMAL_ENV` + 各模块 `os.environ.get` 默认值）。`docs/training_perf_handoff.md`
  的 env 表是 2026-10-05 的历史清单，已作废，不可作为现状依据。
- 关键门控链：`RVC_TRAIN_GRAPH_ENC=1` + `RVC_TRAIN_ATTN_MATMUL=1` 是
  `RVC_TRAIN_GRAPH_ENC_BWD` 生效的前置条件；单设 ENC_BWD 会空转。

## 5. 变更历史

- 2026-11-07（一）：建立本规则文档；把 `_diag/` 1116 个非文档文件与根目录
  28 个一次性文件归档到 `_archive/2026-11-07-cleanup/`，常用 bench 脚本
  提升为 `tools/bench/`。
- 2026-11-07（二）：`_diag/` 顶层 296 → 44 份（其余 252 份入
  `_diag/archive/2026-10/`），新建 `_diag/README.md` 索引；
  归档 `docs/NEXT_SESSION_PROMPT.md`、`docs/TRAINING_PERF_HANDOFF_NEXT.md`
  （均为 10-05 过期交接）；`docs/training_perf_handoff.md` 加作废横幅；
  重写 `docs/项目总入口.md`；新增 `docs/14-训练性能架构瓶颈与优化路线.md`
  （架构级结论 + 三阶段路线）；新增 K-90/K-91/K-92 决策；
  本节新增「文档真实性」硬规则。

## 6. 压缩上下文后必须恢复的管理规则（2026-11-28 用户口述，已 adopt）

> 本节来自用户跨对话口述，不是某次 AI 的推断。接续者压缩后若丢失上下文，
> 以本节为准；与旧文档冲突时以本节 + 代码为准。

1. **用户指令是待执行动作，不是待验证假设**：明确要求「下沉引擎」就直接
   实现，验证只能服务实现，不能替代实现。探针/决策记录不算产出。
2. **NPY/numpy 是早期验证脚手架，不是最终架构**：用户原话「NPY最初只是
   验证用的」。「下沉到引擎 ZIG」是既定路线，不是可选项。
3. **不把一种实现失败当成整条路线失败**：效果不如意先检查下沉实现是否有
   问题（K-193/K-195/K-201/K-206 都是「实现错非方向错」的先例），不得
   据此封死路线。
4. **硬约束**：不动模型、不换硬件。
5. **旧文档只能归档、不得删除**（已写入 §2 硬规则）。
6. **本地 Git = 独立内部仓库**（区别于「本地提交不 push」）：用户另建的
   内部未公开仓库用于隔离私有 RVC-Vulkan 工作与上游 CUDA origin。
7. **实时推理是「暂时搁置，1.0 后补」，不是废弃**：项目主入口与 docs/05
   的「废弃」口径待改为「暂时搁置」（Q11 待用户最终拍板具体文案）。
8. **环境是复合的**（WorkBuddy / DSH / CUCKOO）：规则只描述环境属性，
   不写死工具品牌（§4 已按此改写）。
9. **判负需台账 + 复测**：环境是个人电脑长期不干净（5.6GB~21.7GB 内存
   漂移），墙钟与 busy/submits 单点判负不可靠；`time.process_time()`
   是唯一可靠 CPU 判据。判负结论要带环境状态与复测标记。
10. **性能验收口径**：`docs/14` §6「逐位 or maxdiff」，梯度 maxdiff ≤1e-5
    达标（用户从未 adopt 逐位为硬约束）。

## 7. 当前路线进度（2026-11-28，训练性能架构型优化）

> 权威文档：`docs/14-训练性能架构瓶颈与优化路线.md`；决策：`docs/11` K-xxx。
> 唯一主线：把 numpy 验证层按段下沉到 Zig/Vulkan 引擎（§10.5 段级录制）。

- **已默认生效**：attention 12 步整段反向图（46/47 节点一图一次提交，
  梯度全程 BatchTensor 不落地）。CPU B=1 -18.5% / B=4 -15.2%，梯度
  maxdiff ≤3e-8，20 步 loss 偏移 0.43% 稳定。K-227。
- **已交付并生产启用**：dec/disc 段级图（bwd_gh，29 节点一次提交，B=3
  默认），K-215。
- **已判负锁定默认关**：逐算子/小链下沉（MULBP/DEWEIGHT/ACTBWD/NSFFUSE/
  FULLGPU），`time.process_time()` 实测 CPU +14%（K-218）。但「到顶」
  结论（docs/14 §10.22、K-189）的前提「下沉已做完」是错误的——
  numpy 下沉未完成，vits_train.py 仍有约 40 处 `nb.` 调用。
- **可靠判据**：`time.process_time()` 测 CPU 时间；墙钟受环境 ±100% 漂移，
  busy/submits 漏 CPU 侧，均不可单独判负（K-212/K-218/K-223）。
- **第二个段级交付**：enc_p dense 段图（ln2+conv2 | conv1+ln1+conv_o，
  图 2026-10 已构建但从未接线，本轮完成接线 `_make_dense_fused_bp`）。
  分组 A/B 看似 CPU -4.4%~-17%，但**真交错复测翻转**：ON 平均慢
  6.5%（3 对中 2 对慢），分组结果是顺序+漂移假象，CPU 净负（同
  K-218）；梯度 maxdiff 4.4e-5（相对 4.24e-7），loss 20 步漂移
  2.1%。双重理由默认关 `RVC_TRAIN_ENC_DENSE_BWD_GRAPH`（env 可开），K-228。
- **第三个段级交付**：enc_p qkv 段图（conv_q/k/v 一图，K-229），`_make_qkv_fused_bp`
  接线完成；60/60 梯度齐全、worst abs 9.5e-6<1e-5、loss 首步逐位无发散。
  **用户口径：环境脏，性能数字不可当真——本轮不据性能封死方向**，默认关
  沿用 K-228 保守策略，env `RVC_TRAIN_ENC_QKV_BWD_GRAPH`。至此 enc 层
  attention+dense+qkv 三段图化闭环全部接通。
- **第四个段级交付**：enc_p 输出投影段图（conv1d+mul → proj 图，K-230），
  `_make_proj_fused_bp` 接线完成；单独 proj **29/29 梯度逐位一致**（worst abs
  0，可复现 `proj_grad_cmp_final.log`），loss 首步逐位、16 步无发散；三段全开
  联动不崩（叠加误差 1.5e-5，非 proj 自身）。env `RVC_TRAIN_ENC_PROJ_BWD_GRAPH`
  默认关，性能挂起（脏环境）。至此 enc 层 + 输出投影图化闭环全部接通。
- **下一步**：等环境干净后按台账逐条重测 dense/qkv/proj 的 process_time
  （真交错）再定默认；数值误差源 conv op24 f32（f64 无法消除，K-228），
  若要默认开需先解决 dispatch 开销。B=4 口径待补。
## 7b. batch 线性恶化（用户 2026-11-29 新增最高优先问题）

B 增大时每步时间线性上涨（B=1/2/4=4.42/8.31/14.48s，官方持平~0.9s），
倍率 4.9→9.2→16.1×，是逼近原版的最大障碍。根因（硬件计数器，K-231）：
判别器 bwd_run 2.03×、dec _ypre_bp 2.95×——batch 维未并行。
已试并回退：lane flatten conv1d_groups gw（busy +7.6%）、grid.z=B+reduce
（K-177 慢 7.7%）。已落地 op64 split-K matmul（K-232）：单算子数值
≤3.9e-7；判别器 gw 真接线（round1 修正了未落盘的假数据）后 loss 12 步
逐位 maxabs 0，但 busy **+1.4%**（reduce dispatch 开销 > 收益）→ gw 非
主瓶颈。确定性探针（det_batch.log）：B=1/3 断链次数 474/476 不变、字节
60.2M→119.7M×1.99——batch 线性是数据搬运量 + gather 吞吐。设备无 atomic
float 扩展。**根因系统分析（K-233）**：batch 是数学归约维（gw/gb 输出无
B 维），MAC ∝ B 必然，B=1 时 WG 已远超 60CU 饱和——「拆 grid 消斜率」
整条思路不成立（解释连续失败）；本轮又试 local_size 64→256（+11~27%
已回退）。斜率 = 每 B MAC（不可改）× 每 MAC 代价（唯一可优化）。
**方案 A f16 已证伪（K-234）**：f16 matmul maxdiff 2-4e-4 ≫ 1e-5，
数值不达标；CG=0 tiled gw busy 降 5-6% 但 submits +65、斜率不变。
**边界修正（K-241 推翻 K-234）**：K-234 曾判「斜率无解」，前提是逐算子
已判负；K-241 证实逐算子判负被 op62 的 B 维 bug 污染（buffer 只分配
C*P、shader 不算 batch），修好后 B=3 CPU **-9.6%**——「斜率无解」结论
作废。**方法论硬规则**：遇判负先扫 kernel/接线层的 B 维处理，不轻易
封死方向。f16 数值不达标仍成立（K-234），但不是「无解」的唯一依据。另 K-235：cProfile 定位 FFT 为第二大
CPU 头（26%），scipy.fft 单算子快 3.3× 但破数值（loss 偏 1.66%）且整步
仅 -4%，已回退——FFT 加速在 maxdiff 口径下也不可行。cProfile 另示
mem_alloc 1019 次/步走 J25 suballocator（默认 6144MB 切块，≈2.6% CPU）
非主瓶颈。K-236 澄清：cProfile 的 FFT 4.99s/734 次主要是训练前预计算
361 样本（一次性），非稳态；稳态真瓶颈是 `graph_runner.run` 5.14s/540
次（GPU fence ~9.5ms/次）。async（batchCommitAsync/async_run/wait_all）
已有，K-237 归因判别器 EncGraph.run+bwd_run 各 48 次/步（96 次 fence
≈0.9s，唯一量化空间）；async 脏环境无收益与 K-105/106 同向，按口径不
判负，待干净环境真交错复测。K-238：attention 反向图已接 async，同步
fence 120→16 次/步、loss 逐位一致（确定性验证通过），性能待干净环境
验收。K-239：按用户思路验 f64→f32 bp（`RVC_BP_F32` 默认关）——微基准
快 2× 但多数 bp 已走 GPU，整步仅 1.4% 噪声内，f64 遗留确认但收益有限。
K-240：dec 反向 convT gw 的 host einsum→引擎 matmul（`RVC_CONVT_MATMUL`
默认关），发现 g_bwd ×2.93 隐藏主因，loss 16 步逐位、CPU 方向正收益
~4% 待验收。K-241：op62 mul 反向 B 维 bug 修复，B=3 CPU -9.6%、B=1/3
loss 全逐位。`RVC_BP_F32`/`RVC_CONVT_MATMUL`/`RVC_TRAIN_MULBP_GPU` 均
默认关、收益待干净环境验收。K-242：ACTBWD_GPU **默认开**——确定性判据
（loss 逐位 + 断链 -12%）明确正收益，历史逐算子判负是脏环境墙钟假象；
**确立规则：默认开关依确定性判据，不依脏环境墙钟**。K-243/244/245：2h 干净窗口真交错 A/B 全面验收——op47 convT 下沉（`RVC_TRAIN_CONVT_BWD_GPU`，B=1/3 loss 全逐位、B=3 快2.5%）**默认开**；MULBP/BWD_ASYNC/DEC_BWD_ASYNC/GRAPH_ASYNC/C2B3/enc段级反向图化/线程限流均 <3% 无收益维持默认关。GPU 归因：B=1 wall2.84/GPU0.90/submits210、B=3 wall5.64/GPU2.12/submits210（submits 与 B 无关）；cProfile 证 graph_runner.run 随 B 2.32×≈GPU busy 2.35×，是 GPU 真算非 host 空转。K-246：架构级多图合批已落地（submit 214→182/step -15%、loss 逐位，但 wall 无改善，默认关）。K-248：G 步判别器 gw/gb 死重量消除（gx_only 跳过 op25/26+P im2col）——GPU busy -5.3%、loss 逐位、B=1 墙钟快 2.2%，**默认开**。K-249/250：conv1d_groups 前/反向 shader 消除冗余整数取模/除法（J27/J27b）——loss 逐位、GPU busy 累计 B=1 -5.7%/B=3 -2.4%。K-251：deweight_norm 重复 L2 norm 消除（f32 复用）——loss 逐位、B=1 快 3%，默认开。K-255：G 步判别器 real 分支死工作消除——submit 214→205、GPU busy -8.9%、B=1 墙钟快 3%、loss 逐位，**默认开**。K-264：**硬规则——默认开必须过 ≥12 步 loss 轨迹逐位**（3 步不足）。K-265：24 步验证确认逐位。K-266：**硬件计数器否定「batch 未并行」**——GPU busy/sample 随 B 下降、submits 恒定 201；每步 ∝B 是数学必然，勿做 batch 拆分。K-273：ACTBWD_GPU 24 步补验暴露分叉（maxabs 4.83），已回退默认关。K-317 **硬规则：所有 f64→f32 归约改变的开关（CONVT/ACTBWD/BP_F32）都在 step1~2 突破 1e-5 容差，禁止默认开**；当前 4 项默认开优化全逐位(maxabs 0.0)。目标 active。

## 8. 脏环境长期推进协议（2026-11-28 用户明确，硬约束）

> 用户：环境长期处于脏状态，性能验收数字不可当真；要求在这种环境下继续
> 不断推进，等真正干净后再做正式测试验收。本节是跨会话规则，不能因单次
> 会话的漂亮数字而废止。

1. **双层判据**：
   - 推进判据（随时可用，确定性）：数值等价（梯度/loss maxdiff）、机制正确
     （buffer 依赖、tape 逆序、ref id 对齐）、代码与文档一致性、git 状态。
     满足即可继续下沉、接线、交付代码。
   - 验收判据（挂起）：性能结论（process_time / wall 的真交错 A/B）只记录、
     **不据以判负、不据以默认开**。脏环境下任何 ±10% 内数字都可能是漂移。
2. **默认开关**：新下沉一律 env 默认关；默认开只在环境干净 + 真交错 A/B
   同时正收益 + 数值达标三者齐备时才允许（attention K-227 是唯一先例）。
   默认关不是判负，只是把性能裁决推迟到干净环境。
3. **不封死路线**：脏环境下测出的负收益只能标注「待干净环境复测」，不得写
   「封死/到顶/放弃」。K-228 分组 A/B 假象（真交错翻转）是反面教材。
4. **待复测台账**：`docs/判负与复测台账.md` 记录所有挂起的性能裁决（结论/
   环境/日期/复测触发/当前状态）。干净环境恢复后第一件事按台账逐条重测。
5. **干净环境判定**：`bench_ready.py` 6/6 通过 + 可用内存回到基线（≥8GB 且
   无其它大内存 python）+ 连续两次空跑基线 med 稳定（差 <5%）。不满足即
   视为脏，只跑确定性验证，不跑性能 A/B。

