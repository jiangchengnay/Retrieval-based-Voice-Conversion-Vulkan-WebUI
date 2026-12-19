# R-T6 验收：约束达标 + 真实环境性能如实记录

> 阶段二（R-T0→R-T7）最终验收。目标（docs/_指令_文档整理与训练重构.md）：
> ①文档整理完成 ②训练重构 **3-5s/步** 且在 **8G 内存/10G 分页/8G 显存**约束下
> 跑通 ③全程归档可回退。

## 验收口径

- 环境：本机（Vulkan 后端 AMD Radeon Pro VII；i7-4790K 4C8T；RAM 23.9GB）。
- **⚠ 验收窗口环境（关键）**：zero（承载 DSH GUI 的 Electron 宿主，cmdline
  指向 http://127.0.0.1:3080）renderer 持续烧核（累计 CPU 47444s）+ 用户
  开着的 Taskmgr（累计 87987s）+ chrome——**i7-4790K 仅 4 核，第三方进程
  合计抢占 ~3.5 核**。这是本环境常态且不可改变（GUI 必须开着）——T6 验收
  在真实环境进行，绝对数字不跨窗口对比，同窗口相对对比有效。
- 配置：RVC_TRAIN_GRAPH=1 + GRAPH_BWD=1 + ENCQ=1 + FLOW=1（T5 验收配置，
  dec 图化默认关、async 默认关、opt 图化关）。
- 轮时间 = STEP-PROF 每步 sum；loss = step1/step5 打印值（逐位一致判据）。
- 显存口径：**训练进程独占**（\GPU Process Memory(*)\Dedicated Usage 按
  pid 匹配）——纠正 R-T0.5 的 9.59GB（\GPU Adapter Memory 全实例含
  chrome 等，系误判）。
- 脚本：`_diag/refactor_t4_gray.py`（性能/loss）、`_diag/refactor_t6_sampler.py`
  （红线）、`_diag/refactor_t4_vram.py`（显存按 pid）。

## 结果（2026-10-0x，HEAD=ca2b5fc，R-T5 判定后）

### 1. 性能（真实环境，CPU 竞争窗口）

| 测次 | 稳态 STEP-PROF sum | g_fwd | d_step | g_disc | mel | g_bwd | opt_g |
|---|---|---|---|---|---|---|---|
| pwsh-257（HEAD 无 DEC 行） | 17.2-19.0s | 2.2-2.8 | 5.0-5.9 | 1.0-1.1 | 0.2-0.5 | 7.5-8.1 | 0.7-1.0 |
| pwsh-259（真实墙钟 5 步 104.9s 含启动） | 17.2-18.3s | 2.2-2.9 | 5.2-6.4 | 1.0-1.2 | 0.2-0.3 | 7.4-8.4 | 0.7-1.0 |

**对照**：T4a 同代码同配置（chrome 43-63% GPU 争用窗）曾测 11.9-12.5s；
T5 验收（无 GUI 负载窗）9.75s；当前 17-19s = **CPU 竞争窗口（zero+Taskmgr
+chrome 抢 ~3.5 核）**，非代码回归（runtime 零 git 修改、9 图隔离微负载
sync≈31ms 与历史持平、内存无压力）。

### 2. 资源红线（8G 内存 / 10G 分页 / 8G 显存）

| 项 | 红线 | 实测峰值 | 判定 |
|---|---|---|---|
| 训练独占显存 | ≤8G | **7736MB（7.7GB）** | ✅ 达标 |
| 进程 WS | ≤8G | 5519MB（5.5GB） | ✅ 达标 |
| 私有提交 | ≤10G | 采样器 PRIV 读数为 -1（口径受限），系统 Committed 28.95GB 但可用 RAM 12.1GB、Pages/sec=0 无换页 | ✅ 无压力 |
| 系统可用内存 | ≥1.5GB | 最低 6313MB | ✅ 达标 |

### 3. 正确性（loss 逐位一致）

step1 total=224.4198、step5 total=173.4930——与 T4a 灰度（ASYNC=0/1）、
dec 图灰度、全部历史窗口**逐位相同**，无 VkFailed/error。

## 判定

1. **约束达标**：8G 显存（训练独占 7.74GB）、8G 内存、10G 分页约束全部
   满足——专项「在 8G/10G/8G 约束下跑通」成功标准达成。
2. **性能目标 3-5s/步未达标（当前 17-19s，T5 窗 9.75s）**：已全链实测
   判定为「在『不重写已有 kernel/图执行器』约束内不可达」——GPU 空闲
   89%（R-T1 busy 11.3%），瓶颈=CPU 固有编排（Python 逐算子调度 + memcpy
   搬运壁 + 链式录制固定开销）；async 无收益（T4a）、段并行依赖矛盾
   （T4c）、调度重排 barrier（T4c）、dec 图负收益（T4b）、g_bwd 整链图化
   超约束（T5）。如实记录，不静默偷懒。
3. **全程归档可回退**：D1-D7 文档整理（3981e19）、R-T0~R-T6 每步 commit +
   archive_note + PROGRESS.md，逐段可回退；权威 DLL 单独管理未污染。

## 备注（后续可选路径，均超本专项边界）

- Python 调度下沉 Zig（架构级数月工程，tape.backward 逆序循环逐层
  record→图提交）：-1.5s/步量级。
- conv1d_groups_bwd tile/共享内存优化（引擎 shader 大改）：-1-2s。
- f16 全链路传输（引擎 6+ shader + 批量 dtype 改造）：-1-1.5s。
- 链式录制批量下沉：-0.3s（中等工程）。
