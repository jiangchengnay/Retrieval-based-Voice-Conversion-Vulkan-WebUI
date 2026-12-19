# VK-06 R5 草案 v0.2 建议稿（单轨侧）

> **状态：VK 轨单轨侧产出；契约冻结属 05 §3.6 未决项 1，本稿不冻结、不改 05 契约文档。**
> **本稿为 R5 最小接口草案的双轨评审输入物**：评审通过前，`runtime/backend_api.py` 内全部接口
> 仍标"占位、待双轨评审、非定稿"；本稿所有建议项均**待双轨评审冻结（未决项 1）**。
> 行号以 2026-10-29 改动后为准（`backend_api.py` 498 行、`backend_vulkan.py` 217 行）。

## 1. 定位与红线

- 范围：VK-06（03 §87-97）单轨侧**可做**部分 = 缺口梳理 + R5 v0.2 建议稿 + 最小接口位补齐。
- 不碰：未决项 1 冻结、05 共享契约文档、vulkan_ops 现有语义、backend.py/api.py/cli.py 行为、不 git commit。
- 依据：03 §87-97（VK-06 任务块）、05 §3.1/§3.6/§4、01 §2（P-BE-002~017）、02 §2（R-BE-002~017）、
  M2 §2.5（两层抽象现状与 40+ 处直接 import）。

## 2. 四类能力缺口梳理表

> 判定口径：**Backend ABC 现状**（`runtime/backend_api.py`）= 无/部分/有；
> **切换后端（如 OpenCL）影响** = 换后端时必须动什么。

| 能力 | Backend ABC 现状 | vulkan_ops / 现有实现现状 | 切换后端（如 OpenCL）影响 | 相关 P-BE / R-BE |
|---|---|---|---|---|
| **BatchRunner 录制式批量** | **无**：ABC 仅 `load/process/unload`（backend_api.py:224-257），无批量/提交/等待接口位 | **有（引擎层正式）**：`BatchRunner.__init__` 直持 `ctx._handle`（vulkan_ops.py:1614），batch_begin→录制→commit→wait（2571-2599） | **高**：40+ 处直接 `from runtime.vulkan_ops import BatchRunner`（M2 §2.4/§2.5）；后端级 ABC 无等价位 → 换 OpenCL 必须重写 vits/hubert/rmvpe 核心 GPU 分支，只动注册表不可能 | P-BE-002（runner 级单一 `_committed` 锁死多批次 numpy，153-158）/ R-BE-002（按批维护 committed）；P-BE-003（slice_batch 偏移未接线，160-165）/ R-BE-003（补接线或显式 NotImplementedError） |
| **输出池复用** | **无**：ABC 无池化接口/参数；`Profile.ctx` 为后端私有 dict（backend_api.py:104-105, 116）不承诺互通 | **有（引擎层正式）**：`_out_registry/_out_pool`，每尺寸 96/总 1024/4GB 预算、GE 桶 2.5（vulkan_ops.py:152-181, 336-506），`RVC_OUT_NO_POOL` 可关（168） | **中**：池参数/桶语义为 vulkan 专属常量；CL 轨需自实现或共享"池化策略参数"契约；错误配置影响性能基线（P-BE-007 注释矛盾） | 关联 P-BE-007（env 注释三处口径不一，188-193）/ R-BE-007（统一默认复用开）；P-BE-008（覆写契约无强制，195-200）/ R-BE-008（分配即填零）；P-BE-017（临时 wav 每段 I/O，258-263）/ R-BE-017（内存直传） |
| **GPU 常驻权重** | **无**：ABC 无常驻/持久权重接口位 | **部分（引擎层有，抽象层无）**：`vulkan_weights.py` `GPUWeights`（55-88），`enabled` 硬绑 `get_backend()=="vulkan"`（45）；models/pipeline 直调 `persistent_upload`（vits.py:1640, pipeline.py:336-338） | **高**：`enabled` 按后端**名**绑定 → OpenCL 后端名不同时常驻权重整体失效（M2 §2.5 第 4 条）；ABC 无权重生命周期接口位（register/free_all） | 关联 P-BE-010（register/free_all 与推理线程无互斥，209-214）/ R-BE-010（加 RLock）；P-BE-011（f16 能力探测缺失，216-221）/ R-BE-011（能力探测位） |
| **async 提交** | **无**：`process` 为同步阻塞语义（backend_api.py:239-253）；ABC 无句柄/回调/超时位 | **无（引擎层亦同步）**：`commit()` 同步等 fence、无超时；录制期独占模块级全局批次锁（vulkan_ops.py:124, 1631-1643, 2571-2599） | **高**：实时链路（SegmentBuffer 2s 段）需要非阻塞提交/回调；换后端若无 async 契约，实时 GUI 只能同步阻塞，多请求并发下 GPU hang 全线卡死 | P-BE-012（批次锁无超时，223-228）/ R-BE-012（fence 超时 + 录制减锁）；P-BE-017（实时段临时 wav I/O，258-263） |

**横切项（非四类，VK-06 必做/复核）**：
- **P-BE-005 静默回退**（174-179, 高）/ R-BE-005：`backend.py:109-136` `_probe()` 强制名失败 `return "numpy"`、`:152-168` `get_backend()` 仅 stderr——违反 P0 硬约束。单轨侧已做**接口侧声明**（Backend 类 docstring + capabilities 可观测位），**实现（抛异常 / `RVC_BACKEND_STRICT=1`）属冻结后 VK-06 主任务**。
- **P-ENTRY-010**（api.py:198 `_get_backend(model_path, sid)` 缓存键不含 sid）：入口侧问题，本稿登记不改。
- **P-BE-011 f16 探测**（216-221）：能力探测位已在 `capabilities()` 预留（键 `f16`），探测实现留冻结后。

## 3. 接口扩展建议（R5 v0.2 建议稿）

> 每项均**待双轨评审冻结（未决项 1）**；"对接点"为本仓库现有实现（文件:行号），评审通过后按 05 §4
> 变更流程动代码。

### 建议 1：`load` 返回"后端上下文/句柄对象"（现返回 dict 模型信息）
- **建议**：`Backend.load` 返回值由"模型信息 dict"规范化为"后端上下文句柄"（可含能力快照、状态、句柄），
  或新增独立位 `load_ctx()` 返回句柄；前端只持句柄，不碰后端内部状态（对齐 05 §3.2 ③"缓冲池/上下文归后端自管"）。
- **对接点**：`backend_api.py:224-237`（load 抽象方法签名）；`backend_vulkan.py:60-95`（现返回 `vc.get_vc` 的
  info dict：success/path/n_spk/…，`backend_vulkan.py:95` `return info`）。
- **影响面**：签名变更涉及双轨（CL 轨 T-3 按同签名实现）；后端级调用方（api.py/cli.py/realtime_gui.py 的
  `RVC_BACKEND_API=1` 分支）；建议兼容层（保留 `info` 于句柄属性）避免破坏现调用方。

### 建议 2：`process` 支持 batch 语义（多段一次性推理）
- **建议**：新增 `process_batch(segments) -> list[(sr, int16)]` 批量位；单段 `process` 为 batch=1 的退化。
  批量 committed 状态契约（P-BE-002）与 slice_batch 偏移语义（P-BE-003）**在接口 docstring 中明示**，
  实现细节冻结后定。默认逐段串行（零行为变更），Vulkan 适配器冻结后可接线 BatchRunner 录制式批量。
- **对接点**：`backend_api.py:303-318`（本稿已落默认退化实现）；`vulkan_ops.py:1614`（BatchRunner.__init__）、
  `:1646-1652`（`_ensure_begin` 批次状态）、`:2571-2599`（commit）。
- **影响面**：实时链路 SegmentBuffer（backend_api.py:428-498）可一次提交多段；vits/hubert/rmvpe 批量路径
  属冻结后迁移（40+ 处 import 风险面，M2 §2.4）。

### 建议 3：池化策略参数位
- **建议**：`Profile` 增加"池化策略"可空参数位（池开关/尺寸上限/GE 桶比例/字节预算），与 profile schema
  共同资产同轨（05 §3.4）；或按"划分策略是数据不是代码"（§3.3）下沉到 `ctx` 预留键 + `capabilities()["pool"]`
  声明现状。跨轨不承诺互通，仅接口位对齐。
- **对接点**：`backend_api.py:88-132`（Profile dataclass）、`:273-301`（capabilities 池位）；
  `vulkan_ops.py:152-181`（池参数）、`:168`（`RVC_OUT_NO_POOL`）。
- **影响面**：仅性能基线/内存预算，无正确性语义；`Profile` 加字段须关键词构造（现 `profile_vulkan/with_ctx`
  已全关键词，风险低，仍建议评审期定字段名）。

### 建议 4：async 回调位 + fence 等待超时契约
- **建议**：新增 `process_async(segment, callback=None)` 位，默认同步退化（本稿已落）；真异步要求回调在
  后端内部线程/事件循环触发，不承诺线程安全；**fence 等待超时（如 30s）与可读报错**作为契约项（P-BE-012），
  录制期与引擎交互期分锁作为实现项。
- **对接点**：`backend_api.py:320-336`（本稿已落默认退化实现）；`vulkan_ops.py:124, 1631-1643`（全局批次锁）、
  `:2571-2599`（commit 等 fence）；`runtime/pipeline.py:241`（并行提交点）。
- **影响面**：实时 GUI 非阻塞化（R9 延迟预算前置位）；多线程并发推理的锁粒度调整需全量回归（R-BE-012 自认中风险）。

### 建议 5：错误不静默降级原则 + `capabilities()` 能力探测位
- **建议**：将"后端失败必须抛异常、**不静默降级**"从模块 docstring 提升为契约条文（05 §3.1 已含，本稿重申
  并在 ABC docstring/接口位落位）；新增 `capabilities() -> dict` 能力自报位（batch/pool/persistent/async/f16 +
  reason），作为 P-BE-005 可观测性（`GET /backends` 的 reason 数据源，M7 §7.5 缺口 1/3）与 P-BE-011 f16 探测位。
- **对接点**：`backend_api.py:273-301`（本稿已落）、`backend_vulkan.py:193-217`（Vulkan 现状自报，pool/persistent=True）；
  `runtime/backend.py:109-136, 152-168`（P-BE-005 实现点，冻结后改）；`vulkan_weights.py:45`（enabled 名绑定，常驻位）。
- **影响面**：接口层零风险（默认全 False + reason）；探测实现（backend.py `_probe` 抛异常 / `RVC_BACKEND_STRICT`）
  属 VK-06 主任务，破坏性变更须同步 backend.py/cli.py/api.py 调用方（R-BE-005 自认）。

## 4. 本次最小接口位补齐记录（已改，零行为变更）

| 文件:行号 | 改动 | 风险 |
|---|---|---|
| `runtime/backend_api.py:204-209` | Backend 类 docstring 增加"四类能力接口位 + 不静默降级"声明 | 无（纯文档） |
| `runtime/backend_api.py:273-301` | 新增 `capabilities() -> dict`（默认全 False + reason；能力探测位，关联 P-BE-005/P-BE-011） | 无（默认实现，非 abstractmethod） |
| `runtime/backend_api.py:303-318` | 新增 `process_batch(segments)`（默认逐段调 process，行为等价串行；批量位，关联 P-BE-002/003） | 无（默认实现） |
| `runtime/backend_api.py:320-336` | 新增 `process_async(segment, callback)`（默认同步退化 + 回调；async 位，关联 P-BE-012） | 无（默认实现） |
| `runtime/backend_vulkan.py:193-217` | `VulkanBackend.capabilities()` 覆盖：pool/persistent=True 引擎层现状自报，batch/async/f16=False（纯只读声明，不改 vulkan_ops 语义） | 无（只读声明） |

原则：**全部默认退化实现（非 abstractmethod）**，现有子类（VCBackendBase→VulkanBackend/NumpyBackend）无需
改动即可通过；`RVC_BACKEND_API=1` 才启用（开关默认关，backend_api.py:74, 77-80）；未调用新方法时行为与
改前逐位一致。

## 5. 单轨侧完成度判定（对照 03 §95 验收标准）

| 03 §95 验收标准 | 单轨侧判定 |
|---|---|
| "Vulkan 适配器覆盖 BatchRunner/池化/常驻/async 四类能力的**抽象位**（接口层有对应声明，不要求立即迁移 40+ 处 import）" | **完成**：ABC 四类能力接口位全部落位（§4）+ VulkanBackend 能力自报（backend_vulkan.py:193-217）；40+ 处 import 迁移按标准不要求 |
| "05 契约 §3.6 未决项 1（R5 草案评审冻结）关闭或登记评审进行中" | **登记评审进行中**：本稿为评审输入物，未决项 1 **保持开放**（红线） |
| "P-BE-005 关闭（不再静默回退 / STRICT 生效）" | **未做（接口侧声明已完成）**：实现（backend.py `_probe` 抛异常 / `RVC_BACKEND_STRICT=1`）属冻结后 VK-06 主任务；单轨侧已落 capabilities 可观测位 + 不静默降级 docstring |
| "P-BE-002 关闭（批次级 committed 状态单测）" | **未做（接口位已留）**：process_batch 批量位 + committed 契约 docstring；实现/单测属冻结后 |
| "P-BE-004 关闭（close 后算子入口抛明确错误）" | **未做**：属 vulkan_ops 侧守卫（R-BE-004），红线"不改 vulkan_ops 现有语义"排除本次；登记 VK-06 主任务 |
| "UI 切换最小实现（GET /backends）或登记 R8 范围" | **未做**：登记 VK-06 主任务/整合期 R8（M7 §7.5 缺口 5/6）；capabilities() 已为其提供 reason/能力数据源 |

**总体判定**：单轨侧完成度 = **接口层声明 100%（验收标准第 1、2 条的接口侧）**；实现层（P-BE-005/002/003/004/
012/017 关闭、UI 切换、Vulkan 适配器接线）**0%**，全部依赖未决项 1 冻结后执行——符合本任务"契约冻结留给双轨
评审"的边界。

## 6. 留给双轨评审的事项（未决项 1 内容候选）

1. `load` 返回句柄/上下文的签名规范（建议 1）——CL 轨 T-3 按同签名实现。
2. `process_batch` 批量语义 + 批次 committed 状态契约（P-BE-002 接口侧）+ slice_batch 处置（P-BE-003：
   补接线或显式 NotImplementedError）。
3. `capabilities()` 键名/互通位冻结（batch/pool/persistent/async/f16/reason）；`GET /backends` 数据源约定。
4. 池化策略参数位形态（Profile 字段 vs ctx 预留键 vs capabilities 声明，建议 3）。
5. async 契约（回调线程模型、fence 超时值、录制期减锁）——R9 实时链路前置。
6. 错误不静默降级实现节奏：`RVC_BACKEND_STRICT=1` 默认值（R-BE-005 建议默认开启 vs auto 语义保留回退）。
7. P-ENTRY-010（api.py:198 缓存键不含 sid）与 P-BE-011（f16 探测）的归属/优先级。

## 7. 来源

- `docs/规划/03-VK轨任务分解.md` §87-97（VK-06 任务块：任务描述/代码依据/可能的问题/验收标准/前置依赖）
- `docs/规划/05-双轨协同与接口契约.md` §3.1（Backend ABC 契约）、§3.6（未决项 1：R5 评审冻结）、§4（变更流程）
- `docs/风险/01-问题清单.md` 第 2 章（P-BE-002~017）、`docs/风险/02-解决方案清单.md` 第 2 章（R-BE-002~017）
- `_diag/analysis/M2-后端.md` §2.5（两层抽象现状、40+ 处直接 import、vulkan_ops 专属硬点）
- 实际读取：`runtime/backend_api.py`（改后 498 行）、`runtime/backend_vulkan.py`（改后 217 行）、
  `runtime/backend_numpy.py`（31 行）、`runtime/backend.py`（grep：_probe 109 / get_backend 152）、
  `runtime/api.py`（grep：_get_backend 198）
