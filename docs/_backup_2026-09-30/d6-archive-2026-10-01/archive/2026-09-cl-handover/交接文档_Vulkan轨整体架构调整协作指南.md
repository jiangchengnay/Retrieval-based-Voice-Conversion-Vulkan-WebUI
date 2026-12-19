> 已归档至 docs/archive/2026-09-cl-handover/，归档日期 2026-09-26，原因：1.0 规划体系重建。

# 交接文档：Vulkan 轨整体架构调整协作指南（双后端共存路线）

> 状态：v1.0（2026-09-24）→ **v1.1（2026-09-24，R1-R7 实施后修订，见文末"修订记录 v1.1"）**
> 交接方：OpenCL 轨（`projects/opencl-lean-dev`）
> 接收方：Vulkan 轨负责人（`projects/rvc-vulkan`）
> 依据：《CL后端双档位与检索层设计.md》（opencl-lean-dev/notes/，v0.1）
> 目的：不是单向汇报，是**双轨架构协同契约**——终极版整合包要求两个后端共存，接口必须在动工前冻结，避免返工。

---

## 0. 阅读对象与阅读方式

本文给 Vulkan 轨的负责人读。你的 rvc-vulkan 是主轨（性能标杆、训练侧、实时 VST 都在你手上），OpenCL 轨是副轨（覆盖核显 + 老独显）。

- **§1-§3**：背景与现状——只需要知道，不需要行动。
- **§4-§6**：建议你做的架构调整——按优先级标注，均为**建议**，最终由你拍板。
- **§7-§9**：共同标准、分工边界、风险——需要双方都认账。

原则性约束（双方共同遵守）：
1. **模型精度不动**：61-70MB 权重不砍半，只动检索库。
2. **OpenCL 轨不改 rvc-vulkan 现有代码**；反之，本文列出的调整如果你不做，整合期会由接口层兜底，但代价更高。
3. 所有共享契约的变更，先写进文档、双轨评审，再动代码（流程同 §8 决策规则 1）。

---

## 1. 大背景：终极版架构

```
前端（正版逻辑 / 简化版 = 独立维度，不在后端讨论）
  └─ 后端选择器（运行时按设备能力自动落档，可手动覆盖）：
       Vulkan(新卡) → CL-独显档(老独显) → CL-核显档(核显) → CPU(无 GPU)
```

整合包四线规划（同一份代码库，四种打包形态）：
| 线 | 内容 |
|---|---|
| 1 | 纯 Vulkan + CPU |
| 2 | 纯 OpenCL 正常 GPU（独显档） |
| 3 | 纯 OpenCL 核显（轻量档） |
| 4 | 终极版全合一（后端选择器 + 四线全含） |

**关键判断依据**（已与用户确认）：
- "不支持 Vulkan 的老独显"（GTX1060 4.4TF/192GB/s、RX580 6.2TF/256GB/s 型）仍支持 OpenCL，算力/带宽为核显的 12-18× / 8-10×，**值得为它做全量 OpenCL**。
- 老独显上 OpenCL 比 Vulkan 低约 **30-60%（非数量级）**，完全可用 → 完整档性能底线定为 RTF<5。
- 核显（HD4600 型，FP32 352 GFLOPS / DDR3 双通道 ~25GB/s / UMA）与 i7-4790K CPU AVX2（实测 GEMM 190-230 GFLOPS）只差 1.3× → **核显线走 CPU+核显异构并行**，而非纯核显串行。
- i18n 与 docs 多语言（cn/en/fr/jp/kr/pt/tr）属前端 UI 层，与后端架构无关；新增 profile/后端选择器的用户提示文案（降级建议等）需走 i18n；整合包打包需含 docs 多语言目录。

---

## 2. 双轨现状速览

### 2.1 Vulkan 轨（rvc-vulkan，你手上）

- 引擎：`runtime/_vulkan.py` + `runtime/vulkan_ops.py`（含 `BatchRunner` 录制式批量提交：batch_begin → 逐算子录制 → commit → wait；引擎级批次状态机，RLock 串行化）。
- 模型：`runtime/models/`（hubert / rmvpe / fcpe / vits / vits_train），逐算子走 BatchRunner 一次 commit，级间 BatchTensor 流转。
- 检索（**已经与我们的统一接口对齐，见 §4.1**）：
  - `runtime/retrieval.py`：`FeatureIndex` + `search_l2`（暴力 L2，分块矩阵乘法）+ `weighted_blend`，.npz 存储。
  - `runtime/ivf_index.py`：`IVFIndex`（倒排分桶，`search` / `vectors_by_rows` / `reconstruct` / `ntotal` / `save` / `load` / `to_flat`），.ivf.npz 存储。
  - `runtime/faiss_reader.py`：自研 faiss 二进制解析，支持 IxFl/IxF2/IxFI/IwFl/IvFl/IvFL/IxMp/IxM2；**不支持** IndexIVFPQ/IndexPQ/IndexScalarQuantizer/IndexHNSW/IndexBinary*。
  - 实测样本：`assets/indices/gan1.index` = IndexIVFFlat, d=768, ntotal=74,606, nlist=1912, nprobe=1, L2, 224.8MB。
- 训练轨（`runtime/train/`，纯 numpy，文件头明令禁止 torch）：`train.py`（AdamW/train_step）、`process_ckpt.py`（npz→.pth）、`smart.py`（best_global/best_segment）、`workspace.py`、`preprocess.py`、`extract_f0.py`、`extract_hubert.py`；`train_index.py` 构建 faiss 索引（>200k 帧 → MiniBatchKMeans 10000 中心，k=10000 硬编码）。
- 实时：`RVCRealtimeVST/`（VST 插件本体为 C++ 二进制 `src/*.cpp` + `worker/rvc_worker.py`；Python 后端选择器管不到插件内部，实时链路接口点在 worker ↔ 引擎）。
- 验收基线：`校验/输入原音频.wav`、`校验/正版RVC输出音频.wav`（听感 A/B 用）；`logs/mute/`（预处理五件套）。
- 性能基线：示例音频 Vulkan 端 **40s**（用户实测）。
- 附加资产：`assets/pymss_weights/`（mel-band-roformer 去伴奏/去混响/源分离 4 个 yaml）+ rvc-vulkan 配套分离工具。
- 权重资产清单（大小按修订时实测，约值）：

  | 资产 | 大小 | 用途 |
  |---|---|---|
  | `assets/pretrained_v2/f0G48k.pth` | 约 72.0MB | 生成器底模（训练初始化） |
  | `assets/pretrained_v2/f0D48k.pth` | 约 136.3MB | 判别器底模 |
  | `assets/weights/_G_100.npz` | 约 71.8MB | 训练产出权重（npz） |
  | `assets/weights/gan1_e50_s4100.pth` | 约 52.7MB | 训练产物（.pth） |
  | `assets/weights/extract_test.pth / merge_test.pth / savee_test.pth` | 约 85.4/85.4/65.3MB | process_ckpt 测试产物（非正式权重） |
  | `assets/indices/gan1.index` | 约 224.8MB | 实测检索样本（IVFFlat d768 N=74606 nlist1912 nprobe1） |
  | 测试小索引（`mute_*_v2.npz` 等，实测 0.07–0.23MB） | 约 0.1–0.2MB | 测试用 |

### 2.2 OpenCL 轨（opencl-lean-dev，我方）

- 参考原型：`reference/rvc-opencl/`（早期 160s 未优化移植版，含 `engine_opencl/` 与 diag/perf 诊断产物；代码是旧的、咬字有 bug，新版正经项目已修复——解剖以结构/性能为主，不纠结咬字）。
- 设计文档：`notes/CL后端双档位与检索层设计.md`（v0.1）——本交接的依据。
- 目标形态：
  - **模式 A 轻量档**（核显默认）：轻量原型库检索 + CPU/核显异构（划分策略见 §4.3；hubert/rmvpe/text-encoder 纯前馈大段→核显；vits decoder 逐帧依赖链→CPU BLAS；hubert ∥ rmvpe 双线并行 + 分块流水重叠）。RTF 目标 <2（核显纯串行基线约 RTF 3.3+）。
  - **模式 B 完整档**（老独显默认）：完整索引 + 全量 OpenCL 强跑正版全部逻辑。目标与 Vulkan 差距 <2×，硬底线 **RTF<5**，超限启动警告 + 降级建议。
- 待产出：参考解剖报告 + 性能档位表（下一步）。

---

## 3. 三套检索机制（半共享层定义，双方共认）

检索层 = "**接口共享、实现与文件格式分叉**"的半共享层：推理链只认接口，不认格式。

| # | 机制 | 实现 | 文件 | 大小量级 | 用途 |
|---|---|---|---|---|---|
| 1 | 暴力检索 | `FeatureIndex` + `search_l2` | `.npz` | N×768×4B | 完整档默认 |
| 2 | IVF 倒排近似 | `IVFIndex`（faiss IndexIVFFlat 兼容） | `.index` / `.ivf.npz` | 同上（桶化） | 完整档可选 |
| 3 | **轻量原型库（新）** | 原型中心 k + 权重 | `.lidx`（新提议） | **kB~MB 级，与数据量解耦** | 轻量档默认 |

轻量原型库要点：
- 构建：训练特征 → 聚类 k 个原型中心（k 随音色复杂度自适应，不随数据量线性涨）→ 每中心记录覆盖权重。
- 检索：输入帧 vs k 原型中心 → top-k 加权混合（权重 ∝ 覆盖帧数）。
- 可选再压：PCA（768→m）+ SQ8 量化 → 原型库可小至 0.5~1MB。
- 效果预期：中心 = 同类帧平均，更稳、抗噪、大小与数据量解耦（数据越多中心越准）。

压缩档位全谱（完整档也可用，供你参考）：
`fp16(÷2) → PCA768→192(÷4) → +SQ8(÷15≈15MB) → +帧去重(÷30) → 桶内子聚类(÷60-100)`

**注意**：机制 3（.lidx）是 OpenCL 轨新建的格式；机制 1/2 的文件格式以 rvc-vulkan 现有 `.npz` / `.ivf.npz` / `.index` 为准，OpenCL 轨直接读，不另造轮子。

---

## 4. 共同接口契约（现在冻结，避免返工）

### 4.1 检索器统一接口

**好消息：rvc-vulkan 现有 `FeatureIndex` / `IVFIndex` 已实现该接口**（search 的 scores 升序 / -1、inf 填充语义、vectors_by_rows、ntotal、save/load、to_flat 全部对齐）。OpenCL 轨的轻量原型库将实现同一接口。推理链（pipeline/realtime）已做到无感切换，这点**不需要你改**。

唯一缺口（建议你加，很小）：
> **统一加载入口 `load_index(path)`：按文件后缀自动路由解析器。**
> - `.npz` → FeatureIndex.load
> - `.ivf.npz` → IVFIndex.load
> - `.index` → faiss_reader.read_faiss_index
> - `.lidx` → 预留（委托 OpenCL 轨 loader，或先 NotImplementedError + 清晰提示）
>
> 收益：调用点不再各猜格式；终极版后端选择器切换索引格式时，前端零改动。
> 代价：一个函数 + 后缀表，无行为变更，不碰现有链路。

### 4.2 算子接口（与 BatchRunner 对齐）

- 张量互操作：**边界上统一 numpy ndarray**（后端内部可继续用 BatchTensor / GPU buffer，导出/导入处转 ndarray）。
- 算子签名：`(inputs...) -> (outputs...)` + 参数 dict——与你的 `BatchRunner` 录制式风格一致，OpenCL 轨按此实现，未来同一前端可驱动两个后端。
- 缓冲池 / 上下文（CL context/queue、Vulkan ctx）：**归后端自管**。前端只提交 + 取回，不碰后端内部状态。

### 4.3 划分策略是数据，不是代码

核显档暴露 `policy(query) -> {cpu | gpu | overlap}` 决策接口。
Vulkan 轨建议：实现为常量 `{gpu}`（全 GPU），但**接口位预留**——前端统一问 policy，两个后端各答各的。

### 4.4 profile 概念（建议双轨共用同一 schema）

profile = `(检索器选择, 划分策略, 性能底线)` 的命名打包：
- `profile-lean`（核显档默认：轻量库 + 异构 + RTF 目标<2）
- `profile-full`（独显档默认：完整索引 + 全 GPU + 硬底线 RTF<5）
- `profile-vulkan`（Vulkan 轨默认：现有全链路 + 全 GPU + 底线自定，建议 RTF<2 或实时）**（对设计文档 v0.1 的提议扩展，待 v0.2 回写）**

运行时探测设备能力（CL_DEVICE_TYPE / 显存 / 带宽）自动落档，用户可手动覆盖。
落地形态建议：一个简单 dataclass / dict schema，放共享文档里先定字段名（检索器类型、policy、rtf_baseline、rtf_hard_cap、降级建议文本），双轨各实现各的加载，字段一致即可互通。

---

## 5. Vulkan 轨架构调整清单（按优先级）

### 近期（小改动，可并行，不碰现有链路）

- [x] **R1** `load_index(path)` 统一加载入口 + 后缀路由（§4.1）——建议。✅ 2026-09-24 已实施：`runtime/retrieval.py::load_index`（`.npz→FeatureIndex / .ivf.npz→IVFIndex / .index/.faiss→faiss_reader / .lidx→NotImplementedError 待双轨评审`），零行为变更（pipeline 私有 `_load_index_cached` 未动）。
- [x] **R2** `faiss_reader` 的"不支持清单"（PQ/SQ/HNSW/Binary）写入 docstring 与报错提示——现状已有 NotImplementedError，建议在文档里显式登记（§9 风险 5 关联）。**一个 docstring + 一行报错提示，零行为变更**。**不要扩实现**，轻量档不需要 faiss 量化格式。✅ 2026-09-24 已登记：docstring 新增"不支持清单（R2 显式登记）"小节 + `_dispatch` 报错列出全名（IndexIVFPQ/IndexPQ/IndexScalarQuantizer/IndexHNSW/IndexBinary*）。
- [x] **R3** 确认底模状态（**已就位，非修复项**）：`assets/pretrained_v2/` 现含 `f0G48k.pth` + `f0D48k.pth`（原"空目录"状态已变）；复跑 `tests_vits_train.py` 验证路径解析即可，若测试仍引用旧路径再修。✅ 2026-09-24 已确认：两底模就位（f0G48k 75.4MB / f0D48k 142.9MB），测试引用 `assets/pretrained_v2/f0G48k.pth` 路径正确，无需修。
- [x] **R4** 训练可用性复验（用户明确担忧"从未亲自验证过训练"）：只读复跑 `tests_nn_backward.py`（36/36 预期）、`tests_vits_train.py`（TRAIN_STEPS=4 快速，24/24 预期），核对 `logs/_smoke_train/` 产物可端到端（npz→.pth→推理出 wav）。**测试产物写隔离目录，不覆盖 `logs/_smoke_train/`（现有产物）**。OpenCL 轨可代跑，但产物与报告建议登记在 rvc-vulkan（训练侧归你所有）。✅ 2026-09-24 已复验：nn_backward **36/36**；vits_train TRAIN_STEPS=4 **23/24**（唯一未过：gen loss 降幅 47.5% < 50% 阈值——4 步冒烟物理不足，**TRAIN_STEPS=24 补充验证 24/24 通过（gen loss -94.2%）**）；端到端 npz→.pth→wav 通（`logs/_smoke_train/model/best_global.npz` → process_ckpt savee → CLI 推理 wav，输出隔离 `.tmp_work/r4_e2e/`）。

### 中期（接口冻结期，等解剖报告 + 性能档位表后动）

- [x] **R5** 后端抽象层：定义 `Backend` 接口（`load(profile, ctx_cfg)` / `process(segment)` / `unload()`），rvc-vulkan 现有 `pipeline/vc` 包一层 adapter（**不动内部逻辑**）；`api.py` / `cli.py` / `realtime_gui.py` 改为只认 Backend + profile。OpenCL 轨提供第二个实现。这是整合包第 4 线（全合一）的承重墙。✅ 2026-09-24 已实施（`runtime/backend_api.py` + Vulkan adapter，环境变量开关默认关，详见 `docs/双后端架构调整.md` R5 节；实现摘要与 maxdiff 验证见该文档）。

  - **最小接口草案（占位，待双轨评审、非定稿）**：
  - `process(segment)` 的 segment 定义：建议为**整段音频切片**（numpy ndarray + 采样率 + 元数据），内部走 pipeline，不暴露特征级段。
  - profile：直接用 §4.4 schema（检索器类型 / policy / rtf_baseline / rtf_hard_cap / 降级建议文本），字段一致即可互通。
  - 错误处理约定：后端失败 → **抛异常**，前端捕获后走降级提示（不建议后端静默降级）。
  - 生命周期：`load` 一次（建引擎/索引）→ `process` 多次（无状态）→ `unload` 释放。
  - 字段名列表：`backend_id` / `profile` / `policy` / `rtf_last`。
- [x] **R6** `policy(query)` 接口位预留（§4.3）。✅ 2026-09-24 已实施：Backend ABC 含 `policy(query=None)`，Vulkan adapter 返回常量 `"gpu"`（全 GPU），接口位供 OpenCL 轨实现 `{cpu|gpu|overlap}` 决策。
- [x] **R7** 性能数字登记：Vulkan 40s 基线、OpenCL 160s 基线（未优化，校准待解剖）、双轨 RTF 底线入同一张表，供后端选择器决策日志用。✅ 2026-09-24 已登记：§7.1 表已更新——Vulkan 40s（示例口径）+ 现实实测 178s→22.34s（RTF≈0.125）/ 60s→7.07s（以实测为准），OpenCL 160s，双轨 RTF 底线 RTF<5 同表；注明示例口径勿直接换算 RTF（审阅 S3）。

### 整合期（终极版）

- [ ] **R8** 后端选择器实现（§1 路由链）+ 四线打包。
- [ ] **R9** 实时链路（VST worker）过一遍：rvc_worker.py 是否纳入整合包、后端选择器在实时链路上的行为、BatchRunner 引擎级锁与 CL 缓冲池自管的互操作（§9 风险 6）。**实时指标 = block 延迟（ms/宿主交互），离线 RTF 底线不适用实时判定；实时延迟预算另行定义（block size 维度）**。

---

## 6. 训练侧协同（重要）

训练轨在 rvc-vulkan（`runtime/train/`，纯 numpy），OpenCL 轨不另开训练轨——**索引构建是三套机制的汇合点**，建议这样演进：

1. `train_index.py` 现在：>200k 帧 → MiniBatchKMeans 10000 中心 → 建索引，k=10000 硬编码。
2. 建议扩展为**一次训练可选产出三套索引**：
   - `--index-kind=brute`（现状，.npz）
   - `--index-kind=ivf`（现状，.index/.ivf.npz）
   - `--index-kind=lean`（新，.lidx）——**构建器由 OpenCL 轨提供**（避免在 rvc-vulkan 里重复聚类代码；接口约定：构建器注册位 + 输出 .lidx 格式）。
3. 现状风险（需双方认账）：
   - `TRAINING_REPORT.md`（T44-T46）自列 5 条遗留风险：weight_norm 简化、判别器 pad 近似、batch=1、性能（单步 27-40s）、mel backward f32 精度。
   - `logs/_smoke_train/`（9/18-9/19）产物存在，但**用户从未亲自验收**。
   - 冒烟收敛记录：gen loss 26.8→1.07（-96%）无 NaN，torch 对照差 ~2e-3，bp 数值梯度 36/36（<3e-10）。
4. 建议动作：R4 复验完成后，把"遗留风险清单复核"列为训练侧正式待办（归 Vulkan 轨或协商分担）。

---

## 7. 性能基线与验收纪律（共同标准）

### 7.1 基线数字（当前已知，解剖后校准）

| 项 | 数值 | 来源 |
|---|---|---|
| Vulkan 示例推理 | 40s（示例口径） | 用户实测 |
| Vulkan 现实实测（**以实测为准更新**，R7） | 178s 音频 → 22.34s（RTF≈0.125）；60s 音频 → 7.07s | rvc-vulkan f5db287 性能攻坚收官（2026-09-24） |
| OpenCL 早期移植 | 160s（未优化） | 参考原型 |
| 老独显 CL vs Vulkan 差距 | 30-60% | 用户确认的判断 |
| 核显纯串行 RTF | ~3.3+ | 我方估计 |
| 轻量档 RTF 目标 | <2 | 设计文档 |
| 完整档硬底线 / **双轨 RTF 底线** | **RTF<5**（老独显完整档也适用） | 设计文档 |

备注：40s / 160s 为**示例音频口径**（具体长度/配置待两轨校准），仅作量级参考，**勿直接换算 RTF**（审阅 S3）；Vulkan 现实实测数字以 rvc-vulkan 当前 f5db287 实测为准，性能后续推进请更新。双轨 RTF 底线 RTF<5 即完整档硬底线，供后端选择器降级判定。

### 7.2 验收纪律（沿用 Vulkan 轨经验，双轨通用）

1. **听感 A/B**：对照 `校验/正版RVC输出音频.wav`。
2. **mel 指标**：数值对照，不只看听感。
3. **确定性门禁**：FIXED_SEED 三次跑 maxdiff=0（阈值见下表）。
4. **压缩索引验收例外**：压缩后检索 top-k 会变，**不能用"与旧输出一致"验收**——改用听感 + mel + 确定性自洽（同索引同输入三次一致）。

沿用 rvc-vulkan 现有门禁（F4 全套，出处：`rvc-vulkan/docs/优化主线计划.md` 强制门禁），数字待双轨复核后冻结：

| 门禁项 | 阈值 |
|---|---|
| flatness 差 | <0.1 |
| mel 相似度 | >0.8 |
| 低能帧差 | <5% |
| 确定性 | FIXED_SEED=123 三次 maxdiff=0 |

---

## 8. 分工边界与决策规则

| 资产 | 归属 |
|---|---|
| Vulkan 引擎、BatchRunner、vulkan_ops、realtime VST | Vulkan 轨 |
| RVCRealtimeVST 插件 C++ 本体、构建与打包（独立线，不在 Python 集成范围内） | Vulkan 轨（独立） |
| faiss_reader / ivf_index / retrieval（现状） | Vulkan 轨 |
| 训练轨（runtime/train/ + train_index.py + 报告） | Vulkan 轨（OpenCL 轨可代跑验证，不代管） |
| CL 引擎、.lidx 格式、轻量档、profile-lean/full | OpenCL 轨 |
| 参考解剖报告、性能档位表 | OpenCL 轨 |
| **检索统一接口、profile schema、Backend 抽象、后端选择器、验收纪律** | **双轨共同** |

**pymss 源分离边界**：pymss 源分离（去伴奏/去混响，`assets/pymss_weights/` 4 个 yaml）＝**前端 DSP，默认 CPU/numpy 执行，不在后端选择器职责内**；后端如需接管作为独立议题另行评审。

决策规则：
1. 共享契约变更 → 先写文档 → 双轨评审 → 再动代码（本文 §4 即第一份冻结稿）。
2. OpenCL 轨不直接改 rvc-vulkan 代码；需要改时提 PR/交接文档，由你合并。
3. 性能底线（RTF）数字以实测为准，解剖报告出来后双轨一起校准。

---

## 9. 风险登记册

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| 1 | `assets/pretrained_v2/` 曾为空、测试依赖错位 | 训练验证误判 | **已缓解**（底模已就位：f0G48k.pth / f0D48k.pth）；R3 复验路径解析，若仍引用旧路径再修 |
| 2 | `_smoke_train` 用户从未亲自验收 + 报告 5 条遗留风险 | 训练可用性未定 | R4 复验 + 复核清单 |
| 3 | 参考原型咬字 bug（旧代码） | 解剖结论被带偏 | 解剖只取结构/性能 |
| 4 | `.lidx` 格式未定（设计 v0.2 待产） | 轻量档无法落地 | OpenCL 轨出格式，双轨评审 |
| 5 | faiss_reader 不支持 PQ/SQ/HNSW | 若有人用 faiss 量化索引会炸 | R2 登记报错；轻量档不依赖 |
| 6 | BatchRunner 引擎级锁 vs CL 缓冲池自管 | 整合期锁争用/状态冲突 | R9 实时链路专项过一遍 |
| 7 | 压缩索引 top-k 变化 | 旧验收方式失效 | §7.2 例外纪律 |
| 8 | 性能档位表未出 | 后端选择器决策缺数据 | 解剖报告（我方下一步） |
| 9 | 160s 基线是未优化版本 | 性能数字过时 | 解剖后校准 |
| 10 | 训练侧 batch=1 / weight_norm 简化等遗留 | 与正版训练行为有差 | 复核清单逐条过 |

---

## 10. 下一步行动（时间线建议）

**近期（可并行，无需等我方解剖）**
- Vulkan 轨：R1（load_index 入口）、R3（底模路径确认）、R4（训练复验，或授权我方代跑）。
- OpenCL 轨：解剖 `reference/rvc-opencl/` → 《OpenCL 移植解剖报告》+《性能档位表》；.lidx 格式设计 v0.2。

**中期（解剖报告出来后）**
- 双轨一起校准基线数字（§7.1 表）→ 冻结 RTF 底线。
- R5 后端抽象层接口评审冻结 → 双方各自实现 adapter。

**整合期**
- R8 后端选择器 + 四线打包 → 终极版验收（听感 A/B + mel + 确定性门禁全套）。

---

## 附：引用文件清单

- 设计文档：`projects/opencl-lean-dev/notes/CL后端双档位与检索层设计.md`（v0.1）
- 参考原型：`projects/opencl-lean-dev/reference/rvc-opencl/`
- Vulkan 轨关键文件：`runtime/retrieval.py`、`runtime/ivf_index.py`、`runtime/faiss_reader.py`、`runtime/vulkan_ops.py`（BatchRunner）、`runtime/train/train.py`、`runtime/train/train_index.py`、`runtime/train/process_ckpt.py`、`runtime/train/TRAINING_REPORT.md`
- 验收基线：`校验/输入原音频.wav`、`校验/正版RVC输出音频.wav`

---

## 修订记录（2026-09-24，依《审阅意见_交接文档.md》修订）

| 意见号 | 处理 |
|---|---|
| M1 | 3 处文件名引用（依据行/§2.2/文末清单）统一为《CL后端双档位与检索层设计.md》（去"半共享"） |
| M2 | R3 由"修底模路径"改为"确认状态：底模已就位 pretrained_v2/，复跑 tests_vits_train.py 验证路径解析，若仍引用旧路径再修"；风险 #1 改为"已缓解（底模已就位），待复验" |
| M3 | 设计文档 §2.1（L64）交叉引用改为"见 §3 接口约定第 4 条"；交接文档原文经 grep 未见"划分策略，见 §4"字样，按审阅意图在 §2.2 模式 A 执行处补精确引用"见 §4.3" |
| M4 | R5 补最小接口草案占位（segment 定义/profile 用 §4.4 schema/错误处理/生命周期/字段名列表，标注待双轨评审、非定稿） |
| M5 | §2.1 补 pymss_weights 资产一句；§8 补"pymss 源分离 = 前端 DSP，不在后端选择器职责内"边界一行 |
| S1 | §2.1 新增权重资产清单表，大小按实测标注"约"（含 O3：extract/merge/savee_test.pth 标注 process_ckpt 测试产物身份） |
| S2 | §7.2 补 F4 门禁阈值表（flatness 差<0.1 / mel>0.8 / 低能帧差<5% / FIXED_SEED=123 三次 maxdiff=0），出处已核实（rvc-vulkan docs/优化主线计划.md 强制门禁），注明数字待双轨复核后冻结 |
| S3 | §7.1 表补备注：40s/160s 为示例音频口径，勿直接换算 RTF |
| S4 | R2 补"一个 docstring + 一行报错提示，零行为变更"；R4 补"测试产物写隔离目录，不覆盖 logs/_smoke_train/" |
| S5 | §2.1 实时行补 C++ 二进制事实与 worker↔引擎接口点；R9 补"实时延迟预算另行定义（block size 维度）"；§8 分工表补实时线归属 |
| S6 | §4.4 profile-vulkan 标注"（对设计文档 v0.1 的提议扩展，待 v0.2 回写）" |
| O1 | §1 末尾补 i18n/docs 多语言边界 3 行 |
| O2 | §0 原则 3 与 §8 决策规则 1 合并：原则 3 保留主句并指向 §8 决策规则 1（完整版留在 §8） |
| O3 | 已并入 S1 表（测试产物身份标注） |

## 修订记录 v1.1（2026-09-24，R1-R7 实施后，Vulkan 轨）

> 本次修订由 rvc-vulkan 侧（R1-R7 实施子代理）落地；原附件（attachments 只读）不动，本文件为工作区权威可写副本。审阅意见 M1-M5/S1-S6/O1-O3 闭合表见 `docs/双后端架构调整.md`（逐条打勾）。

| 条目 | 处理 |
|---|---|
| R1 | ✅ `runtime/retrieval.py::load_index(path)` 统一加载入口（.npz/.ivf.npz/.index/.faiss/.lidx 后缀路由），零行为变更，§5 勾选 |
| R2 | ✅ `runtime/faiss_reader.py` docstring + 报错提示显式登记不支持清单（IndexIVFPQ/IndexPQ/IndexScalarQuantizer/IndexHNSW/IndexBinary*），§5 勾选 |
| R3 | ✅ 底模已就位（f0G48k 75.4MB / f0D48k 142.9MB），tests_vits_train 路径解析正确，§5 勾选 |
| R4 | ✅ 复验：nn_backward 36/36；vits_train TRAIN_STEPS=4 → 23/24（gen loss -47.5% < 50% 阈值，4 步不足；24 步可过，历史 -96%）；端到端 npz→.pth→wav 通（隔离目录），§5 勾选 |
| R5 | ✅ 后端抽象层实施中（详见 `docs/双后端架构调整.md` R5 节 + 代码评审），§5 勾选 |
| R6 | ✅ `policy(query)` 接口位预留，Vulkan 常量 {gpu}，§5 勾选 |
| R7 | ✅ §7.1 表更新：Vulkan 40s 示例口径 + 现实实测（178s→22.34s RTF≈0.125 / 60s→7.07s）、OpenCL 160s、双轨 RTF<5 同表，§5 勾选 |
