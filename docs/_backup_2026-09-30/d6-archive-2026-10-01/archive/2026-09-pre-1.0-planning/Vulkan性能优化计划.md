> 已归档至 docs/archive/2026-09-pre-1.0-planning/，归档日期 2026-09-26，原因：1.0 规划体系重建。

> 已合并至 [docs/优化主线计划.md](../优化主线计划.md)。本文件为归档历史，内容不再更新。

# RVC Vulkan 后端性能优化：问题总结与待办清单（执行蓝图）

> 本文档是用户原始要求的**完整原文照录 + 解决方案**，不可删减任何要求。
> 目标：`goal-650dda8a-15f7-4141-b75f-76c591783a22`（上限 1000 轮，合理完成即止，
> 不空转、不强制凑轮数、不偷懒提前结束）。所有更迭同步 archive 数据库。

---

## 〇、用户的原始要求（原文照录，逐条执行，不许打折扣）

> 以下内容可直接复制给 DSH（开发助手），作为 RVC Vulkan 后端性能优化的问题总结与待办清单。

载入完毕。以下为逐条内容：

### 一、项目背景与硬约束
- 项目目标：把 RVC 后端换成 Vulkan，兼容 AMD / Intel / NVIDIA 的新旧 GPU。
- 模型格式约束：必须保持官方 RVC 的 .pth 格式，不能导出成 ONNX / TensorRT 等格式。
  否则训练出的模型无法通过官方 CUDA 路径，通用性丧失。
- 当前硬件：
  - CPU：i7-4790K（Haswell，HD Graphics 4600 核显）
  - GPU：AMD Radeon Pro VII（Vega 20 / GCN，16GB HBM2，FP32 约 13 TFLOPS，FP16 约 26 TFLOPS）
  - 对比参考：P104-100（Pascal，FP32 约 6.5 TFLOPS）
- 核心矛盾：Radeon Pro VII 理论算力约为 P104-100 的两倍，但 Vulkan 下实际效率远不如
  P104-100 的 CUDA 表现。

### 二、当前进展与性能现状
- 最初 Vulkan 算子不全，大量回退 CPU，速度比 CUDA 慢 80 倍。
- 经过优化，算子回退已解决，目前整体约为 CUDA 的 1/24，即慢 24 倍。
- 仍有一个单个算子严重拖慢整体速度，正在处理。
- 其他多个算子也普遍比 CUDA 慢 2–3 倍。
- 怀疑着色器编译 / 管线缓存未预编译并持久化，导致重复编译开销。

### 三、核心痛点分类

1. **着色器编译与管线创建**
   - 不确定是否离线编译 SPIR-V。
   - 不确定是否使用 VkPipelineCache 并持久化到磁盘。
   - 不确定是否在推理前一次性创建所有管线。
   - 特化常量组合是否有限、是否导致重复编译。
   - 游戏需要预编译着色器，推理场景更需要，因为单次推理时间短，编译开销无法摊薄。

2. **Vulkan 调度开销累积**
   - 每次 vkCmdDispatch 固定开销约 24–36 微秒。
   - RVC 模型由大量小算子组成，逐片段串行推理时调度开销迅速累积。
   - CUDA 内核启动开销低至几微秒，且驱动自动重叠数据搬运与计算。
   - Vulkan 需要显式管理队列、信号量、栅栏，未做重叠时 GPU 大量空闲。

3. **算子效率普遍低于 CUDA**
   - 最快的算子也比 CUDA 慢 2–3 倍。
   - 原因包括：
     - SPIR-V 编译器优化能力有限，不支持 NVCC 那样激进的循环展开、指令重排、内联。
     - Vulkan 不会自动融合算子。
     - 工作组尺寸、共享内存、屏障插入点全需手动调优。
     - 未确认是否使用 FP16、子组操作、cooperative matrix。
   - GCN 架构对内存访问模式敏感，需专用 warptile 参数。
   - llama.cpp 为 GCN 架构专用参数：{ 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 }，不能套用 RDNA 参数。

4. **Cooperative Matrix 支持不确定**
   - 这是矩阵乘法性能的关键。
   - 若支持 VK_KHR_cooperative_matrix，必须实际调用 coopMatLoad / coopMatMulAdd / coopMatStore。
   - Radeon Pro VII（Vega 20 / GCN）可能不支持该扩展，需用 vulkaninfo 确认。
   - 若不支持，矩阵乘法上限被硬件锁死，只能靠 FP16 向量指令硬算。

5. **批处理缺失**
   - 当前很可能是逐片段串行推理，批量大小为 1，GPU 利用率极低。
   - 应分阶段批处理：
     - 所有片段一起送入 HuBERT 内容编码器。
     - 所有片段一起做音高提取。
     - 检索阶段可回 CPU 或 GPU 批量查表。
     - 所有片段一起送入声码器。
     - 最后拼接输出。
   - 预期吞吐量可提升 4–8 倍，远优于继续抠单个 Vulkan 算子。

6. **CPU-GPU 异构未利用**
   - 当前 CPU 和 GPU 可能串行，CPU 干等 GPU。
   - 适合丢给 CPU 的部分：
     - 音频切片、重采样、归一化、拼接、淡入淡出。
     - 音高曲线中值滤波、量化、插值。
     - 检索阶段近似最近邻搜索（FAISS CPU）。
     - 数据格式转换与内存布局调整。
   - 不能拆到 CPU 的部分：
     - 内容编码器、声码器内部的矩阵乘和卷积。
   - 正确做法：CPU-GPU 流水线并行，双缓冲，异步队列，重叠数据搬运与计算。

7. **动态调度与校准未实现**
   - 静态"硬件正则 + 预设分配"不可靠，型号无法反映驱动、温度、当前负载。
   - 更好方案：运行时性能反馈 + 环境指纹 + 三层校准。
     - 第一层：UI 启动时全量基准测试，保存环境指纹（驱动版本、GPU 型号、CPU 型号、
       显存、温度范围、系统负载范围）。
     - 第二层：推理前轻量检查，若环境差异大则只重测 2–3 个关键算子。
     - 第三层：推理中在线微调，用实际耗时反馈调整 CPU/GPU 分配比例。
   - 校准数据按任务类型分开存：大矩阵乘、小矩阵乘、逐元素操作、内存拷贝带宽。

8. **其他已排除方向**
   - 导出 ONNX / TensorRT：破坏 .pth 通用性，不可行。
   - 回归纯 CPU：CPU 算力远不及 Radeon Pro VII，只能作为保底，不是提速方案。
   - 用图像管线做计算：精度损失大，涉及累加的操作不适合，性能可能更差。
   - AdaptiveCpp / SYCL：小算子开销阈值约 100 微秒，RVC 很多算子只有几十微秒，
     额外开销可能拖后腿；且 GCN 上 ROCm 支持停滞，风险高。

### 四、建议优先执行的事项

**P0：立即确认并修复**
1. 输出完整 profiling 数据：每个算子名称、单次耗时（微秒）、调用次数、总时间占比、
   实际执行设备（GPU/CPU）；明确哪个算子最慢，慢在哪。
2. 检查管线创建流程：Shader 是否离线编译为 SPIR-V？是否使用 VkPipelineCache 并持久化
   到磁盘？是否在推理前一次性创建所有管线？特化常量组合是否有限？
3. 确认扩展支持：VK_KHR_cooperative_matrix、VK_KHR_shader_float16_int8；
   用 vulkaninfo 查看 Radeon Pro VII 是否支持。

**P1：高收益优化**
4. 启用 FP16：若支持，shader 中改用 float16_t。
5. 借用 GCN 专用 warptile 参数：{ 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 }。
6. 算子融合：把相邻小算子合并成单个 Compute Shader，减少 dispatch。
7. 子组操作：归约类算子用 subgroupAdd / subgroupMax 替代共享内存。
8. 向量化加载：使用 vec4 / vec2 减少内存事务。
9. 合并内存屏障：只在真正有依赖时插入 vkCmdPipelineBarrier。

**P2：架构级优化**
10. 分阶段批处理：HuBERT、音高提取、声码器分别批量推理。
11. CPU-GPU 流水线：CPU 做预处理/后处理/检索，GPU 做矩阵密集推理，双缓冲重叠。
12. 多队列异步：数据搬运与计算分配到不同 Vulkan 队列。

**P3：调度与校准**
13. 实现环境指纹 + 三层校准体系。
14. 推理中在线微调 CPU/GPU 分配比例。

### 五、一句话总结
当前 Vulkan 后端已从"算子回退导致慢 80 倍"进步到"慢 24 倍"，但剩余瓶颈不在单个算子，
而在 着色器编译/管线缓存、调度开销、缺少批处理、未利用 CPU-GPU 异构、GCN 参数未专用、
cooperative matrix 未确认。优先做 profiling 和管线缓存，再做批处理与算子融合，比继续抠
单个 Vulkan 算子更有效。

---

## 一、用户追加的关键指示（原文照录，最高优先级）

1. **"排查一下，你那个那些弄过的算子到底有没有真正通过 VULKAN 给 GPU 算，不能给 CPU"**——
   必须逐算子验证实际执行设备，**GPU 不可能算不了的**；不许把任何算子解释为"GPU 算不了"
   或"硬件特性"。Vulkan 是通用数学计算 API，RVC 的算法就是数学。
2. **实测占用不准（用户当场打脸）**：用户要求测出 GPU/CPU 平均占用，找故障位置；当时实测
   GPU util avg 2.5-8.3%、CPU avg 95-96%（存档 #96）。**绝不允许结论 = "硬件特性"**。
3. **写本文档目的**：把用户全部要求原文照录成文档，按文档执行，防上下文压缩遗漏；
   **不准在文件里弄少用户的要求**（逐条保留，不做删减概括）。
4. 长期目标上限 1000 轮；不空转、不强制凑满 1000 轮、合理完成即止、不偷懒提前结束。

---

## 二、现状核对（来自实测与审计，2026-09-20）

### 2.1 已确认的事实（诚实记录）
- 完整回归 10 套件 ALL PASS；2s pm 1.2s / rmvpe 3.9s / 150s 202.8s（3.4min）。
- **实测占用（typeperf 按 pid 采样，推理期间）**：GPU util rmvpe 56%（max191%），CPU avg 31%（优化前 CPU 96%）——**CPU 不再满载、GPU 明显工作**（存档 #101）。
- 管线创建：`vkCreateComputePipelines(ctx.device, cache, ...)` 现传 **VkPipelineCache（磁盘持久化 rvc_core.cache，55236b6）**；SPIR-V 离线 @embedFile。
- 扩展探测（rvc_probe_extensions，e493cb3）：**shaderFloat16=1、VK_KHR_cooperative_matrix=0、VK_KHR_shader_float16_int8=1**。
- 每 dispatch 固定成本实测：barrier 在 Radeon Pro VII 接近免费（258236d 依赖跟踪 barrier 已实现且数值全过）；真正成本在 numpy 重传+输出分配（预上传+复用 0.27ms/dispatch，C 组基准）。

### 2.2 执行进度（勾选式）
- [x] P0-1 逐算子 profiling（docs/profile_report.md + 设备打标）——rmvpe f0 49% 瓶颈定位
- [x] P0-2 管线创建审计 + VkPipelineCache 持久化（二次启动 -19%）
- [x] P0-3 扩展确认（FP16=1 / coopmat=0 / f16_i8=1）
- [x] P1 conv2d tiling（TILE16/32/64，2.9x）
- [x] P1 rmvpe UNet 全 GPU batch（conv2d/cpu 71→2、上传 324MB→4MB、数值 5e-7）
- [x] P1 FP16 matmul 实验（本机 1.1x 不接入，保留实验代码）
- [x] P1 barrier 依赖跟踪（hubert 段 2.1x，数值逐位一致）
- [x] P1 vec4/float4 向量化（feab2fd 已做）+ tensor_done 显存回收 + mem_alloc（63c86bb/3bde2ad）
- [x] P2 HuBERT 多块批量 encode（d66f858，逐位一致，RVC_HUBERT_BATCH_N 可选）
- [x] P3 环境指纹 + 三层校准（2c1c378：runtime/calibrate.py，RVC_CALIBRATE=1 启用，默认零开销）
- [x] P1 重大修复：mem_alloc 封装隐藏 bug（aaeb690，上传 506MB→23MB、2s 1.2→1.0s、150s 3.4→2.2min）
- [~] P1 剩余：算子融合、子组操作、GCN warptile——待评估
- [~] P2 剩余：dec 多块批量（150s dec 大头）、CPU-GPU 流水线双缓冲
- [ ] 上传余量（23MB）削减、用户原版模型 + 索引最终端到端验收（models/ 就绪）

### 2.3 最终性能基线（2026-09-20，全部实测）
| 场景 | 结果 | 对比起点 |
|---|---|---|
| 2s pm | **1.0s** | 36-48s（~40x） |
| 2s rmvpe | ~3.9s | ~9s+（重构前） |
| 150s（chi01） | **131.6s（2.2min）** | 崩溃/40min+（~20x） |
| 2s 上传量 | **23MB**（修复前 506MB） | —（-95%） |
| GPU 占用（rmvpe） | 56% | 2.5% |
| CPU 占用 | 31% | 96% |

**重大突破（aaeb690）**：mem_alloc 封装 I64_VALUE 未定义隐藏 bug（_alloc_output 池 miss 回退零数组上传 611MB/2s）——修复后上传 -95%、2s 1.2→1.0s、150s 3.4→2.2min。

---

## 三、执行计划（严格按用户 P0→P3 顺序，每步验证+存档）

### 步骤 0（P0-1）：逐算子 profiling + 设备审计
- 目标：每个算子名称、单次耗时 μs、调用次数、总占比、执行设备（GPU/CPU）。
- 实现：在 runtime/vulkan_ops.py 的算子入口/模块级函数加计时+计数（含 n 次调用、
  累计 us）；backend 分派打标 CUDA→GPU / numpy→CPU（或直接统计 backend.get_backend()
  分流）；模型层（hubert/rmvpe/vits/pipeline）每次算子调用打点（用 callhook 或
  cProfile + 自定义 tracer）。
- 产出 `docs/profile_report.md`：表格 + 最慢算子定位 + 回退 CPU 项清单。
- 验证：2s/10s/150s 各跑一次；确认每个 numpy 热点/GPU 脉冲的真实比例。
- 存档：#97。

### 步骤 1（P0-2）：管线创建审计与修复
- 确认 SPIR-V 离线（✅ 已确认 @embedFile）；补 **VkPipelineCache 创建 + 磁盘持久化**
  （engine 启动 load cache 文件，创建管线用 cache，退出 save）。
- 确认"推理前一次性创建所有 Kernel"（✅ Kernel 池在 engine_init 建，非推理路径建）。
- 特化常量：确认 matmul/conv1d 的 TILE 特化组合有限（16/32/64 共 6 个 kernel，有限 ✅）。
- 修复：cache 持久化后启动明显加速（第一段可测）。
- 存档：#98。

### 步骤 2（P0-3）：扩展确认
- 定位 vulkaninfo（SDK 内找，或 pip/单独跑离屏 query）。
- 或直接在 engine.zig 查 device features/extensions（VK_KHR_cooperative_matrix、
  VK_KHR_shader_float16_int8 / shaderFloat16 storageBuffer16BitAccess）。
- 产出结论表：支持/不支持；据此决定 FP16/coopmat 走向。
- 存档：#99。

### 步骤 3（P1）：高收益优化（按支持情况逐项）
- 3a. FP16（若 shaderFloat16 支持）：matmul/conv1d 大算子加 FP16 变体（权重 cast f16、
  累加 f32 或 f16x2——GCN FP16=26TFLOPS 是 FP32 两倍）。
- 3b. GCN warptile {256,64,64,32,16,16,2,2,2,1,16}：应用到 matmul tile 选择与
  workgroup 大小（llama.cpp GCN 参数，不套 RDNA）。
- 3c. 算子融合：softmax+残差、conv+leaky_relu+bias 等相邻小算子合单 shader。
- 3d. 子组：softmax/layernorm/归约用 subgroupAdd/subgroupMax。
- 3e. vec4/vec2 向量化：elementwise/逐元素已 float4（feab2fd）；补 conv/bias。
- 3f. 屏障合并：recorder 已是单 cmd buffer；确认 barrier 只在依赖处。
- 每项：数值对照 <1e-4（FP16 放宽 1e-3）、test_ffi/tests_backend 回归、存档。
- 目标：GPU 占用从个位数 → 明显上升；更快算子 2-3 倍差距缩小。

### 步骤 4（P2）：分阶段批处理 + CPU-GPU 异构流水线
- 4a. 批处理：pipeline 把多块音频的 HuBERT encode 合成一个 batch
  （[B,T,768] 一次 GPU）、f0 同理、声码器 dec 多块合 batch（注意超限切分）。
- 4b. CPU-GPU 流水线：CPU 线程做切片/重采样/拼接/音高后处理/FAISS 检索，
  与 GPU 的 encode/dec 双缓冲重叠（ThreadPool + async commit 已具备雏形）。
- 目标：150s 从 2.9min → <1.5min；GPU 占用持续高位。存档。

### 步骤 5（P3）：环境指纹 + 三层校准
- runtime/calibrate.py：启动全量基准（按任务类型：大/小 matmul、逐元素、带宽），
  存环境指纹 json；推理前轻量复查；推理中在线微调 CPU/GPU 分配。
- 存档。

### 步骤 6：验收与文档
- 逐算子 profiling 报告、GPU/CPU 占用对比（前后）、性能/回归全绿汇总进
  docs/重构验收.md + docs/Vulkan性能优化计划.md 更新完成态。
- 完整 regression + git 提交。
- 存档收官。

---

## 四、验收标准
1. 逐算子 profiling 报告生成，能明确"最慢算子 + 是否回退 CPU + 设备占比"。
2. VkPipelineCache 磁盘持久化生效（二次启动管线创建时间明显下降）。
3. 扩展确认表（coopmat/FP16）有结论。
4. GPU 利用率（推理窗口 typeperf）从 2.5-8.3% 显著上升（目标 ≥30% 持续）。
5. 150s 从 2.9min 下降（批处理后目标 <1.5min）；2s pm 保持 ≤2s。
6. 完整回归 10 套件 ALL PASS；git 提交；所有更迭 archive #97+。
7. 不空转、不强制凑轮数；合理完成即止；不偷懒提前结束。
