# RVC-Vulkan Zig 引擎能力全景盘点（T0 阶段权威输入）

> 引擎根目录：`E:\valkyr-api-python\projects\rvc-vulkan\engine\`
> 信息来源：`src/ffi.zig`(1590 行)、`src/engine.zig`(2832 行)、`src/recorder.zig`(513 行)、`src/buffer.zig`(451 行)、`src/pipeline.zig`(193 行)、`src/vk.zig`(262 行)、`src/main.zig`、`build.zig`(278 行)、`shaders/*.comp`(36 个)、`zig-out/bin` 产物、`runtime/_vulkan.py`、`runtime/vulkan_ops.py`、`runtime/vulkan_weights.py`、`engine/test_ffi.py`。
> 全部结论带 `文件:行号`。

---

## A. 算子清单表

### A.0 引擎生命周期 / 基础设施导出（ffi.zig，54 个 pub export fn，全部返回 i32，0=ok / -1=err）

| FFI 入口 | 行号 | 说明 |
|---|---|---|
| `rvc_engine_create` | ffi.zig:49 | 返回堆指针转 i64 句柄（或 -1）；`g_engine` 全局单例供 `rvc_device_name`（ffi.zig:1273） |
| `rvc_engine_destroy` | ffi.zig:62 | 销毁句柄 |
| `rvc_device_name` | ffi.zig:1273 | 查询实际 GPU 设备名（写缓冲） |
| `rvc_last_error` | ffi.zig:1296 | 线程安全全局错误缓冲（错误名） |
| `rvc_ts_stats` / `rvc_ts_reset` | ffi.zig:1310 / 1322 | 时间戳统计（recorder TS_PER_FRAME=2，recorder.zig:64） |
| `rvc_probe_extensions` | ffi.zig:1562 | 探测输出 `shaderFloat16={d},VK_KHR_cooperative_matrix={d},VK_KHR_shader_float16_int8={d}`（ffi.zig:1562-1589） |

所有 FFI 调用经 `Engine.mutex` 串行化（ffi.zig:1-7 头注释、ffi.zig:942 等每函数 lock/unlock）。

### A.1 内存操作（全部单发，非 batch）

| FFI 入口 | 行号 | 说明 |
|---|---|---|
| `rvc_mem_upload` | ffi.zig:75 | f32 原始数据上传，返回 buf id |
| `rvc_mem_upload_to` | ffi.zig:91 | 上传到既有 buffer（覆盖写池化，engine.zig:748-757） |
| `rvc_mem_upload_to_batch` | ffi.zig:106 | sizes+datas+ids 批量上传（单次 submit，buffer.zig:318 stagingUploadBatch） |
| `rvc_mem_alloc` | ffi.zig:139 | 分配 device_only buffer，走 J25 子分配器（engine.zig:786-812） |
| `rvc_mem_upload_bytes` | ffi.zig:154 | 原始字节上传（半精度 f16 用，engine.zig:975 memUploadBytes） |
| `rvc_mem_fill_zero` | ffi.zig:169 | vkCmdFillBuffer 清零（buffer.zig:402 gpuFill） |
| `rvc_mem_download` | ffi.zig:182 | GPU→host 回读 |
| `rvc_mem_download_batch` | ffi.zig:198 | 批量回读（buffer.zig:362 stagingDownloadBatch） |
| `rvc_mem_free` | ffi.zig:221 | 释放（子分配则归还 free list，engine.zig:1008） |

### A.2 单发计算算子（FFI 直接调用，不进 batch；f32 全精度，除 matmul_f16）

| 算子 | FFI 入口(行号) | 引擎实现(行号) | 数据类型 | 反向变体 |
|---|---|---|---|---|
| 矩阵乘 | `rvc_matmul`(232) | engine.zig:1027 matmul，tile 16/32/64 选 kern_matmul16/32/64（engine.zig:385-387） | f32 | 无（反向由 Python 组装） |
| 矩阵乘(F16) | `rvc_matmul_f16`(245) | engine.zig:1057 matmulF16，A/B 半字节校验×2、C f32、shader f32 累加 | A/B f16、C f32 | 无 |
| 逐元素 add | `rvc_add`(257) | engine.zig:1110，grid ceilDiv(n,256) | f32 | 无 |
| 逐元素 mul | `rvc_mul`(269) | engine.zig:1114 | f32 | 无 |
| ReLU | `rvc_relu`(281) | engine.zig:1118 | f32 | 无 |
| 1D 卷积 | `rvc_conv1d`(293) | engine.zig:1155，tile 16/32/64 | f32 | 反向见 conv1d_groups_bwd（3-mode，batch op 24/25/26） |
| 1D 转置卷积 | `rvc_conv_t1d`(335) | engine.zig:1223 convTranspose1d，tile + naive | f32 | 无 |
| 2D 卷积 | `rvc_conv2d`(377) | engine.zig:1395，tile 16/32/64 | f32 | 无 |
| 2D 转置卷积 | `rvc_conv_t2d`(427) | engine.zig:1304 convTranspose2d，tile，无 bias（b 恒 0 位模式） | f32 | 无（build.zig:44-46 注释：RVC_CONV_T2D_TILE=0 回退 Python numpy） |
| 插零上采样 | `rvc_insert_zeros_2x`(482) | engine.zig:1497，stride-2 插零（P15b） | f32 | 无 |
| Embedding 查表 | `rvc_embed`(502) | engine.zig:1472，ids + table + out（ids=int32 原始字节） | f32 | 无 |
| 就地 add | `rvc_add_inplace`(521) | engine.zig:1123 | f32 | 无 |
| 就地 mul | `rvc_mul_inplace`(533) | engine.zig:1128 | f32 | 无 |
| LeakyReLU | `rvc_leaky_relu`(548) | engine.zig:1134，slope 传 i64=f32 位模式 | f32 | 反向见 leaky_bwd（batch op 22） |
| 拷贝 | `rvc_copy`(562) | engine.zig:1148 | f32 | 无 |
| LayerNorm | `rvc_layernorm`(574) | engine.zig:1519，eps:f64 | f32 | 无 |
| Softmax | `rvc_softmax`(603) | engine.zig:1538，rows×cols | f32 | 无 |
| RMSNorm | `rvc_rmsnorm`(615) | engine.zig:1554，eps:f64 | f32 | 无 |
| GRU（单发） | `rvc_gru`(1530) | engine.zig:2702，grid z=2 双向并行（T18） | f32 | 无 |

### A.3 batch op code 全集（`rvc_batch_add`，ffi.zig:919；op 布局注释 ffi.zig:890-918、实现 975-1206）

共 **26 个 op code**，一次 commit 后全部算子经统一描述符/命令缓冲提交：

| op | 算子 | 参数语义（行号） | 反向 |
|---|---|---|---|
| 1 | matmul | a,b,c；p0=M p1=K p2=N（ffi.zig:890） | 无 |
| 2 | conv1d | a=x b=w c=bias(0=无)；p0..p9=B,C_in,L,C_out,K,stride,pad_l,pad_r,dil,out（ffi.zig:891-892） | 无（bwd 见 op24-26） |
| 3 | add_inplace | a,b；p0=n（ffi.zig:893） | 无 |
| 4 | mul_inplace | a,b；p0=n（ffi.zig:894） | 无 |
| 5 | conv_t1d | a=x b=w c=bias；p0..p9=B,C_in,L,C_out,K,stride,pad,opad,dil,out（ffi.zig:895-897） | 无 |
| 6 | leaky_relu | a 就地；p0=n p1=slope 位模式（ffi.zig:898） | leaky_bwd op22 |
| 7 | copy | a=dst b=src；p0=n（ffi.zig:899） | 无 |
| 8 | softmax | a=x c=out；p0=rows p1=cols（ffi.zig:900） | 无 |
| 9 | layer_norm | a=x b=γ c=β；p0=rows p1=cols p2=eps 位模式 p9=out（ffi.zig:901-902） | 无 |
| 10 | gelu | a 就地(erf)；p0=n（ffi.zig:903） | 无 |
| 11 | bias_add | a b=bias c=out；p0=n p1=cols（ffi.zig:904） | 无 |
| 12 | attn_qk | a=q b=k c=out；p0=H p1=T p2=D p3=C；out[H,T,T]（ffi.zig:905-906） | 无 |
| 13 | attn_sv | a=attnW b=v c=out；p0=H p1=T p2=D p3=C；out[T,C]（ffi.zig:907-908） | 无 |
| 14 | relu | a 就地；p0=n（ffi.zig:909） | 无 |
| 15 | group_norm | a=x b=γ c=β；p0=G p1=Cpg p2=S p3=eps 位模式 p9=out（ffi.zig:910-911） | 无 |
| 16 | banded_attn_qk | a=q b=k c=used；p0=H p1=T p2=D p3=C p9=out；相对位置折入（ffi.zig:912-914） | 无 |
| 17 | banded_attn_sv | a=attnW b=v c=used；p0=H p1=T p2=D p3=C p9=out（ffi.zig:915-916） | 无 |
| 18 | gating | a=x_in b=g 段 c=out；p0=n p1=lg p2=h p3=off（ffi.zig:1171-1177） | 无 |
| 19 | transpose_tensor | a=src c=out；p0=C p1=P p2=scale 位模式；out[P,C]=src[C,P]*scale（ffi.zig:1179-1185，tiled 16×16 T16） | 无 |
| 20 | transpose_b | a=src c=out；p0=B p1=C p2=P；src[B,C,P]→out[C,B*P]（ffi.zig:1187-1192，**backward gw 的 go_r**） | 训练辅助 |
| 21 | reduce_rows | a=src c=out；p0=M p1=N；out[m]=Σ_n src[m,n]（ffi.zig:1194-1198） | 训练辅助 |
| 22 | leaky_bwd | a=go b=x c=out；p0=n p1=slope_bits（ffi.zig:1200-1205，engine.zig:2664 kern_leaky_bwd） | **反向** |
| 23 | conv1d_groups | 分组卷积（DiscriminatorS naive）（ffi.zig:975 附近，engine.zig:1727 kern_conv1d_groups） | 无 |
| 24 | conv1d_groups_bwd_gx | 反向 mode0=gx（engine.zig:1787，12 u32 push，dilation J24） | **反向** |
| 25 | conv1d_groups_bwd_gw | 反向 mode1=gw | **反向** |
| 26 | conv1d_groups_bwd_gb | 反向 mode2=gb | **反向** |

### A.4 专用 batch 入口（非 op code，独立 FFI，录进 batch）

| FFI 入口 | 行号 | 引擎实现(行号) | 说明 |
|---|---|---|---|
| `rvc_batch_add_conv2d` | ffi.zig:1332 | engine.zig:1916 | batch 内 conv2d（tile） |
| `rvc_batch_add_conv_t2d` | ffi.zig:1382 | engine.zig:2063 | batch 内 conv_t2d |
| `rvc_batch_add_im2col_1d` | ffi.zig:1440 | engine.zig:2147 | GPU im2col 1D（阶段E C3，conv1d 组装） |
| `rvc_batch_add_im2col_2d` | ffi.zig:1477 | engine.zig:2186 | GPU im2col 2D（阶段E C3v2，conv2d 组装） |
| `rvc_batch_add_gru` | ffi.zig:1513 | engine.zig:2685 | batch 内 GRU |
| `rvc_batch_add_gru_sync` | ffi.zig:1547 | engine.zig:2721 | 诊断：纯 barrier 循环（步间同步成本） |
| `rvc_batch_add_conv_t1d_seg` | ffi.zig:635 | engine.zig:2223（batchAddConvT1dView）+ 分段视图 | 含 vx/vw/vb/vo 子视图偏移（T1.1 分段） |
| `rvc_batch_add_conv1d_seg` | ffi.zig:702 | engine.zig:1852（batchAddConv1dView） | lo_off/l_out_full 分段 |
| `rvc_batch_add_copy_seg` | ffi.zig:752 | engine.zig:2351 batchAddCopyView | 子视图拷贝 |
| `rvc_batch_add_add_seg` | ffi.zig:778 | engine.zig:2365 batchAddAddInplaceView | 子视图 add_inplace |
| `rvc_batch_add_mul_seg` | ffi.zig:804 | engine.zig:2379 batchAddMulInplaceView | 子视图 mul_inplace |
| `rvc_batch_add_leaky_seg` | ffi.zig:831 | engine.zig:2394 batchAddLeakyReluView | 子视图 leaky |
| `rvc_batch_add_gelu_seg` | ffi.zig:857 | engine.zig:2461 batchAddGeluView | 子视图 gelu |

### A.5 shader 资产对照（shaders/ 36 个 .comp，编译清单 build.zig:41-76,56-76）

- **模板多实例**：`elementwise.comp` -DRVC_OP=1|2|3 → add/mul/relu（build.zig:53-55）；`matmul.comp` / `matmul_f16.comp` / `conv1d.comp` / `conv_t1d.comp` / `conv_t2d.comp` / `conv2d.comp` -DRVC_TILE=16|32|64（build.zig:41-52）。
- 编译为 SPV 并 @embedFile（build.zig:132-182，4 字节对齐）的共 **49 个**：matmul×3、matmul_f16×3、conv1d×3、conv_t1d×3+naive、conv_t2d×3、conv2d×3、conv1d_groups、conv1d_groups_bwd、add/mul/relu、embed、insert_zeros_2x、im2col_1d、im2col_2d、add_inplace、mul_inplace、leaky_relu、copy、layernorm、softmax、rmsnorm、gelu、bias_add、attn_qk、attn_sv、banded_attn_qk、banded_attn_sv、gn、gating、transpose、transpose_b、reduce_rows、leaky_bwd、gru、gru_sync。
- **未编译**：`gru_naive.comp`（目录存在但不在 build.zig 清单）；`elementwise.comp` 仅模板（不产 elementwise.spv）。
- 引擎侧 31 个 kernel 字段（engine.zig:385-433），create() 中全部初始化（engine.zig:467-634）。

---

## B. Batch 机制详解

### B.1 结构：无独立 "BatchRunner" 类型，= Recorder（recorder.zig）+ Engine.batch_ops 列表

- **BatchEntry**（engine.zig:219-234）：`kern / bufs[4] / nbufs / write_idx / push / gx / gy / gz / view_offs[4]`——每条 op 记录 kernel、至多 4 个描述符绑定、push 常量字节、网格尺寸、子视图偏移。
- **Recorder**（recorder.zig）：`frames[cur]`（Frame: cmd/fence/pool/index/in_flight，recorder.zig:49-58）、`n_dispatched / max_sets / max_descriptors / descriptors_used / writes_pending / reads_tracked / log_barriers / n_barriers`（recorder.zig:76-92）。实际初始化参数：`Recorder.init(&ctx, 8192, 32768)`（**engine.zig:570**）——注意 recorder.zig:44 注释引用旧值 "max_sets (384) dispatches x 4 bindings = 1536" 是历史参考，当前上限以 engine.zig:570 的 8192 为准。
- **依赖追踪 P1-9**：无 global barrier；按"真写→真读"边插 barrier（recorder.zig:20-30,41-47,501），`MAX_TRACKED=2048`（recorder.zig:47），`MAX_INFLIGHT=4`（recorder.zig:41）。dispatch 时每个 dispatch 分配新 descriptor set（recorder.zig:310-320 dispatch、327 dispatchView）。
- batch 生命周期：`batchBegin`（engine.zig:1583，clearRetainingCapacity）→ `batchAppend*`（engine.zig:1587-1600，view 版 1600）→ `batchCommit`（engine.zig:2733）/`batchCommitAsync`（2750）/`batchWait`（2780 waitAll）/`batchDiscard`（2785）。

### B.2 上限

- **bindings ≤ 4**：`batchAppendView` 在 bufs.len > 4 时报 `TooManyBindings`（engine.zig:1611）。
- **batch 内 op 数 ≤ 8192**：`batch_ops.items.len >= rec.max_sets` 报 `DescriptorPoolExhausted`（engine.zig:1617-1618；recorder.zig:348 同源检查 `n_dispatched >= max_sets`）。
- **descriptors 预算**：`descriptors_used + buffers.len > max_descriptors(32768)` 报耗尽（recorder.zig:350）。
- **单帧异步深度**：MAX_INFLIGHT=4 帧轮转（recorder.zig:41,491-500）。
- Push constants ≤ 80 字节（20 u32）：BatchPush union 最大成员 ConvT2dPush（engine.zig:184-213），recorder 只拷贝 kern.push_bytes（matmul=16, elem=4, conv1d=40, conv_t1d=56, conv2d=56, conv_t2d=80，engine.zig:184-213）。

### B.3 异步真假

- **commit_async 是真异步**：`batchCommitInternal`（engine.zig:2754-2775）wait 分支走 `endAndSubmit`（同步 wait），async 分支走 `endAndSubmitAsync`（recorder.zig:475-512：submit 后 cur=(cur+1)%MAX_INFLIGHT、f.in_flight=true，不等待；`batchWait`→`rec.waitAll`（recorder.zig:268）收割）。begin() 隐式等待即将复用的帧。
- **但全局仍串行**：所有 FFI 调用持 `Engine.mutex`（ffi.zig:7 头注释、ffi.zig:942），一次 commit = 1 command buffer + 1 fence（engine.zig:2754-2775）。异步的意义是 CPU 录制完提交后 GPU 排队执行、帧间重叠隐藏提交延迟，**不是多线程并行**。

---

## C. 内存管理

- **两种 buffer 模式**（buffer.zig Mode enum，静态/device-only）：static（DEVICE_LOCAL + staging 上传，buffer.zig:32 initStatic）；device_only（gpuFill 清零，buffer.zig:46 initDeviceOnly）。均有 TRANSFER_SRC|DST（buffer.zig:8-9）。
- **J25 子分配器（引擎侧）**：`sub_chunks / sub_free / sub_total`（engine.zig:452-454；SubChunk/SubBlock 模块级 engine.zig:380-381）。注释：训练输出 buffer 高频 mem_alloc，每次 vkAllocateMemory ~0.8ms 是大头 → 大块内切块复用、空闲列表按 (chunk,offset) 排序、相邻合并（engine.zig:447-451）。`memAlloc`（engine.zig:786-812）→ subAlloc（838-962）→ `initDeviceOnlySub`（buffer.zig:72，对齐后归还缝隙到 free list）；`memFree` 子分配则归还 free list（engine.zig:1008）。
- **常驻 staging**：`staging_up`（HOST_VISIBLE|HOST_COHERENT TRANSFER_SRC）与 `staging_dn`（HOST_VISIBLE|HOST_CACHED TRANSFER_DST）（vk.zig:50-76）；常驻 `one_shot_cmd`/`one_shot_fence`（vk.zig:65-72；buffer.zig:416-450 submitOneShot：reset→begin→record→end→resetFences→QueueSubmit(1)→waitForFences maxInt）。
- **批量传输（训练优化）**：`stagingUploadBatch`（buffer.zig:318，UploadItem 396：合并每步数百次小上传为每批一次 submit，省 ~1ms 固定开销）；`stagingDownloadBatch`（buffer.zig:362，DownloadItem 352：批量 readback + 一次 map 逐段 memcpy）。`memUploadTo` 覆盖写池化（engine.zig:748-757）。`gpuFill`（buffer.zig:402）。
- **共享零 buffer**：`bias_zero`（engine.zig:444），conv1d b==0 时绑定（shader 不读 has_bias=0）。
- **VkPipelineCache 磁盘持久化** → `rvc_core.cache`（engine.zig:2801-2832）。
- **引擎侧无 "wpers" 之类设备常驻权重机制**（grep AdamW/optimizer/权重持久化 0 命中）。权重常驻在 **Python 侧**：
  - `runtime/vulkan_weights.py`：`GPUWeights._weights` 单例，`register(key,arr)` → `vulkan_ops.get_context().persistent_upload(arr)`（vulkan_weights.py:55-67）；`get(key)` 返回 `PersistentBuffer | None`，释放后自动回退普通路径（vulkan_weights.py:69-78）；`free_all()`（80-88）；numpy 后端全部 no-op（vulkan_weights.py:9-11,60-61）。
  - `runtime/vulkan_ops.py`：`PersistentBuffer`（vulkan_ops.py:246）、`persistent_upload`（vulkan_ops.py:812，f32 校验 `_as_f32`）、`VulkanContext`（vulkan_ops.py:393，一个进程一个实例）持有 engine 句柄 + `_out_registry/_out_pool/_out_pool_bytes` 输出 buffer 池与 `_in_pool/_in_pool_n` 输入池（vulkan_ops.py:411-425，`_OUT_POOL_MAX_BYTES` 字节预算防显存累积；`clear_pool` 472 文件级清池）。
- **DLL 加载方式（Python 侧）**：`runtime/_vulkan.py` 模块级单例，查找顺序：环境变量 `RVC_CORE_DLL` → 项目根 `engine/zig-out/bin/rvc_core.dll` → cwd（_vulkan.py:105-116）；`ctypes.CDLL` 加载 + 全部函数签名声明（_vulkan.py:127-144,148-269）；找不到**不炸**，`has_dll=False` + `dll_load_error` 可读原因，调用方回退 numpy（_vulkan.py:69-70,274-284）；`get_dll()`（294）、`engine_create()`（319-325，失败抛带 `last_error()`）、`device_name()` 无引擎时临时创建查询后销毁（334-354）。`engine/test_ffi.py`（1291 行）同款 ctypes 自测：`RVC_CORE_DLL` 或 `zig-out/bin/rvc_core.dll`（test_ffi.py:17-19），覆盖 create/device_name、对齐与非对齐 matmul、add/mul/relu 与 numpy parity、use-after-free 错误路径（test_ffi.py:1-7）。

---

## D. 训练线索

- **已有反向算子（zig 侧）**：
  - `conv1d_groups_bwd`（3-mode：mode0=gx / mode1=gw / mode2=gb，engine.zig:1787 batchAddConv1dGroupsBwdMode，12 u32 push，dilation J24；shader `conv1d_groups_bwd.comp` 6418B；batch op 24/25/26）。
  - `leaky_bwd`（engine.zig:2664，shader `leaky_bwd.comp` 755B；batch op 22）。
  - 训练辅助算子：`transpose_b`（op20，注释明言 "backward gw 的 go_r"，ffi.zig:1189）、`reduce_rows`（op21，T-H7 row-sum）、`im2col_1d/2d`（阶段E C3 组装）、`insert_zeros_2x`（P15b 插零上采样）、`conv_t2d`（转置卷积，build.zig:44-46 注释：无 naive 变体、RVC_CONV_T2D_TILE=0 回退 Python numpy）。
- **训练路径注释证据**：engine.zig:447-451（训练输出 buffer 高频 mem_alloc）；buffer.zig:315-317（训练每步数百次小上传 BR 链）；buffer.zig:358-361（训练每步数百次 readback）。
- **zig 侧无优化器/梯度累加/权重持久化**（grep AdamW/optimizer/wpers 无命中）→ 优化器与训练循环在 Python/numpy 侧（`runtime/nn_backward.py` 32188B、`runtime/train/` 目录）。
- GRU：`gru.comp`（grid z=2 双向并行，T18，engine.zig:432 kern_gru）；`gru_sync.comp` 为纯 barrier 循环诊断 kernel（engine.zig:433）。
- F16 探测实验目录：`_fp16bench\`（probe1-3.comp、builtin_dump*.txt）→ `rvc_probe_extensions` 探测能力（ffi.zig:1562-1589）。

---

## E. 构建方式

- **产物**：`zig build`（默认）→ `zig-out\bin\rvc_core.dll`（1,871,872 B，2026/9/28 19:37:20）+ rvc_core.pdb（2,490,368 B）；zig-out-dev 下有旧版 lib/rvc_core.lib。命令示例：`zig build -Doptimize=ReleaseFast`（test_ffi.py:27 提示；_vulkan.py:140 同样提示）。
- **build.zig**（278 行）：`addSharedLibrary rvc_core`（build.zig:214-219），root `src/main.zig`（仅 `@import("ffi.zig")` 使导出入链），匿名模块 `shaders` 注入 @embedFile 的 SPV（build.zig:220-222）；Windows 链接 `vulkan-1` + libc（build.zig:223-231）。
- **shader 编译**：`compileShaderD`（build.zig:247-264）：`glslc --target-env=vulkan1.3 <opt> -I shaders -D<def> -MD -MF<dep> -o<spv>`；glslc 定位：`VULKAN_SDK/Bin/glslc.exe` 优先，否则 PATH `glslc`（build.zig:267-278）；`-O0` 仅 Debug，其余 `-O`（build.zig:12-15,252）。
- **Vulkan SDK 解析**：VULKAN_SDK 环境变量，否则候选 `C:\VulkanSDK` 及其版本子目录（build.zig:184-211）。
- **测试**：`zig build test` → 外部命令 `python test_ffi.py`（build.zig:236-240）。
- **运行时开关**：validation layer 仅 Debug/ReleaseSafe 开启（vk.zig:43-46）；`RVC_VK_VERBOSE` 环境变量（vk.zig）；`rvc_core.cache` 管线缓存磁盘持久化（engine.zig:2801-2832）。

---

## F. F16 支持

- **唯一 f16 算子：matmul_f16**，3 个 tile 变体：`kern_matmul_f16_16/32/64`（engine.zig:388-390；create 初始化 engine.zig:473-478），`rvc_matmul_f16`（ffi.zig:245；engine.zig:1057-1078）：A/B 半精度字节校验 ×2（engine.zig:1057-1058），C 为 f32、shader f32 累加。
- 上传通道：`rvc_mem_upload_bytes`（ffi.zig:154，engine.zig:975）上传原始半精度字节。
- 模板 shader：`matmul_f16.comp` -DRVC_TILE=16|32|64（build.zig:49-50,86-88）。
- 能力探测：`rvc_probe_extensions` 输出 `shaderFloat16 / VK_KHR_cooperative_matrix / VK_KHR_shader_float16_int8`（ffi.zig:1562-1589）。
- **其余全部算子仅 f32**；无 f16 conv / layernorm 等变体。
- 实验证据：`_fp16bench\` 目录（probe1-3.comp、builtin_dump*.txt）为 f16 特性探测实验。

---

## 附：关键行号索引

| 主题 | 位置 |
|---|---|
| FFI 导出总数（54） | ffi.zig 全文（1590 行） |
| op code 布局注释 | ffi.zig:890-918 |
| BatchEntry 结构 | engine.zig:219-234 |
| Engine 字段（31 kernel + rec + suballoc） | engine.zig:383-455 |
| Recorder.init 实参 8192/32768 | engine.zig:570 |
| MAX_INFLIGHT / MAX_TRACKED | recorder.zig:41 / 47 |
| batch 上限检查 | engine.zig:1611（≤4 bindings）、1617-1618（op≤8192） |
| batchCommit 同步/异步 | engine.zig:2754-2775、recorder.zig:475-512 |
| J25 子分配器 | engine.zig:447-454,786-812,838-962；buffer.zig:72 |
| staging 批量上传/下载 | buffer.zig:318 / 362 |
| Python 权重常驻 | vulkan_weights.py:55-88；vulkan_ops.py:246,812 |
| Python DLL 加载 | _vulkan.py:105-147,274-284 |
| 构建产物与 shader 编译 | build.zig:214-241,247-264 |
