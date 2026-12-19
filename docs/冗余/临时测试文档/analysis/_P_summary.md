# 问题编号总览（T4 输入）

生成：2026-09-26 ｜ 来源：_diag/analysis/M1..M7（UTF-8 正确解码）

| 编号 | 问题标题 | 严重度 |
|---|---|---|
| P-PIPE-001 | `_IVF_D2_CACHE` 以 `vecs.shape` 为键缓存桶 L2 范数，同 shape 不同内容的索引互相污染 d2，检索距离整体错误 | 高 |
| P-PIPE-002 | `get_vc` 中 `_vw._weights.free_all()` 清空进程级全局权重注册表，并发/多实例场景互相破坏 | 中 |
| P-PIPE-003 | `_auto_index_for` 对同名实验的多说话人索引恒取 `paths[0]`，不按 sid 过滤，可能用错说话人的索引 | 中 |
| P-PIPE-004 | `_scan_index_paths` 只扫 `.npz`，漏掉 `.index`（faiss 原版）与 `find_index_path_for_model` 不一致，自动匹配对 .index 失效 | 中 |
| P-PIPE-005 | `_ivf_strict_search` 的 `dist` 全量 [F,C] 一次性计算，注释声称"分块防内存峰值"但代码未分块，nlist 大时内存峰值达数百 MB~数 GB | 中 |
| P-PIPE-006 | 检索权重 `w = np.square(1.0/score)` 对 score==0 无防护，1/0=inf、inf/inf=nan，污染整帧 feats | 中 |
| P-PIPE-007 | `_ivf_strict_search` 空桶行 scores 保持 inf、inds 保持 -1，下游 `vectors_by_rows(-1)` 取最后一行无效向量参与混合 | 低 |
| P-PIPE-008 | `slice_length` 较小（<12s，即 step<2*t_query）时相邻切分窗口重叠，切点 argmin 可倒挂 → bounds 出现 s>e → 块被跳过丢段 | 中 |
| P-PIPE-009 | 批量/GPU 路径多处 `except Exception` 静默降级，无任何日志，性能与功能降级不可观测 | 中 |
| P-PIPE-010 | pitch 的 dtype 契约不一致：`get_f0` 产出 int32，`vc()`/`net_g.infer` 契约声明 int64 | 低 |
| P-PIPE-011 | `tgt_sr != resample_sr >=16000` 链式比较对 resample_sr∈(0,16000) 静默不重采样且返回 tgt_sr | 低 |
| P-PIPE-012 | `index_rate`/`brute_mix`/`protect` 无范围校验，负值或 >1 静默产生反向/超量混合 | 低 |
| P-PIPE-013 | `_load_index_cached` 缓存无上限、无锁，多索引加载内存无界，并发首载重复 I/O | 低 |
| P-PIPE-014 | `get_f0` 的 rmvpe/fcpe 路径无帧数校验，`pi[:core_n]` 不足时静默截短 pitch，块间帧错位 | 低 |
| P-PIPE-015 | 绕过 `vc` 直接调 `pipeline` 且传 FeatureIndex 实例（index_vectors 默认 None）时，检索静默完全不生效 | 低 |
| P-PIPE-016 | `change_rms` 的 rate 无校验，rate>1 且 r1=0 时 `pow(0, 1-rate)=inf` → 输出 nan | 低 |
| P-PIPE-017 | 空/超短输入音频在 filtfilt（<padlen）与 `np.abs(audio_opt).max()`（空数组）处崩溃 | 低 |
| P-PIPE-018 | dec 批量路径各块耗时不计入 `times[2]`（run_block 直接取 `blk_waves`），计时口径不一致 | 低 |
| P-PIPE-019 | `_as_version` 大小写敏感，"V2"/"V1" 抛 ValueError 而非归一化 | 低 |
| P-BE-001 | engine conv1d push 常量只有 pad_l，Python 层承诺的非对称 padding=(pad_l,pad_r) 的 pad_r 被引擎静默丢弃，一旦有非对称调用即产生与 PyTorch 语义不符的错误结果且无任何告警 | 中 |
| P-BE-002 | BatchRunner 的 `_committed` 是 runner 级单一标志，多批次交错（commit 后未下载又 add 新批次）会把上一批全部 BatchTensor 锁死为"不可 numpy()" | 中 |
| P-BE-003 | `BatchTensor.slice_batch` 生成的 `_view_off` 偏移完全没有接线到消费端（`numpy()` 与 `_resolve_input` 都无视偏移），一旦启用即下载/绑定错误数据 | 中 |
| P-BE-004 | `VulkanContext.close()` 后单例 `_context` 仍被 `get_context()` 返回，且 `upload/matmul/...` 均无 `_closed` 守卫，会对已销毁句柄继续调用引擎 | 中 |
| P-BE-005 | 强制 `RVC_BACKEND=vulkan`（或 auto）探测失败时**静默回退 numpy**，只向 stderr 打一行——与"GPU 必须真正跑起来，不许回退 CPU"的 P0 硬约束直接冲突，GUI 场景用户完全不可见 | 高 |
| P-BE-006 | `_GRID_POINTS_MAX=2^31`（conv2d 再 `//8`）与引擎 `MAX_GRID_COUNT=0xFFFFFFFF` 都是硬编码 AMD Radeon Pro VII 实测值，无运行时设备能力查询；Vulkan 规范最低保证 maxComputeWorkGroupCount 仅 65535，换卡即可能越界 | 中 |
| P-BE-007 | `_OUT_NO_POOL` 的默认值（"0"→复用开启）与 `_alloc_output` docstring（"默认 RVC_OUT_NO_POOL=1 不复用"）互相矛盾，模块内注释三处口径不一，误导维护与调优 | 低 |
| P-BE-008 | 池复用安全性完全押注"全部 shader 对输出 buffer 全量覆写"这一无强制约束的契约，且 fill_zero 只覆盖本次需求 n*4 字节；契约一旦被新 shader 破坏（历史已发生音质回归：2s 带宽 15.8k→20.1k），污染静默进入音频 | 中 |
| P-BE-009 | `insert_zeros_2x` 中 `_alloc_output` 在 try 块之外，若它抛异常（显存不足），已上传的 `x_id` 既不入 to_free 也无 except 释放 → GPU buffer 泄漏 | 中 |
| P-BE-010 | `GPUWeights` 的 `register`/`free_all` 与推理线程无任何互斥（模块 docstring 自认"调用方需自行保证"），换模型（vc.py:371）与并发推理交错时依赖 `_resolve_buf` 回退兜底，路径割裂且行为依赖巧合 | 低 |
| P-BE-011 | 引擎具备 f16 matmul kernel（`rvc_matmul_f16` 已在 _vulkan.py 声明）但 Python 侧零路径使用、无 FP16 能力探测；所有输入（含显式 float16 权重）被 `_as_f32` 统一升为 f32，显存翻倍且性能机会未用 | 中 |
| P-BE-012 | 同步 `commit()` 在与引擎交互期间持有模块级全局批次锁并阻塞等 fence（无超时）；多块并行推理时其他线程的 BatchRunner 构造全部排队（代码注释自认"反而不如串行"），GPU hang 时全线永久卡死 | 中 |
| P-BE-013 | BatchRunner 的 layer_norm 等把 double `eps` 经 `_f32_bits` 截成 f32 传引擎，而逐次 `VulkanContext.layer_norm` 用 `c_double` 传 eps——同算子两条路径精度不一致（f32 vs f64 eps） | 低 |
| P-BE-014 | split 切分路径中块输入 xk 若元素数 < 1024（`_THRESHOLD`）会落入 numpy 分支计算，导致同一输入的"整段 GPU"与"超限切分"两条路径算法不同（numpy f32 卷积 vs shader），数值仅在边界处切换 | 低 |
| P-BE-015 | `VulkanContext` 与 `backend` 探测路径两处 `engine_destroy` 返回码被忽略，销毁失败（句柄表残留）不可见；`_probe_vulkan` 每次探测创建并销毁一个引擎 | 低 |
| P-BE-016 | attn/banded_attn_qk 的输出上限魔数 `(1<<40)`（约 1.1e12 元素）与 engine matmul 的 `(1<<62)`、`_GRID_POINTS_MAX` 三方口径不一，且 1<<40 远超显存（4B×1e12=4TB），实际先 VkFailed 而非可控报错 | 低 |
| P-BE-017 | `backend_vulkan.process` 每段推理都 `mkstemp` 写临时 wav（FLOAT）再读回，进程崩溃时临时目录残留（仅在 `unload` rmtree）；每段一次磁盘 I/O 在实时链路（SegmentBuffer 2s 段）成为无谓开销 | 低 |
| P-MODEL-001 | fcpe `_weight_norm_linear` 经 `np.linalg.norm` 得到 float64 权重，`w = v / np.maximum(norms, 1e-12)` 整体提升 float64，输出张量静默变 f64 | 中 |
| P-MODEL-002 | vits `decode_batch` 用 `except Exception` 全捕获静默逐块回退，掩盖引擎/程序真实错误 | 中 |
| P-MODEL-003 | 全模块 GPU 回退路径静默无告警（无日志、无警告、无降级计数），无法区分"正常 numpy 后端"与"GPU 失败降级" | 中 |
| P-MODEL-004 | `VitsConfig` 无 config 时硬编码 48k/`_UPP_48K=480`，40k/32k 模型（训练底模格式）静默按 48k 推断，采样率与上采样倍数错误 | 中 |
| P-MODEL-005 | `RVC_RMVPE_CONV=numpy` 只约束 host 逐次路径，`_unet_batch_flag` 下 `_unet_enc_batch`/`_decoder_batch` 仍强走 GPU conv2d，显式后端开关被绕过 | 中 |
| P-MODEL-006 | rmvpe GPU batch 路径对常驻权重缺键无判空，`br.conv2d(xbt, None, t0a, ..., buf_w=w0f)` 的 `buf_w=None` 会以空权重进引擎 | 中 |
| P-MODEL-007 | 批量块数上限（hubert 19 / vits 6）与"每块算子数 × 块数 ≤ 引擎 384 dispatch"隐含绑定，算子序列一变即静默超限整体回退 | 低 |
| P-MODEL-008 | `_thirds_cache` 按 `(ch, L)` 形状永久缓存 persistent buffer，无上限与淘汰 | 低 |
| P-MODEL-009 | hubert `encode`/`encode_batch` 对过短输入（conv 栈输出帧 L≤0）无防护 | 低 |
| P-MODEL-010 | `_bgru_gpu` 直连引擎私有 API（`ctx._lock`、`ctx._alloc_output`、`_vulkan.dll.rvc_gru`），绕过 BatchRunner 状态机 | 中 |
| P-MODEL-011 | GPU 超限回退依赖异常消息字符串匹配 `"vulkan_batch_too_large"`，引擎文案一变即回退失效 | 低 |
| P-MODEL-012 | 批量路径的 GPU 融合算子（softmax op8、group_norm op15、layer_norm op9）与逐块 numpy 实现**非同一 kernel**，docstring 中"逐位一致/maxdiff=0"声称仅对 matmul/conv 成立 | 低 |
| P-MODEL-013 | `_ENC_CLARITY_MIX` 为进程级全局可变状态，多会话并发推理互相污染 | 低 |
| P-MODEL-014 | rmvpe `decode` 的 f0 无上下界 clamp，局部 9-bin 加权和极小（非零）时加权 cents 可放大到异常值 | 低 |
| P-MODEL-015 | fcpe 短音频（T<593）pad 模式由 reflect 静默改为 constant，与 torchfcpe 行为偏离 | 低 |
| P-MODEL-016 | 部分合成时 `_make_noise` 仍按全量 P 生成噪声（ns 长度 P×480），skip_head 省了 dec 计算却没省噪声生成与内存 | 低 |
| P-MODEL-017 | hubert 权重加载对 `final_proj`/conv 栈等键直接索引，键名漂移时抛裸 KeyError 无定位提示；仅 pos_conv 做了新旧键兼容 | 低 |
| P-RET-001 | IP 度量索引（IndexFlatIP / metric=0 的 IVF/IDMap）解析成功但全按 L2 检索，与 faiss 语义不等价且无任何告警 | 高 |
| P-RET-002 | metric_type>1（如 L1≈2 等非 IP/L2 度量）静默降级为 "L2"，检索距离完全错误 | 中 |
| P-RET-003 | faiss 解析内存峰值 ≈2×N×D×4（全量进内存），memmap 只省结构体读取，大特征集有 OOM 风险 | 中 |
| P-RET-004 | IVFIndex.search 块级"桶并集"候选池与 faiss 逐行 nprobe 语义有偏差（批量时召回超集但分数/结果不同、速度受同块最大桶拖累） | 低 |
| P-RET-005 | IVFIndex 的 add/load 对外部 assignments 不校验范围 < nlist，损坏 .ivf.npz 会导致桶结构错位 | 低 |
| P-RET-006 | FeatureIndex.load 缺内部一致性校验，损坏 npz 可产生"解析成功但检索必崩"的对象 | 低 |
| P-RET-007 | FaissFormatError 继承 NotImplementedError，文件损坏与"格式不支持"在调用方捕获路径上难以区分 | 低 |
| P-TRAIN-001 | D 步 LSGAN 的 fake 分支梯度种子被条件跳过，判别器只从 real 样本学"判真"、缺失"判假"对抗信号 | 中 |
| P-TRAIN-002 | 续训不保存/不恢复判别器权重，`opt_d` 的 m/v 状态与重置后的 D 权重错配 | 高 |
| P-TRAIN-003 | `enc_q` 的采样噪声走全局 `np.random.randn`，不受传入 seed 控制 → 同 seed 训练不可复现 | 中 |
| P-TRAIN-004 | 训练循环无 NaN/Inf 损失与梯度检测，数值爆炸静默污染优化器状态 | 中 |
| P-TRAIN-005 | 检查点直接 `np.savez` 覆盖写，非原子落盘存在半写文件风险 | 中 |
| P-TRAIN-006 | 短样本（帧数 < segment_frames+1，即 <37 帧）在训练循环内直接 `raise`，中断整个训练 | 中 |
| P-TRAIN-007 | `AdamW.step` 对无梯度的参数静默跳过，但 `t` 全局递增 → 偏置校正与 m/v 时序错配 | 低 |
| P-TRAIN-008 | 训练侧卷积/线性全部走模块内纯 numpy 实现，不经 `runtime.backend` → 训练算子 0 个 GPU 化 | 低 |
| P-TRAIN-009 | `epochs` 参数完全没有参与循环，`batch_size` 仅影响打印 | 低 |
| P-TRAIN-010 | 说话人 id 硬编码为 0，`emb_g` 只训练第一行 | 低 |
| P-TRAIN-011 | `AdamW.load_state` 静默丢弃形状不匹配的 m/v 键，无告警 | 低 |
| P-TRAIN-012 | 无学习率调度器，lr 全程恒定 1e-4（仅续训恢复） | 低 |
| P-TRAIN-013 | 训练样本均匀随机采样，无时长加权/说话人平衡 | 低 |
| P-TRAIN-014 | 训练侧与推理侧共享 `vits.py` 与算子布局约定，存在双向漂移耦合风险 | 低 |
| P-TRAIN-015 | `_FullSample` 全量预计算并缓存每个样本的 spec/mel，训练前整体常驻内存 | 中 |
| P-TRAIN-016 | `kl` 子图中 `exp(-2*logs_p)` 无上界保护 | 低 |
| P-RT-001 | 单块计算量按"整窗"计（≥5× 冗余），单块耗时几乎必然超过 0.25s 块长，实时链路名存实亡。 | 高 |
| P-RT-002 | `extra_seconds` 上下文在 GUI 稳态路径下完全失效，窗口恒等于一块（无上下文）。 | 高 |
| P-RT-003 | "被处理的段"取缓冲尾部，"被丢弃的段"取缓冲首部，方向相反；一次喂入多块时同段被重复合成、另一段永久丢失。 | 高 |
| P-RT-004 | 用户在"准备中"点停止（或准备阶段提前返回）后 `_busy` 不复位，开始/文件按钮永久禁用，只能重启 GUI。 | 高 |
| P-RT-005 | 停止流程与处理线程存在数据竞态：`join(timeout=2)` 超时后仍在 worker 里跑推理时，主线程就调用 `vc.reset()`。 | 中 |
| P-RT-006 | 音频回调内异常被静默吞掉且不清零 `outdata`，可能把未初始化/上一轮残留数据送进声卡。 | 中 |
| P-RT-007 | `_cb_errors` 是无上限 list，长期运行内存只增不减，且只显示最后一条。 | 中 |
| P-RT-008 | worker 捕获异常后只 `sleep(0.2)` 继续，但 RealtimeVC 的内部缓冲已 concat 且不回滚，错误状态被带到后续每一块。 | 中 |
| P-RT-009 | 48k→16k 用 `method='linear'` 降采样，无抗混叠滤波，8k 以上内容折叠回可听带污染 hubert/f0 输入。 | 中 |
| P-RT-010 | 采样率链路把 48000Hz 写死，设备不支持 48k 时只有 `PortAudioError`，无 44.1k 回退。 | 中 |
| P-RT-011 | `speaker_id` 从 GUI 一路传到 `RealtimePipeline` 后被丢弃，界面控件是"假控件"（且 vits 侧硬编码 sid=0）。 | 中 |
| P-RT-012 | 没有任何端到端延迟/丢块度量，队列满静默丢块，运行时无法判断"是否实时"。 | 中 |
| P-RT-013 | 关键路径与拼接常量硬编码，无配置入口。 | 中 |
| P-RT-014 | `_resolve_index` 内存在死代码分支（`pass` + `and False`），逻辑噪音易误导后续维护。 | 低 |
| P-RT-015 | `close()` 不等待准备线程，准备阶段关窗可能留下已打开的 PortAudio 流与后台线程。 | 低 |
| P-RT-016 | 文件模式整文件入内存并累积全部输出块，长音频会内存爆掉。 | 低 |
| P-ENTRY-001 | `/infer` 上传无大小上限，`audio.file.read()` 一次读入内存，超大文件可致 OOM | 高 |
| P-ENTRY-002 | 同步推理长任务直接占用 FastAPI 线程池 worker，无队列/超时，并发推理互相挤占 | 高 |
| P-ENTRY-003 | 同一模型多请求并发共享同一 VC 实例且无 per-model 锁，`set_clarity_mix` 是模块级全局态，并发结果互相污染 | 高 |
| P-ENTRY-004 | `/batch` 的 `in_dir`/`out_dir` 接受任意服务器路径，可越权读任意目录音频、覆盖写入任意位置 .wav（含同目录已有文件） | 中 |
| P-ENTRY-005 | `/files/delete` 与 `/files/download` 无鉴权，任一调者可删除 models/ 下任意模型/索引 | 中 |
| P-ENTRY-006 | `/infer` 异常响应直接回吐 `str(exc)` 并 `traceback.print_exc()` 打印，内部路径/堆栈泄漏到响应与日志 | 低 |
| P-ENTRY-007 | CLI 与 API 的默认推理参数不一致：index_rate 默认 0.75（CLI）vs 0.0（API），`--index-rate` 未传时行为跨入口不同 | 中 |
| P-ENTRY-008 | `/infer` 的 `speaker_id`/`pitch`/`slice_length` 无范围校验，越界值直接透传 vc_single | 低 |
| P-ENTRY-009 | 长任务阻塞后无取消机制，`/batch`/`/preprocess` 中途失败进程照常，前端无超时提示 | 低 |
| P-ENTRY-010 | `_get_backend` 缓存以 model_path 为键但 sid 绑定在 load 的 ctx 里，后端抽象路径下换 speaker 会复用旧 sid 的 Backend（profile 未重建） | 中 |
| P-ENTRY-011 | `/files/download` 的 Content-Disposition `filename` 直接拼文件名的中文/空格字符，未做 RFC 5987 编码，下载中文名文件可能错乱 | 低 |
| P-ENTRY-012 | `/ckpt_extract` 的 `name`/`/merge` 的 `name` 未做路径净化，可写入 `models/` 外任意路径（如 `name=../evil.pth`） | 低 |
| P-ENTRY-013 | `/index_for_model` 与推理内自动匹配逻辑在 api.py 中重复实现（vc.find_index_path_for_model），索引枚举（`_list_indices`）与 `/files` 的 indices 枚举逻辑不一致（前者 os.walk 递归 + 排除 trained，后者仅一层 models/indices） | 低 |
| P-ENTRY-014 | `/batch` zip 导出时 `out_path` 的 basename 拼接进 zip 的 arcname，若不同目录输出同名文件会互相覆盖（arcname 仅 basename） | 低 |
| P-ENTRY-015 | `/outputs` 枚举 `os.listdir` 时对异常文件（被占用/删除竞态）未捕获 `getmtime` 异常，单文件损坏列表接口 500 | 低 |
| P-ENTRY-016 | `output_file` 端点用 `open(fp,"rb")` 无异常处理，文件读取失败（权限/占用）会抛 500 裸异常而非 404 | 低 |
| P-ENTRY-017 | `/extract_features` 的 `n_p` 未设上限，`multiprocessing` 直接按用户值开进程，可被打满 CPU | 低 |
| P-ENTRY-018 | `health` 端点返回的 `device` 依赖 `backend.device_info()`，在 Vulkan 后端下 `_vulkan.device_name()` 失败时堆栈中异常被吞成字符串，无降级语义提示 | 低 |
| P-ENTRY-019 | `/themes/{path:path}` 对 CSS 外的文件类型用 `application/octet-stream`，但未限制扩展名白名单，可下载 themes 目录内任意文件（含未来可能放入的配置） | 低 |
| P-ENTRY-020 | `/train` 的 `out_dir` 参数直接用于模型输出路径（train_main 透传），未限定在 logs/ 内，可与 `/batch` 同因任意路径 | 低 |
