# archive 归档目录全量梳理笔记（第 2 轮，进行中）

> 梳理范围：`docs/_backup_2026-09-30/archive/`（46 个 md；任务描述 ~40，实际 glob 统计见下）
> 原则：只读未改动；每个 md 一行；不确定用「？」；未读标「待补」。
> 实时目录的 .py/.wav/.log 为诊断产物，聚合说明不逐一读。

## 0. 文件计数（glob 实测）

| 分类 | 任务描述 | glob 实测 | 已读 | 待补 |
|---|---|---|---|---|
| 2026-09-cl-handover | 3 | 3 | 3 | 0 |
| 2026-09-performance | 4 | 4 | 4 | 0 |
| 2026-09-pre-1.0-planning | 9 | 10（多 1 个） | 10 | 0 |
| 2026-09-project-delivery | 6 | 6 | 6 | 0 |
| 2026-09-realtime-deprecated | — | README1+参考3+风险1+_diag14=19 | 5 | _diag 待补 10 |
| 2026-09-realtime-unverified | — | 1 | 0 | 1 |
| historical | 4 | 4 | 0 | 4 |
| **合计** | ~40 | **47** | **25** | **待补 15** |

> 非 md 诊断产物（未逐一读，仅说明存在类型）：realtime-deprecated 下含 `runtime/realtime.py`、`runtime/realtime_gui.py`、`runtime/tests_realtime*.py` 及 _diag 大量 `.py`（gf_*/gd_*/t5_* 诊断脚本）、`.wav`（gf_in5s/gf_rt40k_out/gf_rt48k_out/t5_seg_* 等输入输出证据）、`.log`（gf_*_verify/gf_env_*/gf_vk_*/gf_d1_d3/t5_gui/gd_gui_regress 等诊断日志）；realtime-unverified 下含 `runtime/realtime.py`、`realtime_gui.py`、`tests_rt2.py`、`_diag/rt2_accept.py`。

---

## 一、2026-09-cl-handover（3/3）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `交接文档_Vulkan轨整体架构调整协作指南.md` | 双后端（Vulkan 主轨/OpenCL 副轨）共存契约，R1-R7 修订后 v1.1 | 老独显 OpenCL 区 RTF<5 底线；Vulkan 现实实测 178s→22.34s RTF≈0.125 / 60s→7.07s、OpenCL 160s 为示例口径；gan1.index IVFFlat d768 N=74606 nlist1912 nprobe1 224.8MB；R1-R7 全部实施 ✅ | §7.1 写明"40s/160s 勿直接换算 RTF"，防误读；底模大小栏为旧值（72.0/136.3MB，v1.1 修订为 75.4/142.9MB，见下条） |
| `双后端架构调整.md` | R1-R7 实施记录+审阅意见闭合表+移交 OpenCL 待办 | 基线 HEAD f5db287（178s→22.34s，RTF≈0.125，10 套件 ALL PASS）；R4 训练复验 4 步 23/24、24 步 24/24；R5 唯一代码改动（backend_api.py/backend_vulkan.py/backend_numpy.py）；R1/R2 零行为变更 | R4 的 24 步 gen loss -94.2% vs 验收报告 -96% vs RESTORE 历史 -96%，同指标口径不一 |
| `审阅意见_交接文档.md` | 交接文档×设计文档 v0.1 交叉核对，M 全改/S 全采纳/O 酌情 | M1-M5/S1-S6/O1-O3 全部闭合；M2 证实底模已就位（f0G48k 75.4MB/f0D48k 142.9MB） | 底模大小 72.0/136.3（旧）vs 75.4/142.9（M2 实测）→ 以实测为准 |

## 二、2026-09-performance（4/4）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `P0阶段报告.md` | P0 阶段（2026-09-21）三项执行结果 | T1.2 gan1 同进程切换崩溃修复 ✅（崩→11.15s 正常）；T1.1 dec 超限降级 ⛔ 阻塞（治本=引擎 grid 分段）；T1.3 staging 批量 ⏸ 候选；剩余差距 12s pm 16.2/14.6s→目标≤5s | 12s pm 数字与基线段 14.6s 一致；150s pm 131.6s 与交付清单一致 |
| `profile_report.md` | 逐算子 Profile（P0-1，2026-09-20，Radeon Pro VII） | rmvpe_f0 1822ms=49.2% 最大瓶颈；conv2d/cpu 回退 71 次/425ms（11.5%）；hubert 639ms、dec 446ms；下一步 rmvpe conv2d 全切 GPU | "GPU 必须真正跑起来，不许解释成硬件特性"（用户口径） |
| `交付清单.md` | 性能优化交付清单（2026-09-21，供用户一站式查看） | 12 倍真凶=GPU 仅忙 7%（1.18s/16.17s）；四分类 搬运44%+CPU回退/同步50%+GPU 7%+调度<1%；当前 2s pm~1.0s/12s 14.6s/150s 131.6s、150s rmvpe 257.3s；节能模式 150s 970s（热降频） | 与性能基线 v1 一致；12s pm 16.17s=省电 vs 14.6s=正常频率推算（口径区分） |
| `验收报告.md` | T59 整体验收（2026-09-18） | 10 套件全 PASS（如 tests_backend 35/35、faiss_reader 66/66、vits_train 24/24）；与 CUDA 对照 HuBERT 3.3e-5/RMVPE 0.33Hz/VITS 6.1e-4/mel 1.1e-7/权重逐位一致；WebUI 7865；P0-P3 全完成（git 提交 fde2322…833fc16） | 训练冒烟 total loss -22.9%/gen -96% 为早期数字；实时 GUI 标注 P0 完成，但后续实时被整体废弃（见 §六） |

## 三、2026-09-pre-1.0-planning（10/10，比任务描述多 1 个）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `RESTORE-压缩后恢复.md` | 压缩后恢复入口（2026-09-22，HEAD 2ea4f2d），已被项目总入口.md 取代 | F4 门禁全过（mel 0.65 阻塞=参数误用非缺陷）；性能 12s pm 6.5s/150s 93.9s/150s rmvpe 177.7s/178s 用户实测 291.66s(RTF1.64)；T1.1 Python 侧回退、引擎侧已提交；RTF 目标未完全达标 | **与 T1.1-引擎grid分段.md 冲突**：此处说 T1.1 未接入、RTF 未达标；后者（09-23）称 Step0-5 全完成 12s 3.34s/150s 52.08s → 以后者为准 |
| `RVC-Vulkan-优化计划-v1.md` | 性能优化计划 v1（已合并至优化主线计划.md） | 长期目标 RTF≤CUDA 1.5 倍（12s pm≤5s/150s pm≤60s/150s rmvpe≤100s）；T2.1-T2.4/T1.3 完成、T1.1 wall 达标（15.5→6.5s<8s 验收线）但字节未达标（仍 2.92GB）；不做清单 BiGRU/mel FFT/FP16 conv/多 stream | T1.1 wall 6.5s vs RESTORE 6.5s 一致；2.92GB(up1.28/dn1.64) vs T1.1 文档"2.92GB up1.28/dn1.64"一致 ✓ |
| `RVC-Vulkan-性能基线-v1.md` | 性能基线 v1（A-G 全测量，收口 2026-09-21） | 12 倍构成=搬运 44%+CPU 回退同步 50%；GPU 真忙仅 ~1.2s/8%；能耗模式 CPU 2600MHz 约砍半，正常频率=÷0.65 折算（用 12s 16.17→14.6 验证）；扩展1 gan1 分进程 12s 27.83s；扩展5 150s rmvpe 节能 661.7s=正常 257.3s 的 ×2.57 | 基线 12s pm 16.17s（省电）与其它文档 14.6s（正常）口径需区分 |
| `RVC-Vulkan-音质修复与优化计划.md` | 音质修复 F1-F5+P1 计划（已合并至优化主线计划.md） | 门禁四指标（flatness 差<0.1/mel>0.8/低能帧<5%/maxdiff=0）；F4 双重参数误用根因（slice10+rms_mix_rate=0.0），正确参数 rms=1.0/prot=0.33 后全段 mel 0.81-0.90/全长 0.826 ✅；F5 等用户听感 | mel 0.826（全长）为权威最终值；T2.1 12s pm 15.5→14.3s→11.7s→10.5s→6.5s 链完整 |
| `T1.1-引擎grid分段.md` | **T1.1 最终执行文档（2026-09-23，Step0-5 全部完成）** | 方案=engine buffer 子视图绑定（非统一 grid 分段）；实测 12s pm wall **3.34s**、搬运 **177.2MB**（Step4 后 537.6MB）、150s pm **52.08s**（含 12s 86.79s 前后项？）、10 套件 ALL PASS、F4 门禁全过；段数 2/4/8（ups1/2/3）+ResBlock 2/3 | **权威终态**：覆盖"未达标"旧结论；150s pm 52.08s 目标写 <75s（vs 优化计划 v1 的 ≤60s，验收线口径不一致） |
| `T1.1实施草案.md` | T1.1 实施草案（已合并） | engine 子视图绑定技术细节、conv_t1d 段边界数学（i_min/i_max/l_seg）、实测参数表（12s 块 ups1/2/3=2/4/8 段、ResBlock ups2/3=2/3 段） | 段参数表与 T1.1-引擎grid分段.md 一致 ✓ |
| `T1.1开工清单.md` | T1.1 开工清单（已合并） | Step0-5 流程、收益预测（12s 6.5s→预期 ~5.3s）；验收 12s<8s、搬运<500MB、150s<75s、F4 门禁 | 收益预测 5.3s 实际达到 3.34s（超预期）；75s vs 60s 目标口径同上 |
| `T1.1引擎grid分段设计.md` | T1.1 设计文档（已合并，早期设计演进） | 从"统一 grid 分段"演进到"buffer 子视图绑定"（conv 列段 overlap 复杂）；代码落点调研（recorder.zig:403、buffer.zig:104） | 设计稿中的"统一分段"被最终方案替代（文档内部已有演进记录） |
| `Vulkan性能优化计划.md` | 用户原始要求的完整照录+待办（执行蓝图，goal-650dda8a，上限 1000 轮） | 背景：慢 80 倍→24 倍；核心痛点 7 类（shader 编译/调度开销/算子效率/coopmat/批处理/CPU-GPU 异构/三层校准）；验收 GPU 占用目标 ≥30%、150s <1.5min | 是早期蓝图，实际进度以优化主线计划为准；"24 倍"为中间态（最终 RTF≈0.117 已远超） |
| `优化主线计划.md` | **当前权威主线文档（2026-09-25 更新）** | 四问题攻坚：①VkFailed 345s 修复（a0fc616，hubert 块数>6 分批）②齿音→电音待样本 ③clarity_mix 滑块（36707bd）④性能 178s≈**20.8s RTF~0.117**、60s 8.0-8.4s、12s pm~2.1s、搬运 2.66GB→**37.6MB**(-70x)；基准重跑 _diag/PERF_RERUN_20260925.md；检索正确性 B1-B7 主线 | **最权威性能终态**：12s pm 2.1s 覆盖 T1.1 的 3.34s；178s 20.8s vs RESTORE 291.66s 为同一场景大幅优化后；B5 conv_o 投影=说话清晰度参数 |

## 四、2026-09-project-delivery（6/6）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `ARCHITECTURE.md` | 架构文档（去 CUDA/PyTorch 完整移植） | 分层架构（应用/管线/模型/算子/Vulkan+CPU 回退）；模块替代对照表；GPU 收益阈值 1024 元素；性能基线 3s≈32s 为早期 numpy einsum 口径 | 早期性能数字（32s）已被优化后覆盖（不矛盾，时间点不同） |
| `VST说明.md` | VST 插件说明（T53） | C++ VST 明确不在移植范围；Python 等价=realtime.py+realtime_gui.py；推荐 DAW/内嵌/API 集成 | 与实时废弃结论相关：VST 实时线最终整体废弃（§六） |
| `后续迭代.md` | P0-P3 后续迭代清单（全部完成） | P0 fcpe+GUI 设备回调；P1 vits 部分合成(109s→50s)+权重常驻 GPU 157 buffer；P2 reflect pad/40k32k sr 覆盖/IVFIndex 20万条 2.6-6.8×/weight_norm/多说话人分组；P3 bat/CI/merge UI | 实时相关（fde2322 GUI 设备回调）后被废弃 |
| `快速开始.md` | 快速开始（用户使用文档） | CLI/批量/索引/f0 rmvpe-pm-fcpe/WebUI 7865/API 端点/训练均可用；CPU 3s≈28s | 与 ARCHITECTURE 的 32s 同级早期口径 |
| `模型导入指南.md` | 模型与索引导入指南（最终验收） | 成品 .pth 放 models/、faiss .index 或 .npz 放 models/indices/；WebUI 自动匹配规则；兼容回退目录 assets/ 与 logs/<exp>/ | 无冲突 |
| `训练工作区设计.md` | 训练现代化重构设计（D 阶段，2026-10-01 已落地） | workspaces/<项目>/<任务>/ 结构；rvc-project.json 唯一扩展配置（只读引用原版 configs/）；resume_state.npz 续训；smart_sampling 多级最优筛选（best_segment/best_global）；中文项目/任务名；webui.py deec22e 工作区化 | 与本 archive 其它文档无直接冲突；训练功能在实时废弃后仍为活跃能力 |

## 五、2026-09-realtime-deprecated（已读 5/19）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `README.md` | 实时废弃归档说明（2026-09-27） | **废弃 4 因**：反复修复无效（20+ 轮补丁从未整体重设计）/验证方法不可信（D1 假结论/398Hz 假信号/正弦测试误导）/决定性观察=文件接近正常设备完全噪声→根因 np.interp 输出重采样无抗混叠（8d877e7 修）/范式缺陷（离线骨架套实时壳、无流式状态）；重写计划=docs/参考/06-实时流式推理规格.md | **与 T52/P0 验收中"实时 GUI 完成"冲突**：早期验收称实时完成，两个月后整体废弃 |
| `docs_参考/02-实时分块策略.md` | 块大小认知纠正（v1 定稿，2026-09-26） | 0.5s 是"偏小"、1.0s 是"常规"；当前默认 0.5s=50 帧偏小；建议评估 1.0s | 后被 03-实时问题追踪 C 结论推翻（1.0s 与 0.5s 无差异，块偏小假设作废） |
| `docs_参考/03-原版实时机制分析.md` | 原版 RVC 实时机制分析（rtrvc.py 365 行+vst worker 345 行全读） | 原版范式="前文窗口+f0 滚动缓存(cache_pitch 1024 帧环形,增量只算 block+800)+部分合成(skip_head/return_length)+SOLA 拼接(40ms 缓冲+10ms 互相关)";四源对照表收敛同一范式 | 是我们缺什么的事实基准；w-okada 块 512ms/RVC 官方 0.25s 对照 |
| `docs_参考/04-实时实现对比.md` | 当前 Vulkan vs 原版实时逐项对比（2026-09-27） | 突出差异：f0 增量 vs 全窗重算、无 SOLA（64 样本覆盖 vs 40ms 淡化）、return_length 恰一块 vs 块+余量、输入降采样无抗混叠；移植缺失=P0 f0 环形缓存/SOLA/return_length 余量 | 与 02 一致：块偏小假设贯穿，后被推翻 |
| `docs_风险/03-实时问题追踪.md` | 实时链路问题追踪（P-RT 索引+分诊） | P-RT-017~028 状态表（多数已解决、P-RT-020 待诊断）；P-RT-019/023 重采样相位 880Hz 已修（maxdiff 数千→2）；**T0 基线 HEAD 576fbf6（2026-09-27 实时根因修复重启）**；C 结论（09-27 实测）：1.0s 与 0.5s 输出无变化→块偏小假设作废，怪声定位于输入侧；§10 最终根因=输出重采样 np.interp 无抗混叠（Kaiser-sinc 修复 8d877e7），14kHz 带 84×→1.4× | 在同一文档内部记录假设被实测推翻的过程；8d877e7 既是"最后一层修补"也暴露结构性缺陷 |

### _diag（14 个，已读 4/14）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `_diag/gf_rt40k_fix.md` | 实时 GUI 文件模式 40k 模型采样率错配修复 | 根因=文件模式误用设备侧 process_block（内部重采样回 48k）标注 40k→dur 6.0s/5s；修复=process_block_native 输出模型原生采样率；40k/48k/设备侧 4/4 PASS；附带发现同进程多 RealtimePipeline 的 Vulkan 多实例状态污染（预存问题） | 与 gf_sr_override 的多实例惯例互相印证 |
| `_diag/gf_sr_override.md` | 实时层无 config 模型采样率覆盖修复 | 根因=无 config 时 sr 默认 48k、40k/32k 被推 1.2×/1.5× 偏大 upp；修复=vits.py sr 覆盖分支+RealtimeVC model_sr 参数+GUI 采样率下拉；40k/48k/32k 自检+回归全 PASS | 与实时废弃同源：大量采样率类补丁 |
| `_diag/gf_gui_model_precheck.md` | GUI 模型加载失败友好报错+轻量预检 | 根因=f0D48k 判别器底模被列入模型下拉→KeyError enc_p.emb_phone.weight 裸抛；修复=ModelLoadError+_probe_synth_like 轻量预检（load_pth_lazy 只读键不物化）+中文文案；19 项断言全 PASS | 无冲突 |
| `_diag/gf_dev_resample_splice.md` | 设备侧 40k "奇怪声音"根因与修复（块边界瞬态/时间回绕） | 根因=_SPLICE 覆盖复制使每块头 N 样本=上块尾逐点复制（时间回绕伪影，native 内容重复检测 diffmax=0）；修复=交叉淡化（仅 40k/32k，48k 逐位零改动）；前后差分：内容重复 0→11852、边界连续性逐位保持；**判定 Lead 旧指标 diff=17553 应废弃（错位窗口度量的是信号斜率）** | 与 README 的 20+ 轮补丁链呼应：这是其中一轮；也说明早期"验证口径不可信" |
| `_diag/gd_webui_e2e.md` | **待补** | | |
| `_diag/gd_packaging_recheck.md` | **待补** | | |
| `_diag/gf_rt_silence_gate.md` | **待补** | | |
| `_diag/gf_rt_vad_statemachine.md` | **待补** | | |
| `_diag/gf_rt_gui_silence_ctrl.md` | **待补** | | |
| `_diag/gf_rt_baseline_tmp.md` | **待补** | | |
| `_diag/gf_rt_incr_cache.md` | **待补** | | |
| `_diag/gf_rt_blocksize.md` | **待补** | | |
| `_diag/gf_rt_noise_floor.md` | **待补** | | |
| `_diag/gf_rt_ptt_vad.md` | **待补** | | |

## 六、2026-09-realtime-unverified（0/1）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `README.md` | **待补** | | |

## 七、historical（0/4）

| 相对路径 | 一句话定位 | 关键数字/结论/状态 | 冲突线索 |
|---|---|---|---|
| `dec搬运修复方案.md` | **待补** | | |
| `P2_dec_batch_design.md` | **待补** | | |
| `重构需求与实现计划.md` | **待补** | | |
| `重构验收.md` | **待补** | | |

---

## 摘要段（基于已读 25 个 md）

### A. 历史演进主线（pre-1.0 规划 → 交付 → 性能 → 实时）

1. **移植/交付阶段**（验收报告 09-18 收口）：完成 RVC 去 CUDA/PyTorch 移植（Vulkan 引擎 rvc_core.dll 7 算子、纯 numpy 运行时 40 模块、torch 对照误差 1e-7~6e-4 级），10 套件全 PASS，P0-P3 补齐（实时 GUI/权重常驻/IVF 索引/训练参数化/CI/bat）。
2. **性能基线阶段**（09-20/21）：立基线 A-G 全测量——"12 倍"构成=搬运 44% + CPU 回退/同步 50%，GPU 真忙仅 8%；四项分类与"12 倍真凶"结论定案；立 RTF 目标（12s pm≤5s / 150s pm≤60s / 150s rmvpe≤100s）。
3. **音质修复（F 线）**：F1 禁池止血→F2 哨兵定位→F3 填零修复→F4 mel 门禁（0.65 阻塞定位为双重参数误用：slice_length=10 + rms_mix_rate=0.0；正确参数 rms=1.0/prot=0.33 后 mel 0.81-0.90 全段过）→F5 等用户听感。
4. **性能优化（P/T 线）**：T1.2 gan1 切换崩溃修复 → T1.3 staging 批量化 → T1.1 dec 超限从"Python 侧无解"演进为 engine buffer 子视图绑定并 **Step0-5 全部完成**（12s 搬运 2.92GB→177.2MB、wall 6.5s→3.34s；150s pm 52.08s）→ 四问题攻坚（09-25）后 12s pm~2.1s、178s 20.8s RTF~0.117、搬运 37.6MB——**RTF 目标远超达成**（原目标 12s≤5s，实际 2.1s）。
5. **实时阶段（T52/P0 → 废弃）**：早期验收标注"实时 GUI 完成"，其后历经 20+ 轮补丁（采样率错配→相位→补零→静音门→噪声地板→PTT/VAD→SOA/sinc 重采样），2026-09-27 整体废弃归档，结论为架构性缺陷（见 B）。

### B. 实时为何被归档（deprecated vs unverified 区别与结论）

- **deprecated（废弃）**：旧实时实现（realtime.py/realtime_gui.py + _diag 全量诊断产物）于 2026-09-27 整体废弃。四大原因：①20+ 轮补丁但从未整体重设计架构（"离线骨架套实时壳"）；②验证方法不可信（早期头号结论被推翻多次）；③用户决定性观察=文件路径接近正常、设备路径全噪声→最终根因=输出重采样 np.interp（40k→48k）无抗混叠引入高频镜像（8d877e7 修复，但这只是补丁链最后一层，暴露重采样质量从未在设计期考虑）；④范式缺陷（无 f0 滚动缓存、无 SOLA 余量、固定 64 样本拼接）。翻旧码：`git checkout 8d877e7 -- runtime/realtime*.py`。重写计划=docs/参考/06-实时流式推理规格.md（自包含）。
- **unverified（未验证）**：`2026-09-realtime-unverified/` 含另一套 realtime.py/realtime_gui.py/tests_rt2.py/_diag/rt2_accept.py——推测为重写或另一条未完成验证的实时实现（**待读 README 确认**）；与 deprecated 的区别 = deprecated 有完整诊断历史但结论被推翻/废弃，unverified 是未达到验证门槛的候选实现。
- **核心教训**（README §4，供重写参考）：重采样必须抗混叠（禁 np.interp 做采样率转换）；验证必须设 seed+真人人声+对照组；块边界是设计问题不是修补问题；先读原版机制（docs_参考/03）再实现；用户实测为最终验收。

### C. 冲突候选清单（跨文件不一致，标注谁可能对）

1. **T1.1 完成态冲突（最重要）**：RESTORE-压缩后恢复.md（09-22）称 T1.1 Python 侧已回退、RTF 未达标（12s 6.5s/150s 93.9s）；而 T1.1-引擎grid分段.md（09-23）称 Step0-5 全部完成（12s 3.34s/150s 52.08s/搬运 177.2MB）。→ **T1.1-引擎grid分段.md 对**（时间在后且为执行终稿，含 F4 门禁与 10 套件实测）。
2. **12s pm 终值序列**：14.6s（基线）→ 6.5s（09-22）→ 3.34s（T1.1 后）→ ~2.1s（09-25 优化主线四问题）。→ 优化主线计划.md 的 ~2.1s 为最新权威；各值非矛盾是阶段演进。
3. **150s pm 目标口径**：优化计划-v1/主线目标写 ≤60s，T1.1 文档验收写 <75s、实测 52.08s；外层目标文档（交接文档 §7）另写完整档 RTF<5。→ 52.08s 同时满足两口径；目标口径不一致仅为文档间未同步。
4. **R4 训练复验 loss**：双后端架构调整=R4 24 步 gen loss -94.2%；验收报告/音质计划=历史 -96%（24 步）；同为 24 步但数值不同。→ 可能为不同模型/seed/口径（-94.2% 是 R4 隔离复跑实测，较可信；-96% 为早期冒烟历史）。
5. **底模大小**：交接文档 v1.0 表 72.0/136.3MB vs 审阅意见 M2 实测 75.4/142.9MB vs 双后端架构调整 R3 盘面 75.4/142.9MB。→ 75.4/142.9MB 对（M2 与 R3 双实证），72.0/136.3 为修订前旧值。
6. **178s/RTF 演进**：RESTORE=291.66s（RTF1.64，负载 65%）→ 交接文档 v1.1=178s→22.34s（RTF≈0.125）→ 优化主线=178s≈20.8s（RTF~0.117）。→ 互相不矛盾（时间持续优化）；优化主线 20.8s 最新。注意交接文档 R7 的 22.34s 与主线 20.8s 差 7%，可能为环境/负载差异，非错误。
7. **实时块大小假设**：docs_参考/02 主张"0.5s 偏小、应评估 1.0s"；docs_风险/03 C 结论（09-27 实测）称 1.0s 与 0.5s 输出无变化、假设作废。→ 03 的实测结论对（文档内部自推翻）。
8. **12s pm 搬运字节**：优化计划-v1/T1.1 文档 2.92GB（up1.28/dn1.64）；优化主线基准重跑 2.66GB→37.6MB（-70x）。→ 2.66GB 可能是 09-25 基准重跑口径（含更多统计维度）；两者可能口径不同（哪些级计入），37.6MB 为最新终态对。
9. **性能验收口径**：Vulkan性能优化计划.md（早期蓝图）验收"GPU 利用率 ≥30% 持续、150s<1.5min、2s pm ≤2s"；T1.1 后 150s 52.08s<1.5min、GPU 占用未在主线再报"长时间≥30%"——早期验收标准是否逐项最终确认存疑（？），但端到端极限（RTF 0.117）远超"CUDA 1.5 倍内"原始目标。

---

## 待办/待补

- [ ] 读 `2026-09-realtime-deprecated\_diag\` 剩余 10 个 md（gd_webui_e2e/gd_packaging_recheck/gf_rt_silence_gate/gf_rt_vad_statemachine/gf_rt_gui_silence_ctrl/gf_rt_baseline_tmp/gf_rt_incr_cache/gf_rt_blocksize/gf_rt_noise_floor/gf_rt_ptt_vad）
- [ ] 读 `2026-09-realtime-unverified\README.md`（确认 unverified 与 deprecated 的真实关系）
- [ ] 读 `historical\` 4 个 md（dec搬运修复方案/P2_dec_batch_design/重构需求与实现计划/重构验收）
- [ ] 补全《二级：deprecated vs unverified》结论（现为推测，待 README 定稿）
- [ ] 全量完成后将本文件作为交付物（present）并回传父代理

*生成：2026-09-30 ｜ 已读 25/47 ｜ 第二次写入（父代理指示）*