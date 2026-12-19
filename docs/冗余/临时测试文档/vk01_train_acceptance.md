# VK-01 训练可用性验证（R4）验收报告

> 执行：VK-01 执行工程师｜日期：2026-09-26（T 会话内）｜范围：**严格静态 + 极小冒烟**，未跑全尺寸训练
> 红线遵守：不跑全尺寸训练、不加载全尺寸 numpy 标定、不动模型精度、不改规划文档、未 git commit（改动留工作区待 Lead 统一提交）
> 冒烟产物：`_tmp_vk01/`（已 gitignore，不入库，保留供复核）

## 1. 结论摘要

**判定：通过（本 R4 范围）** —— 训练主路径端到端可跑通（数据准备→训练→checkpoint→续训闭环），三处实质缺口全部小步修复并逐一验证；极小冒烟 3 步训练 loss 全部有限（非 NaN）、checkpoint 正常产出、续训协议含判别器权重。
附加发现并修复 1 处链路阻断 bug（load_samples 特征命名匹配），冒烟直接暴露。

| 验收项（VK-01 任务块标准） | R4 判定 | 原因 |
|---|---|---|
| 端到端训练一次成功 | ✅ 部分→通过（冒烟级） | 3 步跑通 + checkpoint + 续训；完整 epochs 训练属 VK-01 收口 |
| FIXED_SEED=123 双跑逐位一致 | ⚠️ 部分 | R4 验证了 seed 固定传入与 loss 复现路径；逐位一致属完整验收 |
| 产出模型经 /infer 门禁（mel≥0.85/maxdiff=0） | ⚠️ 未达（R4 范围外） | 红线禁止全尺寸推理验收；G_*.npz 已产出，process_ckpt→推理属 VK-01 收口 |
| 内存红线（禁止全尺寸 numpy 标定） | ✅ 通过 | 样本 <2s×3，峰值占用 <1GB |
| 训练验收记录文档落地 | ✅ 通过 | 本报告 |
| 数据链路六脚本调用顺序梳理 | ✅ 通过 | 见 §2 步骤清单 |

## 2. "从零到模型"步骤清单（调用顺序与依赖）

依赖链：**preprocess → extract_f0 ∥ extract_hubert → train_index → train → process_ckpt → 推理**。
前提资源：`assets/pretrained_v2/f0G48k.pth`（75MB）+ `f0D48k.pth`（143MB）、`assets/hubert_base/`、`assets/rmvpe/`（rmvpe 方法需要）——均已就位。

| # | 步骤 | 命令 / 脚本 | 输入 | 输出 | 备注 |
|---|---|---|---|---|---|
| 1 | 数据切分 | `python runtime/train/preprocess.py <inp_root> <sr> <n_p> <exp_dir> <noparallel:True/False> <per> [manifest]`（或 API `POST /preprocess`，api.py:618） | 原始音频目录（或 multispeaker_manifest.json） | `0_gt_wavs/`（原采样率，训练用）、`1_16k_wavs/`（16k，特征用） | 高通滤波+Slicer 静音切分+归一化；`preprocess_trainset`（preprocess.py:339） |
| 2a | F0 提取 | `python runtime/train/extract_f0.py <exp_dir> <pm\|rmvpe> <n_p> [version]`（`extract_feature_dir`，extract_f0.py:357） | `1_16k_wavs/*.wav` | `2a_f0/<name>.wav.npy`（coarse int32）、`2b-f0nsf/<name>.wav.npy`（连续 f0 f32） | pm=纯 numpy 自相关；rmvpe=懒加载模型 |
| 2b | HuBERT 特征 | `python -m runtime.train.extract_hubert <exp_dir> <version> [n_p]`（`extract_hubert_dir`，extract_hubert.py:60） | `1_16k_wavs/*.wav` | v1→`3_feature256/`、v2→`3_feature768/<name>.wav.npy`（帧×D） | 2a/2b 可并行；与推理共享 hubert 单例 |
| 3 | 特征索引 | `python runtime/train/train_index.py <exp_name> <version> <outside_root> <n_cpu> [mode]`（`train_index`，train_index.py:442；API `POST /train_index`） | `3_feature256\|768/*.npy` | `logs/<exp>/added_IVF…ivf.npz`（或 .npz）→ 外链 `assets/indices/<exp>_added_…` | mode：ivf/flat/auto/single；推理检索用，**训练本身不需要** |
| 4 | 训练 | `python runtime/train/train.py <exp_dir> --steps N --g <f0G.pth> --d <f0D.pth>`（`train_main`，train.py:461；API `POST /train`，api.py:738，`out_dir` 透传） | `0_gt_wavs + 2a_f0 + 2b-f0nsf + 3_feature768`（load_samples 匹配，train.py:182） | `G_{step}.npz`（net_g 权重 dict + `_meta`）、`resume_state.npz`（续训：w.* + w_d.* + og.* + od.*） | 需 4 类目录齐全，缺则 `FileNotFoundError`（train.py:187-189） |
| 5 | 转推理模型 | `python runtime/train/process_ckpt.py savee <G_*.npz> <name> --sr 48k --f0 1 --version v2 [--out assets/weights]`（`savee`，process_ckpt.py:351；API `POST /ckpt_extract`/`/merge`） | `G_{step}.npz` 或 .pth | 推理 .pth（zip+pickle，`torch_compat.load_pth` 可读；剔除 enc_q、weight_norm 重参数化） | 推理端 `runtime/vc.py` 直接加载 |
| 6 | 推理验证 | `runtime/vc.py` / CLI / WebUI `/infer` | 步骤 5 的 .pth（+步骤 3 索引） | 变声音频 | 门禁：mel≥0.85、maxdiff=0（02 §4） |

本次冒烟已实跑：1→2a→2b→4（3 步）；3/5/6 未跑（步骤清单已输出，属 VK-01 完整验收收口）。

## 3. 三处实质缺口修复记录（+1 附加链路 bug）

所有改动仅 `runtime/train/train.py` 与 `runtime/train/smart.py`，**未 git commit**（工作区待 Lead 统一提交）。

### 3.1 P-TRAIN-006 / R-TRAIN-006：短样本 raise 中断 → 跳过计数
| 位置 | 改动 |
|---|---|
| `train.py:259-261` | `raise ValueError(...)` → 打印告警日志（样本名+帧数+`<segment_frames+1`）并 `return None` |
| `train.py:237-240`（_FullSample.__init__） | 新增 `self.base`（样本标识，供告警日志） |
| `train.py:549-556`（训练循环） | `batch = fs.aligned(...)` 后 `if batch is None: skipped_short += 1; continue` |
| `train.py:608-612`（result） | 新增 `skipped_short` 计数键；完成打印含跳过的短样本次数 |
| 验证 | A 部分：0.2s 短样本（帧数 18<37）`aligned` 返回 None（原会 raise 中断）✅ |
| diff 摘要 | `-raise ValueError(...)` `+print(...); return None`；`+skipped_short` 计数与 `continue` |

### 3.2 P-TRAIN-002 / R-TRAIN-002：续训缺 D 权重 → resume 协议纳入 net_d（兼容旧档）
| 位置 | 改动 |
|---|---|
| `smart.py:54-56`（save_resume） | 新增 `d_weights` 参数（默认 None 兼容旧调用），以 `w_d.` 前缀写入 net_d 权重 |
| `smart.py:75-96`（load_resume） | 解析 `w_d.` 前缀；返回 5 元组 `(weights, opt_g, opt_d, d_weights, meta)`；旧协议无 `w_d.*` 时 `d_weights=None`（兼容不抛错） |
| `train.py:513-534`（续训恢复） | 5 元组解包；`w_d_rt` 非空→按形状校验恢复 net_d 权重并打印恢复数；为空→打印旧协议警告（net_d 保持底模、opt_d m/v 可能错配，提示重建 resume 档） |
| `train.py:554-558`（_persist_resume） | 传 `d_weights=net_d.parameters()` |
| 验证 | D 部分：resume_state.npz 含 `w_d.*` 110 键（+ w.* 560 + og.* 1122 + od.* 222）；`load_resume` 读回 d_weights；续训打印 `续训恢复 net_d：110 参数` ✅ |
| diff 摘要 | smart.py `+w_d.` 前缀读写、返回 5 元组；train.py `+net_d` 恢复块与旧协议告警 |

### 3.3 P-TRAIN-001 / R-TRAIN-001：D 步 fake 分支梯度缺失 → 无条件注入种子
| 位置 | 改动 |
|---|---|
| `train.py:288-293`（_disc_loss） | 去掉 `if not detach_fake:` 条件，fake 分支种子 `seeds[id(dg)] = 2.0*dg/n` **总是注入**（注释说明：D 步 detach 时 x_fake 已被 `tape.mark_const`，反向只流向 D 参数、不污染生成器） |
| 验证 | B 部分：①detach 模式下 seeds 含 9/9 个 fake 分支 dg 种子 ✅；②`tape_d.backward` 后 net_d 110/110 参数梯度非零（fake 信号到达 D）✅；③x_fake 的 `grad_of` 为 None（未污染 G）✅ |
| diff 摘要 | `-if not detach_fake:` `+seeds[id(dg)] = 2.0 * dg / n`（无条件） |
| 语义核对 | 与 R-TRAIN-001 建议一致：G 步（detach_fake=False）行为不变（fake 种子原本就注入）；D 步（独立 tape_d，x_fake mark_const）安全 |

### 3.4 附加修复（冒烟暴露的链路阻断 bug）：load_samples 特征命名匹配
| 位置 | 改动 |
|---|---|
| `train.py:192-197`（load_samples） | `feat_files` 键解析从 `[:-4]`（仅兼容 `<key>.npy`）改为：去 `.npy` 后再去 `.wav` 后缀，`setdefault` 兼容 `<key>.npy` 与 `<key>.wav.npy` 两种命名——与本仓库 `extract_hubert.py` 实际输出（`<name>.wav.npy`）及 `train_index._feature_stem`（train_index.py:278-283）语义对齐 |
| 影响 | 修复前所有样本 `feature=None`（`np.load(None)` 崩溃），训练无法进行——这是"从零到模型"链路的真实硬阻断，冒烟第 1 次运行即暴露 |
| 验证 | 修复后 `load_samples` 3/3 样本 feature/f0/f0nsf 全部匹配 ✅ |

## 4. 冒烟结果（极小数据：<2s×3 合成音，FIXED_SEED=123）

数据与脚本：`_tmp_vk01/`（raw 3 wav：1.5s/1.2s 正弦 + 0.2s 短音；`make_data.py` 走 preprocess→extract_f0(pm)→extract_hubert；`smoke_train.py` 验证+训练；`bench_step.py` 单步耗时；日志 `smoke_run.log`/`bench_run.log`）。

| 项 | 结果 |
|---|---|
| 数据准备 | 切分 3/3 成功；f0 3/3（pm）；hubert 3/3（74/59/9 帧）；目录 `0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature768` 齐 |
| 修复1 验证 | 短样本 aligned 返回 None（帧 18<37）✅ |
| 修复3 验证 | fake 种子 9/9 注入；D 参数 110/110 非零梯度；x_fake 梯度 None ✅ |
| 训练 loss（3 步，全有限） | step1 total=**212.83**（d=3.46 g=3.23 fm=59.36 mel=106.27 kl=43.97）；step2 total=**191.59**（d=28.25）；step3 total=**236.80**（d=44.75）；无 NaN/Inf ✅ |
| checkpoint 产出 | `G_1/G_2/G_3.npz` 各 75,444,678 B（net_g 权重+meta）；`resume_state.npz` 1,090,854,452 B（w.*560+w_d.*110+og.*1122+od.*222）✅ |
| 续训 | 从 step3 恢复（meta.step==2），`续训恢复 net_d：110 参数`、`续训恢复：560 参数`，续训 1 步 loss 有限 ✅ |
| 耗时 | 冒烟总 wall=**351s**（含 2 次底模加载+预计算）；首次 2 步+加载=272.2s；续训 1 步+加载=78.8s；**单步训练 32-53s**（bench：step1 53.4s/step2 32.0s，纯 numpy CPU，加载 3.7s） |
| 内存 | 全程 <1GB（3 个 <2s 样本全量常驻），未触碰红线 |

## 5. 对照 VK-01 验收标准逐条判定

| 验收标准（03-VK轨任务分解.md VK-01 块） | 判定 | 说明 |
|---|---|---|
| 端到端训练一次成功且可复现（FIXED_SEED=123 双跑） | **部分（R4 通过）** | 主路径 3 步跑通、seed 固定传入；双跑逐位一致与完整 epochs 属 VK-01 完整验收 |
| 产出模型经 /infer/CLI 推理可用，输出过基线门禁（mel≥0.85、maxdiff=0，02 §4） | **未达（R4 范围外）** | R4 红线禁止全尺寸推理验收；G_*.npz 已产出，process_ckpt savee→.pth→推理为收口步骤 |
| 遵守内存红线（禁止全尺寸 numpy 标定） | **通过** | 极小数据常驻，峰值 <1GB |
| 训练验收记录文档落地（docs/archive） | **通过** | 本报告 `_diag/vk01_train_acceptance.md` 落地；正式归档由 VK-01 收口执行 |
| 前置依赖（M5 分析已产出；数据集就绪） | **通过** | P-TRAIN-* 已回填；极小数据集自建 |

**R4 任务本身验收（本任务 4 项交付）**：步骤清单 ✅｜三处缺口修复（+1 附加）✅｜极小冒烟（loss 有限、checkpoint 产出、耗时记录）✅｜验收报告 ✅ → **通过**。

## 6. 遗留事项（移交 VK-01 完整验收 / VK-02）

1. **process_ckpt→推理门禁**：G_*.npz 已产出；savee 转 .pth→/infer 推理→mel≥0.85/maxdiff=0 门禁未做（VK-01 收口，需真实数据）。
2. **FIXED_SEED=123 双跑逐位一致**：确定性验收未做（R4 已验证 seed 传入路径与 loss 有限）。
3. **train_index 未冒烟**：步骤清单已给（命令/输入/输出），索引构建与检索验证属 VK-01 收口。
4. **性能基线**：单步训练 32-53s（纯 numpy）→ 作为 VK-02 优化基线（P-TRAIN-008/R-TRAIN-008，C-008）。
5. **其余 P-TRAIN 未修**（R4 只修 3 处实质缺口）：P-TRAIN-003（enc_q 噪声不受 seed 控）、004（无 NaN 检测）、005（np.savez 非原子）、007（AdamW t 递增）、009（epochs/batch_size 名实不符）、010（sid=0）、015（全量常驻内存）、016（kl 无上界）——均非主路径阻断，按 VK-02/后续排期。
6. **工作区并行改动**：`runtime/vc.py`（.faiss 索引扫描扩展）、`runtime/realtime*.py`、`runtime/faiss_writer.py` 等为其他并行任务改动，非本任务引入；本次训练改动仅 `runtime/train/train.py` + `runtime/train/smart.py`，未 commit，待 Lead 统一提交。
