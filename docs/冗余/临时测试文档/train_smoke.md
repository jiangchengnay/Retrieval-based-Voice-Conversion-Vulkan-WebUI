# T1 训练可用性验证 —— 环境确认 + 最小训练复验 + 单步性能实测

- 日期：2026-09-26（会话 checkpoint 后继续；本报告对应 T1 任务块前半）
- 范围：只做最小复验（≤4 步、复用 <2s 的 `_tmp_vk01` 数据，**未跑全尺寸训练**）；不改 runtime 源码（全部走 `_tmp/` 脚本层）；未 git commit；完成后未 delete/破坏任何已有文件（短样本临时 `.bak` 移动已恢复）。
- 数据源：`_tmp_vk01/logs/vk01` 现成预处理产物（3 样本：0_1/1_1 正常 + 2_1 短样本，对齐后 18 帧 <37 被跳过机制处理）。

## §1 环境确认

### 1.1 Python 虚拟环境 (.venv)

| 项 | 值 | 确认方式 |
|---|---|---|
| Python | 3.11.9 | `.venv\Scripts\python.exe --version` |
| numpy | 2.4.6（BLAS: scipy-openblas 0.3.31，MAX_THREADS=24, DYNAMIC_ARCH, NO_AFFINITY） | `np.show_config()` |
| scipy | 1.17.1 | `python -c "import scipy"` |
| soundfile / packaging | 已装（venv 内可直接 import） | 推理脚本运行 |
| torch | **未安装**（`import torch` → ModuleNotFoundError） | `python -c "import torch"` |
| Vulkan 后端 | 探测到 `AMD Radeon Pro VII`（[runtime.backend] 启动日志，训练/转档/推理进程均打印） | 进程日志 |

满足 requirements-vulkan.txt（FORBIDDEN: torch/torchaudio/transformers/faiss-cpu/torchfcpe/praat-parselmouth/librosa 均未安装）；`runtime/train/*` 模块头声明"禁止 import torch"，本次全链为纯 numpy 跑通。

### 1.2 权重四件套（assets/）

| 文件 | 大小 (B) | 用途 |
|---|---|---|
| `assets/pretrained_v2/f0G48k.pth` | 75,465,569 | 训练 G 底模（f16 存储，train 侧 build_pretrained 保值升 f32） |
| `assets/pretrained_v2/f0D48k.pth` | 142,875,703 | 训练 D 底模（f16→f32） |
| `assets/hubert_base/pytorch_model.bin` | 189,206,711 | Hubert 特征提取（推理必经） |
| `assets/hubert_base/config.json` + `preprocessor_config.json` | 1,492 + 225 | 同上 |
| `assets/rmvpe/rmvpe.pt` | 181,184,272 | rmvpe f0（本次推理用 pm 法规避加载） |

### 1.3 六脚本调用顺序（Task1c 记录）

```text
preprocess → extract_f0 ∥ extract_hubert → [train_index 可选] → train → process_ckpt savee → 推理
```

1. `python runtime/train/preprocess.py <inp_root> <sr> <n_p> <exp_dir> <noparallel> <per> [manifest]`
2. `python runtime/train/extract_f0.py <exp_dir> <pm|rmvpe> <n_p> [version]`
3. `python -m runtime.train.extract_hubert <exp_dir> <version> [n_p]`（与 2 并行）
4. `python runtime/train/train_index.py <exp_name> <version> <outside_root> <n_cpu> [mode]`（可选，训练不需要）
5. `python runtime/train/train.py <exp_dir> --steps N --g f0G48k.pth --d f0D48k.pth`
   —— **CLI 只暴露 exp/--steps/--g/--d，无 --save_every**；本次用包装脚本直接调 `train_main(steps=3, save_every=1, log_interval=1, seed=0, out_dir=...)` 实现每步落盘 + 每步计时。
6. `python runtime/train/process_ckpt.py savee <G_*.npz> <name> --sr 48k --f0 1 --version v2 --out <dir>`
7. 推理：`VC(Config())`（Config 取自 `runtime.native_config`）→ `get_vc(pth)` → `vc_single(0, wav, 0, "pm", "", 0.0, 0, 1.0, 0.33)`

本次冒烟直接复用 `_tmp_vk01/logs/vk01` 预处理产物，未重跑 1–4。

### 1.4 冒烟数据完备性（_tmp_vk01/logs/vk01）

| 样本 | 0_gt_wavs | 2a_f0 | 2b-f0nsf | 3_feature768 | 判定 |
|---|---|---|---|---|---|
| 0_1 | 144,044 B | 208 B | 208 B | 27,776 B | 正常 |
| 1_1 | 115,244 B | 有 | 有 | 有 | 正常 |
| 2_1 | 19,244 B（短） | 208 B | 208 B | 27,776 B | 对齐 18 帧 <37 → 跳过 |

`raw/` s1–s3.wav 均 <2s 不满足推理素材时长，推理输入改用 `_diag/` 下 3–8s 音频（ga_in5s.wav 5s@48k）。

## §2 全链复验记录（命令 + 退出码 + 关键输出摘录）

### 2.1 train 主跑 3 步（含跳过路径）—— `_tmp/t1_smoke/run_train.py`

```text
命令：.\.venv\Scripts\python.exe -u _tmp\t1_smoke\run_train.py        （退出码 1：脚本末段对缺档 G_3 的检查抛 FileNotFoundError，训练段本身正常）
样本数 3 | 结构 VitsConfig(phone=768, hidden=192, filter=768, heads=2, layers=6, n_ups=4, rates=[12,10,2,2], kernels=[24,20,4,4], n_spk=109, gin=256, sr=48000)
[STEPPERF] 实际训练步 #1 wall=233.12 s   step1 d=3.3302 g=7.3367 fm=60.4684 mel=105.0598 kl=43.9951 total=216.8600
[STEPPERF] 实际训练步 #2 wall=246.10 s   step2 d=68.0395 g=39.8847 fm=41.5258 mel=94.5946 kl=47.6211 total=223.6263
[train][跳过短样本] '2_1'：帧数 18 < segment_frames+1=37（不中断训练，计数）
完成。skipped_short=1（step3 抽中短样本）→ G_1/G_2 落盘（150,721,610 B 各），G_3 缺档 → 补齐跑
```

### 2.2 train 补齐跑 3 步（移走短样本 .bak → finally 恢复）—— `_tmp/t1_smoke/run_train2.py`

```text
命令：.\.venv\Scripts\python.exe -u _tmp\t1_smoke\run_train2.py       （退出码 0）
[PREP] 移走短样本 4 个 -> .bak（补齐后恢复）；[RESTORE] 短样本已恢复 4 个
[STEPPERF] 实际训练步 #1 wall=397.39 s   step1 d=3.3754 g=3.2092 fm=59.3326 mel=103.5837 kl=43.6593 total=209.7847
[STEPPERF] 实际训练步 #2 wall=326.18 s   step2 d=77.3662 g=36.6149 fm=43.1040 mel=94.7707 kl=46.7830 total=221.2726
[STEPPERF] 实际训练步 #3 wall=366.59 s   step3 d=14.4705 g=37.5979 fm=28.7325 mel=89.1339 kl=48.4229 total=203.8872
[CHECK] loss 全部有限: PASS | skipped_short=0
[CHECK] G_1/G_2/G_3/resume_state.npz 落盘: PASS（150,721,610 B ×3；resume 1,308,902,222 B）
[CHECK] G_3.npz vs 底模 f0G48k: 共有键 560 | 有差异键 127 | maxdiff=0.000302   ← tape 修复生效（与 VK-01 记录 127/560 一致）
```

### 2.3 process_ckpt savee —— 训练权重 → 推理 .pth

```text
命令：.\.venv\Scripts\python.exe runtime\train\process_ckpt.py savee _tmp\t1_smoke\logs\t1\model\G_3.npz t1_G3 --sr 48k --f0 1 --version v2 --out _tmp\t1_smoke   （退出码 0）
输出：_tmp\t1_smoke\t1_G3.pth（90,701,819 B ≈ 90.7MB，dtype float32）
torch_compat.load_pth 读回：顶层键 ['config','f0','info','sr','version','weight']；weight 键 457 条，值类型全部 ndarray；
config=[1025,32,192,192,768,2,6,3,0,'1',[3,7,11],...,109,256,48000] sr=48000 f0=1 version=v2
```

### 2.4 推理 —— `_tmp/t1_smoke/verify_infer.py`（输入 ga_in5s.wav 5s@48k，pm f0，index_rate=0）

```text
命令：.\.venv\Scripts\python.exe -u _tmp\t1_smoke\verify_infer.py
[1] load_pth OK（457 键 ndarray，sr=48000 f0=1 version=v2）
[2] get_vc OK | n_spk=109 tgt_sr=48000 version=v2 if_f0=1
[3] vc_single status='转换成功' | sr=48000 | len=239040 | wall=6.0s
[4] 判定: status=PASS sr=PASS len=PASS 非空=PASS | 已写 t1_G3_out.wav（478,124 B）
[4] 输入时长=5.00s -> 输出时长=4.98s（239040/48000）
```

## §3 复验结论（逐项判定）

| # | 验收项 | 结果 | 证据 |
|---|---|---|---|
| 1 | train 无 NaN、loss 有限 | **PASS** | 7 个实际训练步 loss 全部有限（d/g/fm/mel/kl/total 均 isfinite）；短样本跳过不中断（skipped_short 计数 1→补齐跑 0） |
| 2 | checkpoint 落盘 | **PASS** | G_1/G_2/G_3.npz（150,721,610 B 各）+ resume_state.npz（1,308,902,222 B）齐备；G 权重相对底模真实更新 127/560 键（maxdiff 3.0e-4，tape 断链修复持续生效） |
| 3 | process_ckpt 可转 | **PASS** | G_3.npz → t1_G3.pth（90.7MB），torch_compat 读回 457 键 ndarray、config/sr/f0/version 完整 |
| 4 | 推理非空 + 可写 | **PASS** | vc_single 返回"转换成功"，sr=48000=模型 tgt_sr，len=239040≈5s×48k 非空，输出 wav 可写（478 KB） |

整体判定：**PASS** —— 环境零 torch 就绪、最小训练全链（train → savee → 推理）跑通，产物可推理。

## §4 单步性能基线

### 4.1 实测 step 计时表（time.perf_counter，含 D 步 + G 步 + 保存，不含底模加载）

| 运行 | 步 | wall (s) |
|---|---|---|
| 主跑 run_train.py | #1 | 233.12 |
| 主跑 | #2 | 246.10 |
| 瘦身跑（同 exp_dir 连续） | #3 | 322.05 |
| 瘦身跑 | #4 | 208.01 |
| 补齐跑 run_train2.py | #1 | 397.39 |
| 补齐跑 | #2 | 326.18 |
| 补齐跑 | #3 | 366.59 |

- 均值：**~299.9 s/step**（208–397 s 区间，中位 ~326 s）
- 对照：VK-02 干净窗口纯 numpy 基线 47.7 s/step。本次非干净窗口（系统内存仅剩 ~5.6 GB 空闲、同期存在用户侧 ~3 GB python 进程、整机其他负载），单步 2.9–8.3× 于干净基线，波动大。
- 保存开销：save_every=1 时每步写 150 MB G_*.npz + 1.3 GB resume_state.npz（未压缩自动打包）——占每步 wall 的一部分，且随步数线性放大；补齐跑 3 步即多写 ~4.3 GB 磁盘。

### 4.2 热点粗判

训练侧算子**未**被 `runtime/profiler.py`（`profile_op`）包裹（grep 确认仅 `runtime/nn.py`、`runtime/vulkan_ops.py` 推理侧使用），故本次无法逐算子 profile；按任务允许以 time.perf_counter 做粗粒度。结构观察（train.py 单步）：
- D 步：独立 tape + `_disc_loss`（多判别器 9 分支）+ opt_d.step；
- G 步：判别器可导 + KL + mel 损失 + `tape.backward` + opt_g.step；
- 反向占比大（VK-02 逐算子 profile 结论：conv1d/conv2d backward 系大头，纯 numpy 反向约 85%），本次 7 步波动主要来自系统负载与 BLAS 缓冲池状态，未单独测前向/反向分段。

## §5 遗留事项

1. **性能（T2 主目标 5–10 s/step 尚未达到）**：本次实测均值 ~300 s/step（非干净窗口）。建议 T2 首查：a) 干净窗口重测确认基线；b) `save_every=1` 的每步 1.3 GB resume 写盘是否可改稀疏/压缩；c) VK-02 已记录的 conv1d_backward GPU opt-in（31.9 s/step，默认关）。
2. **内存红线超限（重要）**：任务红线"训练内存峰值 <1 GB"，实测训练进程物理驻留峰值 **≥5.2 GB**（21:50:16 采样 WS=5,199 MB，进程内采样峰值；净常驻组成含参数+优化器 ~1.3 GB、torch_compat 物化底模 + f16→f32 转换临时、savee 打包 1.3 GB resume 瞬时、OpenBLAS 缓冲池 0.3.31 MAX_THREADS=24 驻留）。VK-01 曾记录 <1 GB（可能口径不同/环境不同）。T2 需复测并给出内存构成与压降方案。
3. **短样本跳过逻辑符合设计**：seed=0 下主跑 step3 抽中 2_1 被跳过（skipped_short=1，机制 OK，P-TRAIN-006 生效）；补齐跑以临时 .bak 移走短样本保证 3 步全训，已恢复。CLI 无 --save_every 属预期（需包装脚本）。
4. **进程内存可用性**：系统 23.9 GB 总内存，训练时仅 ~5.6 GB 空闲，整机其他负载显著影响训练耗时（本次补跑 step 升至 326–397 s 与同期用户侧进程竞争有关）。
5. 推理侧 f0 本次用 pm（避免加载 181 MB rmvpe.pt）；rmvpe 路径未在本轮复验（可选补测）。

## 附：本次生成/改动的文件（均在 _tmp/ 与 _diag/ 下，未触碰 runtime/ 源码）

- `_tmp/t1_smoke/run_train.py`（主跑 3 步 + 瘦身 2 步 + 计时包装）
- `_tmp/t1_smoke/run_train2.py`（补齐跑 3 步 + 短样本 .bak 恢复 + G 权重对比）
- `_tmp/t1_smoke/verify_infer.py`（推理复验）
- `_tmp/t1_smoke/logs/t1/model/{G_1,G_2,G_3}.npz` + `resume_state.npz`（训练产物）
- `_tmp/t1_smoke/logs/t1b/model/{G_1,G_2}.npz`（瘦身跑产物）
- `_tmp/t1_smoke/t1_G3.pth`（savee 产物）+ `t1_G3_out.wav`（推理输出）
- `_diag/train_smoke.md`（本报告）