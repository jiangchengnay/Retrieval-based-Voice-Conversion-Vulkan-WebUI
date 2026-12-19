# VK-01 收口验证报告（vk01_acceptance_closeout）

> 执行：VK-01 执行工程师｜日期：2026-09-26（T 会话）｜范围：VK-01 验收标准三项遗留
> 红线遵守：不跑全尺寸训练（≤2 步×3 样本）、推理 30s 切片级、不动模型精度、不改源码（仅脚本层验证与固定全局种子）、未 git commit、未启动 Web 服务（进程内推理）
> 产物：`_tmp_vk01/`（dup_run1-4、diag_out/*.wav、probe_*.py）；本报告

## 1. 结论摘要

| 验收项 | 判定 | 关键数值 |
|---|---|---|
| ① FIXED_SEED=123 双跑逐位一致 | **部分通过（受隐藏阻断削弱）** | 固定全局种子后 loss 逐位一致、G_2.npz 560 键 maxdiff=0；**但发现训练主路径隐藏阻断：生成器权重永不更新（=底模）**，见 §4 |
| ② process_ckpt → 推理链路可用 | **通过** | G_3.npz → savee → .pth（89.6MB）→ 进程内推理 sr=48000 len=1439040（≈30s）非空 |
| ③ mel 门禁（gan1 真实模型） | **通过** | 0-30s 段 mel=**0.9395** ✓；60-90s 段 mel=**0.8924** ✓（目标 ≥0.85） |

## 2. ①双跑一致性（FIXED_SEED=123）

**方法**：`_tmp_vk01/dup_run.py`，用冒烟数据（`_tmp_vk01/logs/vk01`，3 样本 <2s），`train_main(steps=2, save_every=1, seed=123, resume=None)`，每跑独立进程/独立 out_dir。seed123 首步抽中短样本 2_1 被跳过（P-TRAIN-006 生效），实际训练 1 步（step2），保存 G_2.npz。

**结果 A（默认行为，未固定全局种子）——loss 不一致**：
- run1：d=3.7191 g=60.9668 fm=93.2989 mel=92.4107 kl=29.9445 total=276.6209
- run2：d=3.5730 g=62.4762 fm=92.4577 mel=94.8862 kl=28.6205 total=278.4406
- **随机源定位**：`runtime/models/vits_train.py:997` `enc_q.forward` 的 `randn = np.random.randn(...)` 用**全局 np.random（未播种）**，不受 train_main 传入的 `RandomState(seed)` 控制（P-TRAIN-003 根因，冒烟已列遗留）。z（后验隐变量）随机 → kl/mel/D loss 全部随进程而异。

**结果 B（脚本层固定全局种子 `np.random.seed(123)`，不改 runtime 源码）——逐位一致**：
- run3：d=3.4493 g=64.0653 fm=93.9736 mel=91.6200 kl=29.5794 total=279.2383
- run4：**完全相同**（6 字段 absdiff=0，`cmp_diag.py` 判定 loss_equal=true）
- G_2.npz 560 键 maxdiff=0（weight_equal=true）

**判定**：形式上通过（固定全局种子后 loss 逐位一致 + 权重 maxdiff=0）；但**语义被 §4 隐藏阻断削弱**——生成器权重恒等于底模，"一致"是底模恒等而非训练收敛复现。**正式复现门禁需先修 §4 的 tape 断链**，且把 enc_q 随机源纳入 seed 控制（P-TRAIN-003）。

## 3. ②process_ckpt → 推理链路可用性

**方法**：
1. `runtime/train/process_ckpt.py savee`：`_tmp_vk01/logs/vk01/model/G_3.npz` → `_tmp_vk01/diag_out/vk01_G3_infer.pth`（--sr 48k --f0 1 --version v2，权重 89,574,026 B，zip+pickle dict-of-ndarray）。
2. 进程内推理（对齐 `_measure/rerun_core.py`：`VC(Config())` → `vc.get_vc(pth)` → `vc_single(0, 校验/切片/输入原音频_0-30s.wav, 0, "rmvpe", "", 0.0, 0, 1.0, 0.33)`）。

**结果**：`get_vc` 成功；`vc_single` status=转换成功，sr=48000，len=1439040（30.0s 输入 → 29.98s 输出，长度正确），输出非空，wall=12.8s。产物 `_tmp_vk01/diag_out/conv_G3_out.wav`。

**判定：通过（链路可用）**——转换→加载→推理→非空输出全链路打通，不需要额外底模结构约束（G_*.npz 自带完整 net_g 权重与结构，savee 自动推断 config）。注意：G_3.npz 因 §4 缺陷实际为底模权重，本项验证的是"可转换+可推理"，不构成收敛性证据。

## 4. ★隐藏阻断（新发现，冒烟未暴露）：train_step 与 net_g.forward 的 tape 断链 → 生成器权重永不更新

**证据链**：
1. 探针 `probe_update.py`：单步 train_step 后 **net_g 560 参数 0 个变化（maxdiff=0）**，net_d 109/110 正常更新（maxdiff=1.22e-4）；opt_g.t=1 且 state 有 m（优化器执行但收不到梯度）。
2. 探针 `probe_grads.py`：G 步 tape 梯度表 343 条但 **命中 net_g 参数 0/560**（D 步命中 net_d 110/110 正常）；`AdamW.step` 收到 grads 键=0。
3. 决定性探针：train_step 第 380 行 `tape = AutogradTape()` 创建外层 tape（**ops=0**）；`net_g.forward`（`vits_train.py:1311`）**内部自建 tape**（ops=1064，生成器算子全部记录其中）且**签名无 tape 参数**（`forward(self, phone, pitch, pitchf, spec, spec_lengths, sid, segment_size, ns=None, randn=None, rng=None)`）；train_step 解包返回值时把生成器 tape 赋给 `_`（train.py:381）**丢弃**。G 步的 kl/mel/D 种子与后续 backward 全部作用在空的外层 tape 上，梯度到 z_p/logs_q/y_hat（外层 tape 的"外部常量"）即断 → **net_g 梯度永远为空**。

**影响**：
- 训练只能更新判别器；生成器权重恒等于底模（G_*.npz 与 f0G48k 同键 maxdiff=0，resume_state 的 w.* 同理）。
- 冒烟验收（loss 有限、checkpoint 产出、续训协议）全部正常——因为前向计算与保存机制健康，问题只在反向梯度通道。
- 双跑"G_*.npz maxdiff=0"因此是底模恒等。

**修复方向（红线外，上报 Lead 排期）**：让 `SynthesizerTrnTrain.forward` 接受外部 tape（复用 train_step 的 tape）或 train_step 改用 forward 返回的 tape 贯穿 G 步；预期为 train.py 单点小改。修后需重跑本报告 ① 双跑一致与 loss 随步下降验证。

## 5. ③mel 门禁（gan1 真实模型，非冒烟随机模型）

**方法**：`_tmp_vk01/mel_fix.py`——`vc.get_vc(assets/weights/gan1_e50_s4100.pth)` 后 `vc_single(0, 校验/切片/输入原音频_0-30s.wav|60-90s.wav, 0, "rmvpe", assets/indices/gan1.index, 0.75, 0, 1.0, 0.33)`；输出 vs 参考（`校验/正版RVC输出音频.wav` 40000Hz 同段）mel 谱 Pearson 相关（`runtime.dsp.mel.mel_filter_bank` 128-bin HTK，n_fft=2048/hop=512，与 `_measure/gate_f4.py` 同实现）。

**结果**：
- 0-30s 段：sr=40000 len=1199200 非空，**mel=0.9395**（L=1199200）→ ≥0.85 **PASS**，wall=17.9s
- 60-90s 段：**mel=0.8924** → ≥0.85 **PASS**，wall=8.4s
- 产物：`_tmp_vk01/diag_out/gan1_0-30_out.wav`、`gan1_60-90_out.wav`

**判定：通过**（与 REPORT 历史项目口径 0.904/0.8924 同量级）。初版脚本曾误用未 `get_vc(gan1)` 的模型（vc_single 不自动切换）导致 mel=0.068，修正后达标——真实模型、正确链路下门禁成立。

## 6. 遗留事项

1. **【高】train_step ↔ net_g.forward tape 断链**（§4）：生成器不更新，VK-01"训练有效产出"未真正达成；修后重验双跑一致+loss 下降+训练产出推理门禁。
2. **【中】P-TRAIN-003**：enc_q randn 用全局 np.random；复现门禁需全局种子与 seed 参数统一（脚本层 `np.random.seed(123)` 可临时等效）。
3. 其余 P-TRAIN 未修项维持冒烟报告清单（004/005/007/009/010/015/016）。
4. 本报告验证脚本与产物均在 `_tmp_vk01/`（gitignore），未 commit，待 Lead 统一处理。
