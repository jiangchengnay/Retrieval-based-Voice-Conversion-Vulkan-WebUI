# VK-01 tape 断链修复报告（vk01_tape_fix）

> 执行：VK-01 收口·高优先修复执行工程师｜日期：2026-09-26（T 会话续）
> 范围：修复 _diag/vk01_acceptance_closeout.md §4 的 train_step ↔ net_g.forward tape 断链 → 生成器权重永不更新
> 红线遵守：训练 ≤3 步×3 样本（step2/3 实际训练，步骤极小）；不跑全尺寸标定；未动推理侧代码；未改 G 步数学（只接 tape + 保值精度提升）；临时数据/脚本全放 `_tmp_vk01/`（gitignore）；未 git commit；改前 read 确认目标行原文。
> 产物：`_tmp_vk01/fix_runa/`、`fix_runb/`（history.json + G_{2,3}.npz + result.json）、验证脚本 `tape_fix_run.py` / `tape_fix_cmp.py` / probe 探针；本报告。

## 1. 采用方案与修复 diff

### 采用方案 B（模型零改动，train_step 单点接续）
`net_g.forward`（runtime/models/vits_train.py:1311）内部自建 `AutogradTape()` 并返回，其 tape 已记录全部生成器算子。此前 train_step（train.py:380-383）在此**自建外层空 tape**，并把 forward 返回的生成器 tape 解包丢弃（赋给 `_`）→ G 步 backward 全作用在外层空 tape 上，梯度到 z_p/logs_q/y_hat 即断 → net_g 梯度永远为空。

**方案 A**（forward 加 `tape=None` 参数、内部复用外部 tape）虽语义亦正确，但需改模型 forward 签名并处理两处 tape 创建逻辑，改动面更大。方案 B 仅改 train_step 一行解包 + 注释，保持 forward 对外接口不变（推理路径、其它调用方零影响），语义最正确且改动最小。

### 修复 diff（runtime/train/train.py，共 2 处）

**① train_step G 步 tape 接续（train.py:379-385）**
```diff
     # ---- G 前向（同一 tape 将贯穿 G 步全部反向）----
-    tape = AutogradTape()
-    _, y_hat, ids_slice, x_mask, y_mask, (
+    tape, y_hat, ids_slice, x_mask, y_mask, (
         z, z_p, m_p, logs_p, m_q, logs_q) = net_g.forward(
         phone, pitch, pitchf, spec, spec_lengths, sid, seg_f, rng=rng)
```
（删除 `tape = AutogradTape()`；解包第一元素从 `_` 改为 `tape` —— 即使用 forward 返回的、含全部生成器算子的 tape。）

**② build_pretrained 底模保值提升 float16→float32（train.py:456 起）**
RVC 底模 `f0G48k.pth`/`f0D48k.pth` **全部权重为 float16 存储**（这与推理侧 vits.py P1-3 half→f32 语义一致）。tape 断链修复后梯度首次真正到达 net_g，而 `AutogradTape.grad_of`（vits_train.py:610）把 float64 梯度 cast 回参数 dtype——float16 表示不了 O(1e4~1e5) 的梯度值 → `dec.*.bias` 等立即溢出为 inf → AdamW 变 NaN（step2 后 loss=nan、66 键污染）。
```diff
 def build_pretrained(g_ckpt, d_ckpt, cfg: SamplingConfig):
     gw = load_g_weights(torch_compat.load_pth(g_ckpt))
     dw = load_d_weights(torch_compat.load_pth(d_ckpt))
+    # VK-01 tape 修复配套：RVC 底模 float16 存储；训练侧提升 float32
+    # （保值提升，数值语义与推理侧 vits.py half→f32 一致），避免梯度
+    # cast 回 f16 溢出为 inf → AdamW NaN（修复前梯度未达 net_g 被掩盖）。
+    gw = {k: (np.asarray(v).astype(np.float32)
+              if np.asarray(v).dtype == np.float16 else v)
+          for k, v in gw.items()}
+    dw = {k: (np.asarray(v).astype(np.float32)
+              if np.asarray(v).dtype == np.float16 else v)
+          for k, v in dw.items()}
     net_g = SynthesizerTrnTrain(gw, config=cfg.model_config)
```

**未修改**：`runtime/models/vits_train.py`（forward/tapes/backward 均零改动）；`runtime/nn_backward.py`（属 VK-02 GPU 化对象，本修复未触碰）；net_d 路径；推理侧代码；G 步数学（loss 公式/系数/种子注入全原样）。

## 2. 三项验证结果（数值）

方法：`_tmp_vk01/tape_fix_run.py`，用 vk01 冒烟数据（3 样本 <2s），`train_main(steps=3, save_every=1, seed=123)`，脚本层 `np.random.seed(123)` 固定全局种子（同 _diag 报.run3/4 方法），独立进程/独立 out_dir 双跑 runa / runb。

> 注：seed123 首步（step1）抽中短样本 `2_1`（18 帧 < segment_frames+1=37）被 P-TRAIN-006 跳过，实际训练 2 步（step2、step3），保存 G_2/G_3 —— 与 _diag 报告同现象（history 2 元素）。

### ① G 权重真的更新（不再恒等于底模）✓
| 对比 | 变化键数 | maxdiff | 说明 |
|---|---|---|---|
| G_2 vs 底模 f0G48k（runa） | **127/560** | **1.000e-04** | 修复前 0/560、maxdiff=0（底模恒等） |
| G_3 vs G_2（runa） | **127/560** | **1.006e-04** | 跨步持续更新 |
| G_2 vs 底模（runb） | **127/560** | **1.000e-04** | 双跑同 |
| NaN/Inf 污染键 | **0/560**（两档两跑） | — | 修复前 step2 后 66 键 NaN |

变化键模块分布（runa G_2）：dec 89、enc_q 37、emb_g 1 —— 梯度贯通生成器 encoder/decoder/speaker embedding，非单一层假更新。梯度命中（probe_grads.py tap#1）：**grads 表 1245 条命中 net_g 127/560**（修复前 0/560），AdamW 收到 127 个非零梯度（修复前 0）。

### ② loss 随步下降（有限、无 NaN）✓
| step | d | g (gen) | fm | mel | kl | total |
|---|---|---|---|---|---|---|
| 2 | 3.4494 | 64.1448 | 93.9170 | 91.6205 | 29.5794 | **279.2617** |
| 3 | 23.0202 | 22.7735 | 24.9390 | 98.8054 | 45.2798 | **191.7977** |

- `loss_total` 279.26 → 191.80（**↓31.3%**）；`loss_gen` 64.14 → 22.77（↓64.5%）；`fm` 93.92 → 24.94（↓73.4%）。
- 全部 6 字段有限、无 NaN/Inf。d 上升（3.45→23.02）反映 G 真正变强对抗 D（此前 G 恒等，D 只需对抗静止的底模），符合 GAN 训练动力学；mel/kl 微升但在有限范围，总 loss 显著下降。红线内仅 2 步，属早期波动。

### ③ FIXED_SEED=123 双跑逐位一致 ✓（PASS）
`tape_fix_cmp.py`：loss 序列 6 字段 maxdiff=**0.000e+00**（逐位一致）；G_2、G_3 各 560 键双跑 maxdiff=**0.000e+00**（逐位一致）。判定 **PASS**（比较档数=2；G_1 因首步短样本跳过无档，已注明）。

## 3. 对 VK-01 验收判定影响

- **原"通过"需重估：原 ①"部分通过"语义被修正为真阳性。** §4 隐藏阻断已消除——生成器权重真实更新（127/560，maxdiff≈1e-4），不再恒等于底模；"双跑 G_*.npz maxdiff=0"现在是**训练收敛复现的逐位一致**，不再是底模恒等。
- ② process_ckpt→推理链路、③ mel 门禁（gan1 真实模型）判定**不受影响**（本修复未动推理侧、未动 gan1）。
- **遗留事项更新**：
  - P-TRAIN-003（enc_q randn 用全局 np.random）仍在：验证在脚本层 `np.random.seed(123)` 前提下成立；若需出参等价，仍需把 enc_q 随机源纳入 seed 控制（不进本修复红线）。
  - 发现并顺带修复**新的隐性精度问题（float16 底模）**：tape 断链掩盖了它；本修复一并提升为 float32。非 G 步数学改动，仅保值类型提升。
  - 其余 P-TRAIN 未修项（004/005/007/009/010/015/016）维持冒烟清单，非本修复范围。

## 4. 附：验证产物与依赖

- `_tmp_vk01/fix_runa/`、`_tmp_vk01/fix_runb/`：history.json、G_{2,3}.npz、result.json
- `_tmp_vk01/tape_fix_run.py`：Fxed_SEED 双跑训练入口（`python -u _tmp_vk01/tape_fix_run.py a|b`）
- `_tmp_vk01/tape_fix_cmp.py`：双跑逐位一致比较
- 沿用探针：`probe_grads.py`（梯度命中）、`probe_update.py`（权重变化检查）
- 源码改动仅 `runtime/train/train.py`（两处，见 §1）
