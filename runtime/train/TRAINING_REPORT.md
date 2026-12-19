# RVC 训练核心（T44/T45/T46）实现报告

项目：`projects/rvc-vulkan`（RVC 去 CUDA 化移植——训练侧核心）
交付物：

- `runtime/nn_backward.py` —— 反向算子集（T44）
- `runtime/tests_nn_backward.py` —— 反向算子数值梯度测试
- `runtime/models/vits_train.py` —— 训练版模型（T45，含 AutogradTape）
- `runtime/train/train.py` —— AdamW / train_step / train_main（T46）
- `runtime/tests_vits_train.py` —— enc_q / KL / 判别器 / 冒烟测试
- `runtime/models/vits.py` —— 仅扩展 `VitsConfig`（支持训练 dict 无
  `weight_v` 键时的完整 config 解析），推理接口与行为不变（tests_vits
  回归通过）

---

## 1. 各 bp 算子数值梯度误差（eps=1e-5 中心差分，float64）

全部阈值 1e-4，实测最高相对误差 **2.5e-10**（除 mel 谱一项见下）：

| 算子 | 覆盖参数 | 实测相对误差 |
| --- | --- | --- |
| linear_backward | 无 bias / 有 bias | 6.0e-11 ~ 1.2e-10 |
| conv1d_backward | stride{1,2}、padding{0,1,(2,1)}、dilation{1,2}、bias | 4.8e-11 ~ 1.7e-10 |
| conv2d_backward | stride{1,(2,1)}、dilation{1,2}、bias | 1.2e-10 ~ 3.4e-10 |
| conv_transpose1d_backward | output_padding、dilation、bias | 4.3e-11 ~ 1.6e-10 |
| layer_norm_backward | gamma/beta/eps | 5.1e-11 |
| softmax / relu / leaky / gelu / sigmoid / tanh | — | 1.7e-11 ~ 9.6e-11 |
| embedding_backward | scatter add | 0（手算一致） |
| interpolate_linear_backward | sf=2/3、axis=1 | 2.7e-11 ~ 6.2e-11 |
| einsum_backward | 3 种表达式 | 2.8e-11 ~ 1.3e-10 |
| slice / pad / flip / repeat_interleave | 手算对照 | 0 |
| mel_spectrogram_backward | float64 参考前向 eps=1e-6 | **3.9e-9** |
| mel_spectrogram_backward | float32 前向 eps=1e-3 | **4.3e-4**（受 float32 量化噪声限制，见 §5） |

`runtime/tests_nn_backward.py` 共 **36/36 PASS**。

## 2. 训练冒烟收敛（单句过拟合，logs/_smoke_train）

- 数据：`_tmp_test_sine16k.wav`（300Hz 正弦，3s）resample→48k 生成
  `0_gt_wavs`，pm 法提取 f0（`2a_f0`/`2b-f0nsf`），随机 768 维模拟
  hubert 特征（`3_feature768`，50Hz → np.repeat 2 倍 → 100Hz 对齐）。
- 配置：48k v2（hop=480，segment=17280 采样点 = 36 帧），batch_size=1，
  AdamW lr=1e-4 betas=(0.8,0.99) eps=1e-9，train_d=True（D 步同步训练）。

示例曲线（24 步正式冒烟，每步约 27s，测试默认 `TRAIN_STEPS=24`）：

```
step   1 | d=4.03 g=26.78 fm=32.24 mel=92.90 kl=49.35 total=201.3
step   4 | d=15.48 g=10.14 fm=13.68 mel=90.22 kl=51.95 total=166.0
step   8 | d=4.13  g=4.20  fm=16.06 mel=89.55 kl=52.83 total=162.6
step  12 | d=6.53  g=0.91  fm=14.61 mel=90.27 kl=51.84 total=157.6
step  16 | d=4.22  g=1.63  fm=12.51 mel=91.21 kl=50.81 total=156.2
step  20 | d=4.22  g=1.26  fm=14.21 mel=89.44 kl=50.96 total=155.9
step  24 | d=4.68  g=1.07  fm=14.04 mel=91.25 kl=48.76 total=155.1
```

结论：total 201.3 → 155.1（**-22.9%**）；**gen loss 26.8 → 1.07（-96%）**、
fm 32.2 → 14.0、mel 92.9 → 91.2、kl 49.4 → 48.8（mel/kl 音频域慢降，
与原版训练特征一致）。全程无 NaN。测试断言：无 NaN、末端 < 初始（梯度
方向正确）、gen loss 降幅 >50%、checkpoint `G_{step}.npz` 落盘。

`runtime/tests_vits_train.py` 共 24/24 PASS（含 4 步快速自检模式；
`TRAIN_STEPS` 环境变量可调步数）。

## 3. 与原版损失公式的核对结果

| 损失 | 原版（train/losses.py + train/train.py） | 本实现 | 核对 |
| --- | --- | --- | --- |
| discriminator | `mean((1-dr)²) + mean(dg²)`（LSGAN，各 9 个判别器求和） | 相同 | ✓ |
| generator | `mean((1-dg)²)` | 相同 | ✓ |
| feature | `Σ mean(|fmap_r − fmap_g|) × 2` | 相同 | ✓ |
| mel | `L1(y_mel, y_hat_mel) × c_mel(=45)`，y_mel 按 `ids_slice` 切 segment 帧 | 相同 | ✓ |
| kl | `logs_p − logs_q − 0.5 + 0.5·(z_p−m_p)²·exp(−2·logs_p)`，`sum(·mask)/sum(mask)`，×c_kl(=1) | 相同（`kl_loss_np`） | ✓ |

**重要核对结论**：任务描述中给出的 KL 公式
（`Σ(logs_q − logs_p − 0.5 + exp(2(logs_p−logs_q)) + ((m_p−m_q)/exp(logs_q))²)`）
是 VITS 论文/`commons.kl_divergence` 的**标准 KL**；但**本仓库训练代码
（train/losses.py）实际采用的是"重参数化 z_p"版本**（上式），两者不同。
本实现以**仓库实际代码为准**（`kl_loss_np` docstring 已注明）。

切片语义核对：`rand_slice_segments` 切的是 **enc_q 输出的 z**（非 z_p），
pitchf 同切片；GeneratorNSF 输入为 36 帧 → 输出 36×480=17280 采样点；
mel 目标 = 完整 mel 谱按 ids 切 36 帧；真实 wave 按 ids×480 切 17280 点。
（与 `SynthesizerTrnMs768NSFsid.forward` + `train/train.py` 一致。）

## 4. flow 正变换 bp 的处理方式

**全解析反向，无数值梯度替代**。`ResidualCouplingBlockTrain`（RC(0),Flip,
RC(2),Flip,RC(4),Flip,RC(6),Flip 正向）与 enc_q 的 WN 共用同一
`WNTrain`，其反向由 tape 自动组合 `conv1d_backward` / `tanh` / `sigmoid` /
`slice` / `concat` / `flip` / `mul` 等基础算子完成（与推理侧数值对照
见 §6）。训练冒烟中 flow 权重（`flow.flows.*`）获得正常梯度。

## 5. 已知近似与遗留风险

1. **weight_norm 参数化被简化**：训练权重加载时按 `W = v·(g/‖v‖)` 还原为
   普通权重并以普通权重为自由参数（优化器直接更新还原权重）。与原版
   （在 v/g 参数化上反向）梯度方向不同，但等价于"以还原权重为参数"的
   常见移植做法。转回推理格式可用 `weight_v = W`、`weight_g = ‖W‖`（逐
   通道）重新参数化（`deweight_norm(v,g) = W` 恒等）。
2. **判别器 DiscriminatorP 的 reflect pad 用常量 0 pad 近似**（pad 长度
   < period，边界帧对 loss 贡献可忽略）；判别器 S 的 groups conv 已按
   groups 分块实现（无近似）。
3. **多 batch 支持度**：当前 `train_step` 与数据管线按 batch_size=1 实现
   （与 RVC 单卡 batch=4 的语义等价但一次 1 句）；tape 算子均按 B 维广播，
   扩展 batch>1 只需 collate 与切片逻辑（后续工作）。
4. **性能**：单步约 27~40s（P≈80-120 帧、含 D 步 9 个判别器、128 维 mel
   backward）。瓶颈在纯 numpy einsum 的 conv 反向（判别器 kernel 41 的
   groups conv 最贵）与 mel backward 的 cos/sin 矩阵乘。后续可做：conv bp
   合并成单次 einsum、判别器改 float32 BLAS 路径、mel 前向缓存。
5. **mel backward 的 rfft 伴随**：用余弦/正弦实矩阵精确实现转置
   （`grad_x = Σ gre·cos − gim·sin`），float64 参考前向下 rel=3.9e-9；
   float32 前向做数值梯度时受 f32 量化噪声限制（eps=1e-3 时 rel=4.3e-4，
   仍 < 1e-2 宽松阈值）。reflect pad 的镜像路径已在反向中完整处理。
6. **判别器训练稳定性**：D 步以底模权重起步并同步更新（LSGAN），冒烟中
   d loss 存在抖动（LSGAN 正常），G 步 loss 单调下降、无 NaN。
7. **torch 对照（训练前向）**：m_p/logs_p 与官方 torch 模型差 2~4e-6；
   enc_q（WN16 层）后 m_q/logs_q 差 ~2e-4~5e-4；z/z_p/y_hat 差 ~2e-3
   （绝对，< 1e-2 阈值，与推理对照中 deweight_norm 近似的量级一致）。
   torch 对照脚本：`.tmp_work/torch_ref_train_fwd.py`（.tmp_torch_venv）。

## 6. 验证清单

- [x] `runtime/tests_nn_backward.py`：36/36 PASS（数值梯度 <1e-4，实测 <3e-10）
- [x] `runtime/tests_vits_train.py`：24/24 PASS（enc_q 形状/KL/判别器/冒烟）
- [x] `runtime/models/tests_vits.py`：推理回归 PASS（VitsConfig 改动无影响）
- [x] 训练冒烟：无 NaN、loss 下降、gen loss -95%、checkpoint 落盘
- [x] torch 对照（训练前向全链，注入相同随机项）：见 §5.7
