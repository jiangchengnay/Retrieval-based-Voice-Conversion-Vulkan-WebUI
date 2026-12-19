# VK-02 训练热点 Profile 报告

> 执行：VK-02 执行工程师｜日期：2026-09-26（VK-02 会话）｜范围：单训练步分段时间
> 数据：`_tmp_vk01/logs/vk01`（<2s×3 样本，FIXED_SEED=123）+ 底模 f0G48k/f0D48k
> 方法：`_tmp_vk02/profile_step.py`（AutogradTape 前向算子 + nn_backward 反向算子按名聚合，
> 2 步取稳态 step2 为参照）｜红线：训练 ≤3 步、未跑全尺寸标定、未 git commit

## 1. 阶段总览（稳态 step2 = 31.1s，纯 numpy CPU）

| 阶段 | 聚合耗时(s/step) | 占比 | 备注 |
|---|---|---|---|
| conv2d_backward（D 判别器） | 15.6 | 50.2% | MultiPeriodDiscriminator conv2d 反向（f64 einsum + np.add.at 散射） |
| conv1d_backward | 7.5 | 24.1% | 生成器 resblocks/flow WN/enc/DiscriminatorS 的 1D 卷积反向（2744 次/step） |
| conv2d forward（D 前向） | 4.7 | 15.1% | D 步+G 步两个 tape 各跑一次判别器 |
| conv1d forward | 3.2 | 10.3% | tape 前向（382 次/step，f16/f32 混合 einsum） |
| conv1d_groups forward | 0.56 | 1.8% | DiscriminatorS groups 卷积 |
| leaky_relu_backward | 0.36 | 1.2% | 元素级 |
| deweight_norm | 0.48 | 1.5% | weight_norm 还原（f32） |
| mel_spectrogram_backward | 0.04 | 0.13% | 独立 backward 注入 |
| mel_spectrogram_torch(fwd) | 0.01 | 0.04% | |
| 其余（linear/layer_norm/softmax/einsum/sum 等） | <0.1 | <0.5% | |

**结论：卷积系算子（正反向合计）占单步 ~85%**，其中反向占 ~75%。优化主攻方向为反向。

## 2. 逐算子热点表（GPU化决定）

| 热点 | 耗时/step | 占比 | GPU化决定 | 依据 |
|---|---|---|---|---|
| conv2d_backward | 15.6s | 50% | **不改（有据）** | 引擎缺 conv2d_transpose 反向算子（仅 1D 转置 rvc_conv_t1d），grad_x 无法用引擎正向算子表达；且训练参考为 f64→f16（引擎 f32 无法逐位一致，见 perf 报告 §4） |
| conv1d_backward | 7.5s | 24% | **GPU化（env 开关，默认关）** | 可表达：grad_x = 引擎 conv_t1d、grad_w = 引擎 matmul；per-op ≤1 f16 LSB 占 99.99%+；双跑权重 ≤2 ULP 漂移（205/670 参数）→ 未达严格逐位，默认关闭保 VK-01 位一致；`RVC_TRAIN_CONV1D_BWD_GPU=1` 启用（见 perf 报告 §2/§3/§5） |
| conv2d forward | 4.7s | 15% | **不改（有据）** | tape 输入为 f16/f64（权重 f16），引擎 f32；实测 maxdiff 至 3.9e-2（深层），非 1LSB；改动即改变训练语义 |
| conv1d forward | 3.2s | 10% | **不改（有据）** | 同上：f16 tape vs f32 引擎，实测 md 至 1.5e-2；引擎 conv1d 与 f32 numpy einsum 位一致（md=0），但与 tape 当前 f16 参考非位一致 |
| conv1d_groups forward | 0.56s | 1.8% | 不改 | 引擎无 groups 卷积算子；占比小 |
| leaky_relu_backward | 0.36s | 1.2% | 不改 | 元素级，GPU 收益被 upload/download 开销抵消；占比小 |
| mel_spectrogram_backward | 0.04s | 0.13% | 不改 | 引擎缺 mel/rfft 反向算子；占比 <1% |

## 3. 关键测量发现（供 VK-02 perf 报告引用）

1. **训练权重为 float16**（`net_g/net_d 参数 dtype 分布: {float16: 560/110}`）——tape 前向
   einsum 在 f16 输入上以 f16 计算（部分调用），反向 nn_backward 内部 f64、输出 cast 回 f16。
   引擎全链 f32。→ 正向 GPU 化必然改变前向数值（非逐位），**正向类热点一律不改**。
2. 引擎 conv1d/conv2d 与 **f32** numpy einsum 逐位一致（probe_loc：全部调用 md=0），但与
   tape 当前 f16/f64 混合参考不一致——**GPU 化窗口只在"参考即 f32 的输出口径"上存在**。
3. conv2d（DiscriminatorP）padding=(2,0) 非对称、stride=(3,1)，引擎 conv2d 仅对称 pad
   （P-BE-001 同源限制）→ 即使 f32 也无法用引擎表达 D 判别器卷积。
4. 反向参考口径：nn_backward f64 累加 → cast f16（消费端梯度为 f16）。引擎 f32 累加 → cast f16，
   与参考的差异 = f32 累加顺序 vs f64 精确值在 f16 舍入边界的翻差（≤2 f16 ULP，见 perf §3）。

## 4. 复现

```
python _tmp_vk02/profile_step.py --steps 2        # 日志 _tmp_vk02/profile_run.log
python _tmp_vk02/probe_loc.py                     # 逐调用 md 定位
python _tmp_vk02/probe_dtype.py                   # dtype 分布 + 位一致性
python _tmp_vk02/verify_bwd3.py                   # 反向 GPU 表达数值验证
```
