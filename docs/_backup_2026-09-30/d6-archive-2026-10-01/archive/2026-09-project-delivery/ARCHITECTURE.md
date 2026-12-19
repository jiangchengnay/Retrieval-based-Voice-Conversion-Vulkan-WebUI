> 已归档至 docs/archive/2026-09-project-delivery/，归档日期 2026-09-26，原因：1.0 规划体系重建。

# RVC-Vulkan 架构文档

> RVC（Retrieval-based Voice Conversion）的**去 CUDA/PyTorch 完整移植**：
> 推理与训练全部运行在纯 numpy + 原生 Vulkan 计算后端上，任何带 Vulkan 驱动的
> GPU（AMD/Intel/NVIDIA）都能加速，无独显时自动回退 CPU。

## 1. 总体架构

```
┌────────────────────────────────────────────────────────────────┐
│ 应用层（用户入口）                                              │
│  runtime/cli.py  命令行变声      runtime/api.py  HTTP API+WebUI │
│  runtime/realtime*.py 实时流式    (静态 index.html，免 gradio)  │
├────────────────────────────────────────────────────────────────┤
│ 推理管线层                                                      │
│  runtime/vc.py(VC) → runtime/pipeline.py(分块/切分/检索/后处理) │
├────────────────────────────────────────────────────────────────┤
│ 模型运行时层（纯 numpy 推理图）                                  │
│  models/hubert.py   models/rmvpe.py   models/vits.py           │
│  models/vits_train.py(训练版: enc_q+flow正变换+判别器)          │
│  retrieval.py(特征检索)  faiss_reader.py(faiss .index 兼容)     │
├────────────────────────────────────────────────────────────────┤
│ 算子层（前端向 + 后向）                                          │
│  nn.py(24个前向算子)   nn_backward.py(反向算子+mel梯度)          │
├───────────────────────┬────────────────────────────────────────┤
│  Vulkan 后端 (T24-T32) │  CPU 回退（numpy，始终可用）            │
│  engine/ Zig+GLSL      │  runtime/dsp（stft/mel/f0/重采样/切分） │
│  rvc_core.dll          │                                       │
│  _vulkan.py + backend.py 分派器（GPU 优先，自动回退）            │
└───────────────────────┴────────────────────────────────────────┘
```

## 2. 模块清单

| 模块 | 职责 | 替代的原依赖 |
|---|---|---|
| `torch_compat.py` | 纯 Python 读 .pth/.bin（新旧 zip 布局、惰性加载） | torch.load |
| `runtime/dsp/` | STFT/iSTFT、FFT 重采样、mel(HTK+slaney)、f0 自相关、Slicer 静音切分、音频 IO | librosa/torchaudio/parselmouth/scipy |
| `runtime/nn.py` | 24 个前向算子（conv/layer_norm/softmax/attn/gru…，31 测试） | torch.nn / F |
| `runtime/nn_backward.py` | 反向算子 + mel 谱梯度（36 数值梯度测试，误差 <4e-10） | torch.autograd |
| `runtime/retrieval.py` | 特征索引（暴力 L2 + (1/d)² 加权） | faiss-cpu |
| `runtime/faiss_reader.py` | faiss .index 二进制解析（Flat/IVFFlat/IDMap/legacy） | faiss-cpu |
| `runtime/models/hubert.py` | HuBERT 编码器（7 conv + 12 层 transformer，torch 对照 3e-5） | transformers |
| `runtime/models/rmvpe.py` | RMVPE f0（U-Net+BiGRU，torch 对照 0.33Hz） | 原 rmvpe.pt torch 推理 |
| `runtime/models/vits.py` | VITS 合成器（TextEncoder+Flow+NSF，torch 对照 6e-4） | 原 net_g torch 推理 |
| `runtime/pipeline.py` | 离线推理管线（分块/静音切分/pitchff 保护/change_rms/后处理） | infer/vc/pipeline.py |
| `runtime/vc.py` | VC 高层接口（两种 checkpoint 格式兼容） | infer/vc/modules.py |
| `runtime/train/` | 预处理/特征/mel/索引/训练循环/ckpt 工具 | train/* + torch |
| `engine/` | 原生 Vulkan 计算引擎（Zig + GLSL：matmul/add/mul/relu/conv1d/layernorm/softmax/rmsnorm） | CUDA |
| `runtime/_vulkan.py` | ctypes 绑定 + `runtime/backend.py` 分派器 | — |

## 3. 推理数据流（离线）

```
16k 音频 → 高通滤波(48Hz) → 静音/长音切分 → 
  [每块] hubert 特征[L×768] → (索引混合 rate) → 2×上采样 → f0[rmvpe/pm] →
  pitchff 保护掩码 → VITS 合成[480×帧 48k] → 裁剪拼接 →
  change_rms → 重采样 → 峰值归一 → int16 wav
```

## 4. 训练数据流

```
音频 → 切分(per=3.7s/overlap) → 归一化 → 0_gt_wavs + 1_16k_wavs
     → f0(coarse+nsf) → hubert特征(256/768) → mel → 
训练：D步 LSGAN → G步 (gen+fm×2+mel×45+KL×1) → AdamW(1e-4,0.8/0.99) →
     G_*.npz → savee（剔 enc_q、weight_norm 重参数化）→ 推理 .pth
索引：3_feature → minibatch-kmeans → IVF 分桶 → FeatureIndex.npz
```

## 5. 移植对照表（CUDA/PyTorch → 本实现）

| 原能力 | 原实现 | 本实现 | 保真度 |
|---|---|---|---|
| 权重读取 | torch.load | torch_compat（87 测试 + 真 torch 16/16） | 逐位 |
| 变声推理 | torch CUDA | numpy（Vulkan 加速线性/卷积） | torch 对照 6e-4~3e-5 |
| f0 提取 | parselmouth/rmvpe torch | f0 自相关 / RMVPE numpy | 440Hz±0.5Hz |
| 特征检索 | faiss IVF | FeatureIndex + faiss_reader | 语义等价 |
| mel 谱 | librosa | dsp/mel（HTK+slaney） | 1e-7 对照 |
| 训练 | torch autograd+AMP | nn_backward + numpy AdamW（fp32） | 数值梯度 1e-9 |
| 实时变声 | CUDA 流式 | runtime/realtime.py 流式管线 | — |

## 6. Vulkan 后端

引擎（`engine/`，Zig 0.14 + glslc + @cImport(vulkan.h)，零外部依赖）导出
`rvc_core.dll`，C ABI 11+ 算子；`runtime/backend.py` 单例探测：dll 可用且
`rvc_engine_create` 成功 → `vulkan`（`runtime/nn.py` 的 linear/conv1d/layer_norm/
softmax/relu 走 GPU），否则 `numpy`。`RVC_BACKEND=numpy` 可强制回退。
当前 GPU 收益在 ≥1024 规模张量；小张量自动走 numpy（阈值 1024 元素）。

## 7. 性能基线（AMD Radeon Pro VII + 8 核 CPU）

- 离线变声：3s 音频 ≈ 32s（hubert 2s + rmvpe 2s + vits 合成 28s，numpy einsum）
- Vulkan：matmul 1024³ 计算快但 host↔device 传输为主导（256³ 传输后 6.1ms）
- 训练：27-40s/步（batch=1，pycharm 可优化的 einsum 路径）

## 8. 测试体系

```
runtime/dsp/tests_smoke.py       6 模块 DSP 回归
runtime/tests_nn.py              31 项算子（+torch 对照）
runtime/tests_nn_backward.py     36 项反向数值梯度
runtime/tests_pipeline.py        5 项离线管线（含 45s 长音频切分）
runtime/tests_backend.py         35 项 Vulkan GPU 对照
runtime/tests_faiss_reader.py    66 项 faiss 解析
runtime/tests_vc.py              8 项高层 API
runtime/tests_vits_train.py      24 项训练模型
engine/test_ffi.py               引擎 C ABI 自测
```

## 9. 已知限制

- 训练 batch_size=1；判别器 reflect pad 用常量 pad 近似
- 40k/32k 无 config 模型需手动传 config（48k 自动推断）
- 超大索引（>200 万条）暴力检索内存较高（后续可接倒排分桶）