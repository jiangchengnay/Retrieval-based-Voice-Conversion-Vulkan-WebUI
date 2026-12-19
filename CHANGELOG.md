# 变更日志

本项目遵循语义化版本（`主.次.修订`）。日期格式 YYYY-MM-DD。

## [0.7.0-alpha] - 2026-12-19

> 版本修正记录：2026-12-19 误将本次发布标为 `v1.0.0` 并推送到 GitHub。`v1.0.0` tag 已删除；它指向的提交 `3d47aef` 仍在 `main` 历史中，代码未改。当前完成度对应 docs/16 锁定的 `v0.7.0-alpha`：离线 L1/L2 推理已验证；WebUI 端到端、实时/VST、训练收敛与听测、ckpt 导出、多设备验证尚未完成。修正记录见本条。

- 已验证：AMD Radeon Pro VII / Windows / AMD proprietary Vulkan 25.8.1 上的 L1/L2 离线推理；CPU 回退（NumPy）有 L1 记录。
- 未完成：WebUI / HTTP API 端到端、实时变声 / VST、训练收敛 / 听测 / ckpt 导出、多设备验证。
- 变更清单与兼容性说明见下方原 `[1.0.0]` 条目（已撤回，内容保留作历史）。

## [已撤回] 1.0.0 - 2026-12-19

> 🔴 已撤回（2026-12-19）：此 tag 为误推。实际完成度对应 v0.7.0-alpha（见文首）；`v1.0.0` tag 已删除，对应提交 `3d47aef` 仍在历史中。

干净发布树（旧历史因含本地私有数据未保留，见 docs/20）。

### 变更
- **Vulkan 后端全面替换 CUDA**：`engine/`（Zig + GLSL，86 个文件）与 `runtime/backend_vulkan.py`、`runtime/vulkan_ops.py` 承接计算。
- **索引格式变化**：faiss `.index` → `.ivf.npz`（`runtime/ivf_index.py`）/ `.npz`；NPY 仍用于训练中间特征与可选推理输入，未整体弃用。
- **实时入口迁移**：`runtime/realtime.py`（占位模块，恒不可用）已移除；实时能力见 `infer/rtrvc.py`、`realtime_gui.py`、`RVCRealtimeVST/`。
- **新增**：VST 插件工程 `RVCRealtimeVST/`、多语言 `i18n/`、`tools/bench/` 基准套件、HTTP API + WebUI。
- **文档**：`docs/` 由 1 份扩展为 237 份（架构、决策记录、验证基线、事故与损失清单等）。

### 兼容性
- 音色模型权重仍为 `.pth`（`torch_compat.load_pth`，不依赖 torch）。
- 旧的 faiss `.index` 索引由 `runtime/faiss_reader.py` 读取。

### 说明
- 性能数值随本机负载波动很大（见 docs/19 与 tools/bench/reports/），仅供参照，不是稳定基线。

## v0.7.0-alpha 暂存记录（2026-12-04，unreleased local staging；历史草稿）

> 历史草稿：内容已并入上方 `[0.7.0-alpha]` 条目，以下仅保留原文备查。

- 版本定位：从开发机实验仓库整理为可尝试运行的 Vulkan 同后端 alpha 基线。
- 明确标注：**网页 UI 可用性未知，未经过端到端测试**。
- 开始去除设备/个人路径硬编码（部分 Pro VII 字符串、默认磁盘监控路径、run.py 个人工作区默认值、WebUI 个人模型默认值）；历史 docs 仍可能有旧假设，发布前需清理。
- 补充通用 README/安装/CLI smoke 说明。
- 未达成 v1.0：端到端个人用户跑通、同后端设备广泛验证、稳定发布。

## [0.0.2] - 2026-10-12

修复全链路审计（RVC-Audit2）发现的 13 个缺陷，全部经复现验证 + 测试套件回归。

### 修复
- **推理正确性**
  - conv_transpose1d 时间维切分在 `output_padding≠0` 时输出错位（长音频触发）。
  - FCPE `_decode` 在 latent 全零时 `0/0` 产生 NaN（分母保护 + 规避 `0*inf`）。
  - `change_rms` 对空输出音频除零崩溃。
- **检索**
  - `_IVF_D2_CACHE` 仅按 shape 缓存，同形不同内容索引检索错误。
  - IP（内积）索引被当作 L2 检索——现显式拒绝（与写侧对称）。
- **训练**
  - AutogradTape 输入 dtype ≠ tape dtype 时梯度静默丢失（参数不更新）。
  - SmartSampler"段最优"保存的是权重引用而非快照 → 落盘成最新权重。
- **并发**
  - `set_clarity_mix` 模块全局在并发请求间串味（改 thread-local）。
- **文档/测试基建**
  - `BatchTensor.numpy` docstring 与实现矛盾；`_alloc_output` docstring 默认值不符实现。
  - 训练冒烟用例因 `max_frames/lock_frames` 不自洽而长期假绿（从未真跑）。
  - 多个测试套件依赖未随仓库提供的音频资产（新增自包含生成）。

### 验证
- 核心测试套件全绿：backend 86/0、nn_backward 36/36、faiss_reader 36/36、
  vits_train 24/24（训练冒烟真跑通）、weightnorm_train 15/15、
  backward_gpu_f64 10/10、pipeline/vc/persistent/e2e 全 PASS。

## [0.0.1] - 2026-10-09

首个公开版本：RVC（变声/音色转换）的去 CUDA 移植 —— 纯 numpy + 原生 Vulkan 后端。

### 新增
- **原生 Vulkan 计算引擎** `engine/`（Zig 0.14 + GLSL compute shader，编译为
  `rvc_core.dll`）。
- **推理**（纯 numpy）：HuBERT 编码器、RMVPE / FCPE 基频提取、VITS 合成器；
  变声管线 `runtime/pipeline.py` / `runtime/vc.py`（语义对齐上游）。
- **标准训练链**：数据切分（`preprocess`）→ F0/HuBERT 特征提取 →
  索引构建（`train_index`）→ 训练循环（`train.py` + `vits_train.py` +
  `nn_backward.py`）→ 推理模型导出（`process_ckpt`）。
- **检索**：`runtime/retrieval.py`（暴力 L2 加权）、`runtime/ivf_index.py`
  （IVF 倒排）、`runtime/faiss_reader.py` / `faiss_writer.py`（faiss `.index`
  读/写，零 faiss 依赖）。
- **入口**：CLI（`runtime/cli.py`）、HTTP API + WebUI（`runtime/api.py` +
  `runtime/static/`）、Flet 桌面版（`runtime/gui_flet.py`）。
- **后端分派**：`runtime/backend.py`（vulkan / numpy，环境变量 `RVC_BACKEND`）。
- **后端性能优化**：训练图执行器（`graph_runner.py`）、显存自适应
  （`adaptive.py`）、多级最优筛选（`smart.py`）、捕获重放（`_poc/`）。
- `torch_compat.py`：纯 Python 读取 `.pth`（无需 PyTorch）。

### 说明
- 本仓库**不含模型权重**（底模/自用模型）；用 `tools/download_weights.py` 下载或自备。
- 本仓库**不含**改动原版 RVC 算法架构的实验性训练方法。
- **实时变声当前不可用**（历史实现已废弃，待重写）；`runtime/realtime.py` 为占位模块。

### 已知限制
- 仅验证 Windows x64。
- Vulkan 引擎的网格上限相关常量在特定 GPU 上标定，换卡需自行验证。
