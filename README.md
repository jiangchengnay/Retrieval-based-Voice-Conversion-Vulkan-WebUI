# RVC-Vulkan：不装 CUDA，在 AMD / Intel GPU 或 CPU 上跑 RVC 变声

> v0.7.0-alpha（2026-12-19）· 源码版 ｜ L1/L2 离线变声（AMD Radeon Pro VII / Windows / Vulkan 25.8.1）已跑通。详细结果见 [验证状态](#验证状态)。

没有 NVIDIA 显卡、不想装 CUDA、想在 AMD / Intel GPU（Vulkan）或 CPU 上跑 RVC 变声的用户，可以按下面的步骤试（训练目前按实验性功能处理）。已验证路径是 AMD Radeon Pro VII + Windows + Vulkan 25.8.1；NVIDIA 用户可看 CUDA 版 RVC 项目。

## 能做什么：不装 CUDA 的 RVC 变声

`runtime.cli` 和 `run.py` 提供离线变声：给一段人声 WAV 和自备的 RVC `.pth` 模型，输出变声后的 WAV（40 kHz）。L1 与 L2 的运行记录见 [验证状态](#验证状态)。

`python -m runtime.api` 启动本地 HTTP API 和 WebUI（浏览器打开 `http://127.0.0.1:7865/`，路由在 `runtime/api.py`，前端在 `runtime/static/index.html`）。训练入口在 `runtime/train/`，覆盖预处理、F0、HuBERT 特征、索引、训练和 ckpt 导出。

示例输入在 `examples/minimal/`：`input_5s.wav` 和 `command.txt`。

## 快速开始（Vulkan 引擎为默认路径）

### 1. 安装 Python 依赖（不装 torch / CUDA）

`requirements-vulkan.txt` 是去 CUDA 的依赖清单（NumPy、SciPy、soundfile、FastAPI 等；文件内明确排除了 torch / torchaudio / transformers / faiss-cpu 等）。需要 Python 3.10+（3.11 / 3.12 推荐，见 `install.bat` 与 [docs/22 §1](docs/22-端到端全链路.md)）。

```bash
python -m venv .venv

# Windows（cmd / PowerShell）
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-vulkan.txt
```

Windows 也可以直接双击 `install.bat`：它会创建 `.venv`、按 `requirements-vulkan.txt` 安装依赖并检查权重。

### 2. 编译 Vulkan 引擎 DLL（主路径）

需要 Zig 0.14.x 和 Vulkan SDK（`glslc`）自行编译，步骤见 [docs/22 §2](docs/22-端到端全链路.md)。构建路径必须是纯 ASCII，Zig 在中文路径下会 panic。`runtime/_vulkan.py` 会在 `engine/zig-out/bin/rvc_core.dll` 查找（也可以用环境变量 `RVC_CORE_DLL` 指定）。DLL 就位后，`runtime/backend.py` 默认的 `auto` 会优先使用 Vulkan。

没有编译 DLL 时，`runtime/backend.py` 会回退到 NumPy CPU 模式（`RVC_BACKEND=numpy`）；该路径只有 L1 记录，性能不作为卖点。

### 3. 准备模型权重（不在 git 内）

模型权重也不在 git 内，需要单独下载：

- 推理权重：`python tools/download_weights.py --inference`。脚本会把 HuBERT 下载到 `assets/hubert_base/`，把 RMVPE 下载到 `assets/rmvpe/rmvpe.pt`，默认使用 `hf-mirror.com` 镜像。
- 训练权重：`python tools/download_weights.py --training`。下载到 `assets/pretrained_v2/` 下的 `f0G48k.pth`、`f0D48k.pth` 和 `mute.zip`。
- 自己的 RVC 变声模型放到 `assets/weights/`。

### 4. Smoke test

```bash
# L1：设备探测 / DLL 加载 / HuBERT / RMVPE / F0 / 特征提取（不需要模型）
python runtime/smoke_test.py

# L2：完整推理（需要模型 + assets）
python runtime/smoke_test.py --model assets/weights/your_model.pth
```

### 5. 离线变声（offline voice conversion）

```bash
python -m runtime.cli --model assets/weights/your_model.pth --input examples/minimal/input_5s.wav --output outputs/converted.wav --f0-method rmvpe
```

`run.py` 是带检索 / 多种模式的入口（`--mode l2` 为默认）：

```bash
python run.py --audio examples/minimal/input_5s.wav --model assets/weights/your_model.pth --mode l2 --out outputs/example_out.wav
```

### 6. HTTP API + 本地 WebUI

```bash
python -m runtime.api --port 7865 --open
# 浏览器打开 http://127.0.0.1:7865/
```

> ⚠️ API 默认监听 `0.0.0.0`，且没有鉴权（见 [SECURITY.md](SECURITY.md)）。请只在本机或可信局域网使用，不要直接暴露到公网。

## Releases 状态

v0.7.0-alpha 目前只有源码和 git tag `v0.7.0-alpha`，尚无 GitHub Release 包；要拿到 v0.7.0-alpha，目前只能按上面的快速开始从源码运行。

[Releases 页面](https://github.com/jiangchengnay/Retrieval-based-Voice-Conversion-Vulkan-WebUI/releases) 上的包还是旧版：`v0.0.2`（2026-10-11，`RVC-Vulkan-Alpha-0.0.2.zip`，Windows 绿色移动版）和 `v0.0.1-alpha`。想先试便携包可以看那里，但那份代码不等同 v0.7.0-alpha。

## 当前环境记录：变声与训练

以下数字是单机、单模型的实测记录，没有 NVIDIA 对照，不作为性能结论，也不用于横向比较。本仓库没有在受控条件下跑过官方或其他实现的基准；文档中的「官方锚点 ~0.9 s/step」只是外部参考，未在本仓复测。

### 变声（L2 推理实测）

2026-12-12 在 AMD Radeon Pro VII / Windows 上，用模型 `gan1_e50_s4100.pth`（不随仓库分发）跑 `runtime/smoke_test.py`：`vc_infer 8.794 s`，总耗时 `15.273 s`；输出 40 kHz WAV，peak 0.4385 / rms 0.1424（[docs/19 §1.2b](docs/19-验证基线与性能实测.md)）。输入是 `runtime/smoke_test.py` 默认的 `examples/minimal/input_5s.wav`，5 s 示例。

### 训练基线（实验性）

测试环境：AMD Radeon Pro VII（Vega20，16 GB HBM2），Windows 10/11 x64，AMD proprietary Vulkan 驱动 25.8.1，Vulkan API 1.1+（compute），Intel Core i7-4790K（4C/8T，4.0 GHz），32 GB 内存（[docs/29 §1](docs/29-设备兼容矩阵.md)、[docs/19 §2.2](docs/19-验证基线与性能实测.md)）。

2026-12-06 干净窗口实测，3 组 × 4 步，串行、无并发，稳态跳过 step 1，单位 s/step：

| 配置 | s/step | 每样本 | 说明 |
|---|---:|---:|---|
| `batch=1`（`RVC_TRAIN_BATCH_SIZE=1`） | **5.35** | 5.35 | 达到「6 秒一步」 |
| `batch=3`（默认） | **10.23** | **3.41** | 默认批大小；吞吐比 batch=1 快 1.57× |

来源：[docs/19 §2.2](docs/19-验证基线与性能实测.md)、[docs/25 §4](docs/25-性能优化进展台账.md)。原始数据 `C:\rvc_bench_result.txt` 在仓库之外，没有随仓库分发；表中是文档记录值。

`~4.173 s/step`（`batch=1`，2026-12-04）是历史快照，不是当前基线；它的原始数据已在事故中丢失，不可复现，只在 [docs/19 §2.5](docs/19-验证基线与性能实测.md) 留有记录。

同一台机器在带背景负载时测得的数值可与上表相差数倍；`tools/bench/reports/` 中 2026-12-13 的全链路报告自己注明「单步训练含一次性建图/alloc，不是稳态性能结论」。复现脚本在 [`tools/bench/`](tools/bench/)，跑法见该目录的 `README.md`。

## 验证状态

| 项 | 结果 | 依据 |
|---|---|---|
| L1 smoke（device_probe / dll_load / hubert_load / rmvpe_load / f0_extract / feature_extract） | 6/6 PASS | [docs/19 §1.1](docs/19-验证基线与性能实测.md)、[docs/29 §3](docs/29-设备兼容矩阵.md) |
| L2 完整推理 | PASS；`vc_infer 8.794 s`、总耗时 `15.273 s`；输出 40 kHz WAV，peak 0.4385 / rms 0.1424 | [docs/19 §1.2b](docs/19-验证基线与性能实测.md)（2026-12-12，模型 `gan1_e50_s4100.pth`，不随仓库分发） |
| f0 方法 `pm` / `fcpe` | PASS（通过 `run.py`） | [docs/19 §1.6](docs/19-验证基线与性能实测.md) |
| 40 s 长音频（合成正弦） | 33.1 s 完成，输出 39.980 s；无 OOM / VkFailed；非真实语音 | [docs/19 §1.5](docs/19-验证基线与性能实测.md) |
| 训练 `train_main` | 可跑（4 步实测 + 12-06 干净窗口基线） | [docs/19 §2](docs/19-验证基线与性能实测.md)、[docs/22 §7](docs/22-端到端全链路.md) |

## 已知限制与待办

| 项 | 状态 / 说明 |
|---|---|
| 硬件兼容性 | 实测环境是 AMD Radeon Pro VII / Windows / AMD proprietary Vulkan 25.8.1；其他 AMD / Intel / NVIDIA GPU、P104 等尚未测试，不能假设任意 Vulkan 设备都能跑。 |
| WebUI / HTTP API | 入口在 `runtime/api.py`，前端在 `runtime/static/index.html`；路由已经存在，WebUI 的端到端流程尚未跑通。 |
| 实时变声 / VST | `realtime_gui.py`、`infer/rtrvc.py`、`RVCRealtimeVST/` 在树内，v0.7.0-alpha 尚未跑通端到端流程；旧 `runtime/realtime.py` 占位模块已移除（见 [CHANGELOG.md](CHANGELOG.md)）。 |
| 训练链路（实验性） | 长训收敛、听测、`savee` 的 ckpt 转 `.pth` 导出尚未做端到端验证；检索和预处理只验过一部分路径（[docs/22 §7](docs/22-端到端全链路.md)）。 |
| 打包 | v0.7.0-alpha 还没有 GitHub Release 包，目前只有 git tag `v0.7.0-alpha`；Releases 页的 v0.0.2 是旧版。 |
| 引擎构建 | 需要 Zig 0.14.x 与 Vulkan SDK（`glslc`），构建路径必须为 ASCII。[docs/22 §2](docs/22-端到端全链路.md) 与 `AGENTS.md` 的构建参数（`-Doptimize=ReleaseFast`）不一致，待确认。 |
| 历史保留 / 兼容性模块 | `infer/`、`train/`、`webui.py`、`realtime_gui.py`、`i18n/`、`RVCRealtimeVST/` 等不在主运行时路径上；主运行时是 `runtime/` 与 `engine/`（[docs/23](docs/23-项目结构与维护指南.md)）。 |
| CPU 回退 | 没有 Vulkan DLL 时，`runtime/backend.py` 会回退到 NumPy CPU 模式（`RVC_BACKEND=numpy`）；L1 smoke 有记录（7.302 s，Vulkan 4.691 s），没有找到该模式下 L2 的记录；比 Vulkan 慢。 |
| 演示素材 | 仓库里没有截图或转换后的演示音频，演示素材待补。 |
| 代码卫生 / 基建 | 性能基准原始数据未入库，83 处未使用 import，CI workflow 未随 v0.7.0-alpha 提供；跟踪 issue 见 GitHub Issues #1 至 #5。 |

## 架构与文档

```text
engine/                  Zig 0.14 + GLSL compute shader → rvc_core.dll（Vulkan 引擎）
  src/  shaders/
runtime/                 Python 主运行时
  backend.py             RVC_BACKEND=numpy | vulkan（默认 auto，优先 vulkan）
  vulkan_ops.py          算子封装 / 批提交 / 记录
  models/                HuBERT、RMVPE、FCPE、VITS 的纯 NumPy 实现
  dsp/                   音频 IO、切片、重采样、FFT、mel、F0
  train/                 预处理、F0/HuBERT 特征、索引、训练、ckpt 转换
  pipeline.py / vc.py    变声管线
  api.py / static/       HTTP API + WebUI 单页
  smoke_test.py          L1 / L2 自检
run.py                   检索/多模式 CLI 入口
examples/minimal/        示例输入音频 + 示例命令
tools/                   权重下载、基准脚本（tools/bench/）等辅助工具
docs/                    文档（含事故恢复、决策记录、实测台账）
```

- [docs/02-技术架构.md](docs/02-技术架构.md)（引擎 / 后端 / 运行时架构）
- [docs/22-端到端全链路.md](docs/22-端到端全链路.md)（从环境到推理 / 训练的逐级入口）
- [docs/19-验证基线与性能实测.md](docs/19-验证基线与性能实测.md)（L1 / L2 / CPU / 长音频 / 训练实测）
- [docs/25-性能优化进展台账.md](docs/25-性能优化进展台账.md)（当前基线与判负记录）
- [docs/28-WebUI与API规格.md](docs/28-WebUI与API规格.md)（API 路由清单）
- [docs/29-设备兼容矩阵.md](docs/29-设备兼容矩阵.md)（实测设备与未测设备）
- [docs/27-环境变量权威清单.md](docs/27-环境变量权威清单.md)（环境变量表）
- [CHANGELOG.md](CHANGELOG.md)（版本记录：v0.7.0-alpha；原误标 v1.0.0 已撤回 / v0.0.2 / v0.0.1）

部分 docs 是历史快照（例如 docs/21 仍记录 HEAD e000b85），内容可能与当前 HEAD 有出入；以代码、[CHANGELOG.md](CHANGELOG.md) 和 git 历史为准。

## 上游、许可与安全

本项目是基于 [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)（MIT）的独立重写，不是其官方分支，也不是官方替代品；与原项目没有官方从属或背书关系。

许可文件：[LICENSE](LICENSE)（MIT；原版作者与 2026 RVC-Vulkan contributors 的版权行）、[NOTICE](NOTICE)、[AUTHORS](AUTHORS)、[MIT协议暨相关引用库协议](MIT协议暨相关引用库协议)。

安全问题见 [SECURITY.md](SECURITY.md)。漏洞请通过私有渠道报告。HTTP API 默认没有鉴权，请只在本机或可信网络使用。
