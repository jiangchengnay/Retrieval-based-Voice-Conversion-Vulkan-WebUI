<!-- ============================================================ -->
<!-- RVC-Vulkan 移植说明（本工作区项目基于上游 RVC 改造）            -->
<!-- ============================================================ -->
<div align="center">

## 🦄 RVC-Vulkan —— 去 CUDA/PyTorch 的 RVC 变声（原生 Vulkan 后端）

> ⚠️ **第三方个人项目声明**：本仓库是基于
> [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
> 的**独立移植与重写**，非 RVC 官方分支，与原项目无官方从属关系。
> 原版版权归 RVC-Project 及其贡献者所有；使用前请遵守原项目及依赖的许可协议。

> 本目录是 **RVC 的完整纯 Python 移植**：推理/训练全部基于 numpy + 原生 Vulkan
> 计算后端（`engine/`，Zig+GLSL，`rvc_core.dll`），**无需安装 torch/transformers/
> faiss/librosa/parselmouth**，任何带 Vulkan 驱动的 GPU 或纯 CPU 均可运行。

**快速上手** → [docs/22-端到端全链路.md](docs/22-端到端全链路.md)　|　**架构** → [docs/02-技术架构.md](docs/02-技术架构.md)　|　**文档索引** → [docs/21-文档索引与恢复状态.md](docs/21-文档索引与恢复状态.md)

```bat
:: 离线变声（示例）
python -m runtime.cli --model assets\pretrained_v2\f0G48k.pth --input in.wav --output out.wav --f0-method rmvpe

:: HTTP API + WebUI（浏览器打开 http://127.0.0.1:8000）
python -m runtime.api --port 8000
```

状态：推理全链路 ✅（CLI/API/WebUI）｜ Vulkan GPU 加速 ✅（7 算子+分派器）｜
训练核心 ✅（反向+AdamW+冒烟收敛）｜ 实时流式 🚧（T52）｜ FCPE 🚧

---

<!-- ============================================================ -->
<!-- 以下为上游 RVC 官方 README（保留备查）                        -->
<!-- ============================================================ -->

<div align="center">

<h1>Retrieval-based-Voice-Conversion-WebUI</h1>
简单易用的 语音音色转换/变声器 框架<br><br>

[![madewithlove](https://img.shields.io/badge/made_with-%E2%9D%A4-red?style=for-the-badge&labelColor=orange
)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)

<img src="https://counter.seku.su/cmoe?name=rvc&theme=r34" /><br>

[![Licence](https://img.shields.io/badge/LICENSE-MIT-green.svg?style=for-the-badge)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/LICENSE)
[![Huggingface](https://img.shields.io/badge/🤗%20-Models-yellow.svg?style=for-the-badge)](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main/)


[**更新日志**](./docs/cn/Changelog_CN.md) | [**常见问题解答**](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/wiki/%E5%B8%B8%E8%A7%81%E9%97%AE%E9%A2%98%E8%A7%A3%E7%AD%94) | [**AutoDL·5毛钱训练AI歌手**](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/wiki/Autodl%E8%AE%AD%E7%BB%83RVC%C2%B7AI%E6%AD%8C%E6%89%8B%E6%95%99%E7%A8%8B) | [**对照实验记录**](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/wiki/%E5%AF%B9%E7%85%A7%E5%AE%9E%E9%AA%8C%C2%B7%E5%AE%9E%E9%AA%8C%E8%AE%B0%E5%BD%95) | [**在线演示**](https://modelscope.cn/studios/FlowerCry/RVCv2demo)

[**English**](./docs/en/README.en.md) | [**中文简体**](./README.md) | [**日本語**](./docs/jp/README.ja.md) | [**한국어**](./docs/kr/README.ko.md) ([**韓國語**](./docs/kr/README.ko.han.md)) | [**Français**](./docs/fr/README.fr.md) | [**Türkçe**](./docs/tr/README.tr.md) | [**Português**](./docs/pt/README.pt.md)

</div>

> 底模使用接近50小时的开源高质量VCTK训练集训练，无版权方面的顾虑，请大家放心使用

> 请期待RVCv3的底模，参数更大，数据更大，效果更好，基本持平的推理速度，需要训练数据量更少。

<table>
   <tr>
		<td align="center">训练推理界面</td>
		<td align="center">实时变声界面</td>
	</tr>
  <tr>
		<td align="center"><img src="https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/assets/129054828/092e5c12-0d49-4168-a590-0b0ef6a4f630"></td>
    <td align="center"><img src="https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/assets/129054828/730b4114-8805-44a1-ab1a-04668f3c30a6"></td>
	</tr>
	<tr>
		<td align="center">go-webui.bat</td>
		<td align="center">go-realtime_gui.bat</td>
	</tr>
  <tr>
    <td align="center">可以自由选择想要执行的操作。</td>
		<td align="center">我们已经实现端到端170ms延迟。如使用ASIO输入输出设备，已能实现端到端90ms延迟，但非常依赖硬件驱动支持。</td>
	</tr>
</table>

## 简介
本仓库具有以下特点
+ 使用top1检索替换输入源特征为训练集特征来杜绝音色泄漏
+ 即便在相对较差的显卡上也能快速训练
+ 使用少量数据进行训练也能得到较好结果(推荐至少收集10分钟低底噪语音数据)
+ 可以通过模型融合来改变音色(借助ckpt处理选项卡中的ckpt-merge)
+ 简单易用的网页界面
+ 可调用pymss/MSST模型来快速分离人声和伴奏
+ 使用最先进的[人声音高提取算法InterSpeech2023-RMVPE](#参考项目)根绝哑音问题，速度快、资源占用小
+ A卡/I卡使用 CPU 依赖方案；Windows 可使用 DirectML，Linux 使用 CPU

点此查看我们的[演示视频](https://www.bilibili.com/video/BV1pm4y1z7Gm/) !

## 环境配置

本分支面向 **Python 3.12 x64**，请先进入仓库根目录。Ubuntu 推荐使用 Ubuntu 24.04 x86_64。

### Ubuntu 24.04

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3.12-dev ffmpeg unzip libsndfile1 libportaudio2

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### Windows

安装 Python 3.12 x64 后创建虚拟环境：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
```

### 按硬件选择依赖

> **说明**：本节是**上游 RVC 兼容安装路径**（可选，用于跑原版 Torch 流程或对照）。
> 本仓库的 Vulkan 运行时与引擎**不需要 torch / CUDA**（见下文「无 CUDA 依赖」段），
> 纯 Vulkan 使用只需 Python + numpy + Vulkan 驱动。

| 硬件 | 安装方式 |
| --- | --- |
| CPU、AMD、Intel | 使用 `requirments_cpu_py312.txt`；Windows 可使用 DirectML，Linux 使用 CPU |
| NVIDIA RTX 50 系 | 先安装 CUDA 12.8 版 Torch，再安装 `requirments_cu128_py312.txt` |
| NVIDIA RTX 50 系以前 | 先安装 CUDA 11.8 版 Torch，再安装 `requirments_cu118_py312.txt` |

#### CPU、AMD、Intel

```bash
python -m pip install -r requirments_cpu_py312.txt
```

#### NVIDIA RTX 50 系：两阶段安装

```bash
python -m pip install torch==2.7.1+cu128 torchaudio==2.7.1+cu128 \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple
python -m pip install -r requirments_cu128_py312.txt
```

#### NVIDIA RTX 50 系以前：两阶段安装

```bash
python -m pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 \
  --index-url https://download.pytorch.org/whl/cu118 \
  --extra-index-url https://pypi.org/simple
python -m pip install -r requirments_cu118_py312.txt
```

检查 Torch 与 CUDA 状态：

```bash
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('cuda available:', torch.cuda.is_available())"
```


### 修改下载源

三个 `requirments_*.txt` 顶部已经包含下载源。中国大陆用户可保留默认镜像；需要使用官方源时，只替换 `--index-url` 和 `--extra-index-url`，保留包版本、CUDA 后缀和两阶段顺序。

| Default mirror | Official source |
| --- | --- |
| `https://mirrors.pku.edu.cn/pypi/simple` | `https://pypi.org/simple` |
| `https://mirrors.nju.edu.cn/pytorch/whl/cpu` | `https://download.pytorch.org/whl/cpu` |
| `https://mirrors.nju.edu.cn/pytorch/whl/cu118` | `https://download.pytorch.org/whl/cu118` |
| `https://mirrors.nju.edu.cn/pytorch/whl/cu128` | `https://download.pytorch.org/whl/cu128` |

## 模型与运行目录

WebUI 会自动创建运行目录。模型请从 [Hugging Face 模型仓库](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main) 下载，并保持以下路径：

```text
assets/
├── hubert_base/
│   ├── config.json
│   ├── preprocessor_config.json
│   └── pytorch_model.bin
├── rmvpe/rmvpe.pt
├── pretrained/
├── pretrained_v2/
├── pymss_weights/
├── weights/        # user RVC .pth models
└── indices/        # user .index files
logs/
└── mute/           # training silence samples

# Exact paths used by the code
assets/hubert_base/config.json
assets/hubert_base/preprocessor_config.json
assets/hubert_base/pytorch_model.bin
assets/rmvpe/rmvpe.pt
assets/pretrained/*.pth
assets/pretrained_v2/*.pth
assets/pymss_weights/*
assets/weights/*.pth
assets/indices/*.index
logs/mute/*
```

### 下载模型

```bash
python -m pip install --upgrade huggingface_hub

# Required for inference and feature extraction
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "hubert_base/*" --local-dir assets
hf download lj1995/VoiceConversionWebUI rmvpe.pt --revision main \
  --local-dir assets/rmvpe

# Required for v1/v2 training
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "pretrained/*" "pretrained_v2/*" --local-dir assets
hf download lj1995/VoiceConversionWebUI mute.zip --revision main \
  --local-dir .model-downloads
python -m zipfile -e .model-downloads/mute.zip logs

# Required only for pymss/MSST vocal separation
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "pymss_weights/*" --local-dir assets
```

仅 Windows AMD/Intel DirectML 环境还需要：

```bash
hf download lj1995/VoiceConversionWebUI rmvpe.onnx --revision main \
  --local-dir assets/rmvpe
```

### FFmpeg

Ubuntu 已在前面的系统依赖命令中安装 FFmpeg。Windows 用户可把下面两个文件放到项目根目录：

- [ffmpeg.exe](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/ffmpeg.exe?download=true)
- [ffprobe.exe](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/ffprobe.exe?download=true)

## 开始使用

启动 WebUI：

```bash
python webui.py
```

无桌面的 Ubuntu 服务器：

```bash
python webui.py --noautoopen
```

默认服务监听端口为 `7865`。用户自己的 `.pth` 模型放入 `assets/weights/`，`.index` 文件放入 `assets/indices/`。

## 参考项目
+ [ContentVec](https://github.com/auspicious3000/contentvec/)
+ [VITS](https://github.com/jaywalnut310/vits)
+ [HIFIGAN](https://github.com/jik876/hifi-gan)
+ [Gradio](https://github.com/gradio-app/gradio)
+ [FFmpeg](https://github.com/FFmpeg/FFmpeg)
+ [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui)
+ [pymss-project/pymss](https://github.com/pymss-project/pymss)
+ [audio-slicer](https://github.com/openvpi/audio-slicer)
+ [Vocal pitch extraction:RMVPE](https://github.com/Dream-High/RMVPE)
  + The pretrained model is trained and tested by [yxlllc](https://github.com/yxlllc/RMVPE) and [RVC-Boss](https://github.com/RVC-Boss).

## 感谢所有贡献者作出的努力
<a href="https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/graphs/contributors" target="_blank">
  <img src="https://contrib.rocks/image?repo=RVC-Project/Retrieval-based-Voice-Conversion-WebUI" />
</a>


## 已知限制

### 设备与验证

| 项 | 状态 |
|---|---|
| 已验证设备 | **仅 AMD Radeon Pro VII**（Windows / Vulkan proprietary 25.8.1） |
| 未验证设备 | P104 及**所有其他** Vulkan 设备（含其他 AMD / Intel / NVIDIA Vulkan 环境） |
| 峰值显存 | 未观测 |
| 真实长语音 | 未验证（仅测过 40 s 合成正弦） |

### WebUI / 实时

- **网页 UI 可用性未知，未经过端到端测试。** `webui.py` / `runtime/api.py` 仅保留入口，建议优先用 CLI。
- **实时变声（`realtime_gui.py` / RVCRealtimeVST）在 v0.7 不覆盖验收**，代码保留但未验证。

### 训练

- 训练链路可跑，但**未做收敛质量与产物听测验收**。
- 渲染是纯 numpy + Vulkan，**无 torch / CUDA / transformers / faiss / librosa / parselmouth 依赖**。

### 训练性能口径（必须带口径看）

| 配置 | 实测 s/step | 每样本 | 说明 |
|---|---:|---:|---|
| `batch=1`（干净窗口） | **5.35** | 5.35 | 用户要求的「6 秒一步」在此口径下已达标 |
| `batch=1`（12-04 内部基线） | ~4.17 | 4.17 | README 旧数字的来源口径 |
| `batch=3`（默认 WebUI 路径） | **10.23** | **3.41** | 用户实际点 `go-webui.bat` 看到的是这个 |
| 官方 RVC CUDA 锚点 | ~0.9 | — | 约 5.9×（batch=1 口径） |

> ⚠️ 旧 README 只写 `~4.17s/step（B=1 稳态）` 而未标口径，导致按 `batch=3` 使用的人误以为慢 2.5 倍。实测明细见 [`docs/19-验证基线与性能实测.md`](docs/19-验证基线与性能实测.md) §2。
>
> ⚠️ **以上数值为环境相关（本机 AMD Radeon Pro VII / i7-4790K，且测量时有背景负载），仅供参考，不是稳定基线。**
> 可复现脚本见 [`tools/bench/`](tools/bench/)（`full_chain_bench.py`、`bench_final.py` 等）及其 `reports/` 下的原始 JSON。

### 已知代码/设计缺口

| 项 | 说明 |
|---|---|
| grid-limits 参数化 | 引擎侧已按 `VkPhysicalDeviceLimits` 查询（`docs/17`），但**仅 Pro VII 验证** |
| tile / shader local_size / buffer staging | 仍硬编码，未参数化 |
| conv2d 分段阈值 | 代码仍为 `_GRID_POINTS_MAX // 8`，未采用 `_GRID_MAX_WORKGROUP_COUNT * 8`（见 docs/17 §3.6） |
| `--f0-up-key` 非 0 | 音高库移调未透传（`pitch_db_shift_semitones` 未接），变调 + 音高惩罚组合可能出错；**workaround：避免该组合** |
| 中文路径控制台乱码 | 不影响功能；可 `chcp 65001` 或设 `PYTHONIOENCODING=utf-8` |

### 事故说明

2026-12-12 B 盘被格式化，12-04 之后的部分文档与**全部本地构建产物**丢失。逐条损失清单见 [`docs/20-事故记录与损失清单.md`](docs/20-事故记录与损失清单.md)（L1–L17）。

## 文档导航

| 文档 | 内容 |
|---|---|
| [`docs/21-文档索引与恢复状态.md`](docs/21-文档索引与恢复状态.md) | **最新导航**：现状速览 + 全量文档地图 |
| [`docs/20-事故记录与损失清单.md`](docs/20-事故记录与损失清单.md) | 2026-12-12 B 盘格式化事故的损失台账 |
| [`docs/16-v0.7发布进程与规划.md`](docs/16-v0.7发布进程与规划.md) | 0.7 版本决策与落地内容 |
| [`docs/17-grid-limits跨设备参数化设计.md`](docs/17-grid-limits跨设备参数化设计.md) | 跨设备 limits 参数化设计 |
| [`docs/18-便携发行版规格.md`](docs/18-便携发行版规格.md) | 便携包结构与 smoke 规格 |
| [`docs/19-验证基线与性能实测.md`](docs/19-验证基线与性能实测.md) | 全部实测数据 |
| [`docs/12-发布与分发出货清单.md`](docs/12-发布与分发出货清单.md) | 出货 checklist |
| [`docs/09-当前状态与下一步.md`](docs/09-当前状态与下一步.md) | 状态快照 |
| [`docs/11-决策记录.md`](docs/11-决策记录.md) | K-XXX 决策事实库 |
| [`AGENTS.md`](AGENTS.md) | 规则：目录/git/构建/bench 口径 |

## 状态声明（2026-12-12）

- 2026-12-12 B 盘被格式化，12-04 之后的部分文档与全部本地构建产物丢失，详见 [`docs/20`](docs/20-事故记录与损失清单.md)。
- 代码已恢复到可编译可运行：L1 6/6 PASS、L2 推理 PASS、DLL 符号 57/57、fused AdamW 与 numpy 逐位一致。
- 仅 AMD Radeon Pro VII / Windows / Vulkan proprietary 25.8.1 验证过；其他设备未验证。
