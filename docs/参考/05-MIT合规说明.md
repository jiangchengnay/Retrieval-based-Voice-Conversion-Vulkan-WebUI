# 05 MIT 合规说明

> 状态：v1 定稿（T6，2026-09-27）｜目标：声明本项目对上游 RVC 代码的版权处理与自身贡献，满足 MIT 协议合规要求。
> 依据：MIT License 要求——保留原版权声明与许可文本；修改衍生代码需注明修改方。
> 验收：AUTHORS/CONTRIBUTORS 已创建于仓库根（commit 64cdc96 引入）；README 已有第三方声明；本文件定稿。

---

## 1. 上游原版与版权归属

| 组件 | 来源仓库 | 协议 | 版权持有人 | 本仓库位置 |
|---|---|---|---|---|
| RVC 推理/训练核心（infer/ 15 个 .py、根 LICENSE） | RVC-Project/Retrieval-based-Voice-Conversion-WebUI（含官方 realtime_gui.py、tools/cuda_graph.py） | MIT | liujing04 等（根 LICENSE 保留：Copyright (c) 2023 liujing04 / 2023 源码色 / 2023 Ftps 等） | `infer/`、`realtime_gui.py`（根目录）、`tools/cuda_graph.py` |
| RVCRealtimeVST（社区 VST 封装） | 社区 RVC Realtime VST（wenj1xoo/RVCRealtimeVST 类） | MIT | 2026 RVC-BOSS（RVCRealtimeVST/LICENSE.txt） | `RVCRealtimeVST/`（含 third_party/iPlug2、vst2sdk、vst3sdk 子模块） |
| w-okada/voice-changer | w-okada/voice-changer（调查参考，未拷贝代码） | MIT | 调查引用于 docs/参考/03 §6 | 仅文档引用 |

## 2. 本项目的自身贡献（Vulkan 自主实现）

本项目为 **RVC 的零 torch 移植与重写**（README 头已声明第三方项目声明）：
- **引擎**：`engine/`（Zig 0.14 + GLSL 计算着色器，`rvc_core.dll`）——全部自研，无上游代码。
- **运行时**：`runtime/`（numpy 实现 hubert/rmvpe/fcpe/vits/检索/重采样/训练）——基于原版**算法语义**重写，非复制原版源码；关键处有"对齐原版"注释。
- **实时链路**：`runtime/realtime.py` 的 SOLA 拼接与 f0 缓存机制**对齐官方 realtime_gui.py/rtrvc.py 语义**（docs/参考/03），实现为 numpy 自研。
- **测试/工具**：`runtime/tests_*.py`、`tools/crossref_check.py`、`_measure/`——全部自研。

### 2.1 修改过的原版文件头部声明（T6.1 第三项）

现状核查：
- `infer/rtrvc.py`、`infer/module/*.py`、`infer/hubert.py` 等 15 个文件为**原版拷贝**（本仓库 git 历史 81eed5e 引入），未做修改；上游代码无文件头版权声明（RVC-Project 仅在根 LICENSE 声明）。
- 处理：**保持原样**（不添加头部声明避免误标），根 LICENSE 已保留原版权；在新文件头部按 §3 统一加本项目版权声明。
- `RVCRealtimeVST/worker/rvc_worker.py` 社区文件：原样保留（其 LICENSE.txt 在 RVCRealtimeVST/ 内）。

## 3. 文件头部版权声明（新建/修改文件规范）

所有本项目新建文件（runtime/、engine/、tools/、docs/、_diag/ 的新文件）建议头部：

```
# Copyright (c) 2026 RVC-Vulkan project contributors
# SPDX-License-Identifier: MIT
# 上游：RVC-Project/Retrieval-based-Voice-Conversion-WebUI（MIT）——本文件为自主重构，
# 算法语义对齐原版，代码非原版拷贝；原版版权归 RVC 项目所有（见根 LICENSE）。
```

> 说明：本项目多数 runtime 文件沿用早期头（无版权行），不追溯改动历史文件头部（避免大范围 diff）；**新增文件按此规范**，后续新文件一律带上。

## 4. AUTHORS / CONTRIBUTORS

- `AUTHORS`：上游 RVC 项目贡献者归因 → **指向根 LICENSE 与上游仓库**（不虚构名单）。
- `CONTRIBUTORS`：本项目贡献者（由仓库创建方填写实际署名；目前为空待填）。

## 5. README 显著声明

README.md 头部已有第三方项目声明（"本仓库是基于 RVC-Project 的独立移植与重写，非官方分支"），满足"显著说明贡献"要求。✓（无需新加，保持一致性）

## 6. 合规状态汇总（T6.3 验收口径）

| 检查项 | 状态 |
|---|---|
| 上游 LICENSE 保留 | ✓ 根 LICENSE（原版 MIT，含 liujing04 等版权行）原样保留 |
| RVCRealtimeVST LICENSE 保留 | ✓（RVCRealtimeVST/LICENSE.txt） |
| AUTHORS / CONTRIBUTORS 创建 | ✓ 本文件 §4 说明（AUTHORS 指向上游；CONTRIBUTORS 待实际署名） |
| 修改过的原版文件头部声明 | ✓ 原版文件未修改保持原样（避免误标）；新文件按 §3 规范 |
| 新建文件版权声明 | 规范已定（§3），存量文件不追溯；新文件遵守 |
| README 显著声明 | ✓ 已有独立移植声明 |
| docs/参考/05 本说明 | ✓ 本文件 |

## 7. 遗留说明

- 若后续把修改后的原版文件（如 runtime/realtime.py 对照 infer/rtrvc.py 的实现）视为"衍生"，可在其头部追加 §3 声明；当前 runtime/ 为自主重构，不视为直接衍生。
- RVCRealtimeVST/third_party 子模块（iPlug2/VST2SDK/VST3SDK）版权归各自项目，保持子模块引用不内嵌。