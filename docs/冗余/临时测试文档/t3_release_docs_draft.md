# T3 发布文档草案（供整合包正式发布引用）

> 状态：**草案（DRAFT）**｜生成：2026-09-27｜依赖：`_diag/t3_vendor_ready.md`（b289942f）、`_diag/vk07_packaging.md`（validateonly 实跑）、`_diag/t3_remaining_ready.md`（最终核验）
> 本文是整合包使用说明 / 版本号 / 校验 / 已知限制的**草稿蓝本**，正式发布前需按 `t3_remaining_ready.md` 清单补齐前置后转正。

---

## 1. 使用说明（草案）

### 1.1 解压即用（受限）

本整合包**包含嵌入式 Python 3.11.9（amd64，官方 embeddable 分发包）**，存放于包内 `python\` 目录，**用户无需自行安装 Python**。依赖以 `Lib\site-packages` 方式随包内置。

> ✅ T3 收尾后：vendor 已覆盖**核心数值/音频依赖 + WebUI 依赖**（numpy/scipy/soundfile/packaging/av + fastapi/uvicorn/pydantic-v1 及传递依赖，323.05 MB / 6557 文件，见 §4 L1）。`check` / `cli` / `webui` 模式开箱可用；`realtime` 模式当前包内不可用（见 §4 L2）。

### 1.2 一键启动

解压到任意无空格路径（如 `D:\rvc-vulkan`），双击 `rvc.cmd`：

| 命令 | 用途 |
|---|---|
| `rvc.cmd`（或 `webui`） | 启动 WebUI，浏览器打开 `http://127.0.0.1:7865`（vendor 已内置 fastapi 系依赖，开箱即用） |
| `rvc.cmd cli --help` | 命令行推理（开箱可用，vendor 兼容） |
| `rvc.cmd realtime` | 实时变声 GUI（**实验性；当前整合包未包含 `runtime.realtime_gui` 模块，该模式暂不可用**，实时功能由独立重写链维护，见 §4 L2） |
| `rvc.cmd check` | 自检：引擎 DLL 存在性 + create/destroy 往返探测（P-BE-015） |
| `rvc.cmd help` | 帮助 |

启动逻辑（`rvc.cmd` 内）：
1. python 查找顺序：`python\python.exe`（内置）→ `.venv\Scripts\python.exe` → PATH；
2. 引擎 DLL 硬检查：`engine\zig-out\bin\rvc_core.dll` 缺失即拒绝启动；
3. 依赖检查：`import numpy,scipy,soundfile` 缺失才提示 `pip install -r requirements-vulkan.txt`。
4. **默认模式为 webui**——T3 收尾后 vendor 已内置 `fastapi/uvicorn/pydantic-v1`，首次双击 `rvc.cmd` 即可正常启动 WebUI（详见 §4 L1）。

### 1.3 硬件与驱动要求

- 系统：Windows 10+；
- 显卡：**AMD Radeon Pro VII（Vega20）**，需安装支持 Vulkan 的驱动；
- 其他 GPU 未验证：引擎 workgroup 网格上限硬编码为 Radeon Pro VII（P-BE-006），换卡可能越界（实测值 65535），验证责任自负；可用 `rvc.cmd check` 在当前机器探测。

### 1.4 模型权重

- 包内 **不含** 任意模型权重（发布红线：不打包模型）；
- 使用包内 `tools\download_weights.py` / `tools\download_fcpe.py` 下载，或发布时以 `-WithAssets` 显式选择携带；
- 权重为**自研兼容 .pth**（zip 容器），由 `torch_compat.py` 纯 Python 读取（兼容 torch 1.6~2.5 旧布局与 2.6+ 新布局），**无需安装 PyTorch**。

### 1.5 训练（源码运行态）

整合包定位为推理分发；训练请使用仓库源码方式（`runtime/api.py` 的 Train 页 / `runtime/cli.py`），训练计算走 numpy CPU 路径（见 §4 L3）。

---

## 2. 版本号建议

- 沿用 **v0.99.0**（`tools/package_vulkan.ps1` 默认 -Version="0.99.0"，与 `docs/发布说明-v0.99.0.md` 一致）；
- 包命名：`rvc-vulkan-v0.99.0-<yyyyMMdd>.zip`（日期 = 正式打包日，沿用 trial 命名模式）；
- 建议**不升版本号**：vendor 与打包管线均为 0.99.0 的既定发布内容，本次只是补完剩余前置；若 webui 补装方案落地为本包内置，可在包内 `VERSION.txt` 的 built/mode 行体现构建差异，无需改主版本号。

---

## 3. SHA256SUMS / VERSION.txt 校验

包内生成（由 `package_vulkan.ps1` 写入）：

| 文件 | 内容 | 校验用途 |
|---|---|---|
| `VERSION.txt` | package/version/built/mode/engine DLL sha256/支持范围/P-BE-006/P-BE-015/license 说明 | 包身份与风险声明 |
| `SHA256SUMS.txt`（包内） | 逐文件 SHA256 | 解压后逐文件校验完整性 |
| `<base>.SHA256SUMS.txt`（包外，zip 旁） | 292 行，**含 zip 自身哈希** + 逐文件 | 传输校验 |

用户校验方法（Windows）：
```powershell
# 逐文件校验（包内）
Get-FileHash -Algorithm SHA256 -Path .\* | Select-Object Hash,Path
# 或与包外清单比对
certutil -hashfile rvc-vulkan-v0.99.0-<date>.zip SHA256
```

---

## 4. 已知限制（如实声明）

**L1（已解决，T3 收尾）· webui 依赖已内置 vendor**
- vendor（323.05 MB / 6557 文件）现含：`numpy scipy soundfile packaging av pip setuptools wheel` + **WebUI 依赖 `fastapi==0.99.0 uvicorn==0.22.0 pydantic==1.10.13`（pydantic v1，因 fastapi<0.100 需 v1）**，及传递依赖 `cffi pycparser typing_extensions starlette==0.27.0 anyio==4.15.1 click==8.5.0 h11==0.16.0 idna==3.20`；
- `runtime/api.py` 顶层 `from fastapi import ...` 硬导入已随包满足 → **默认 webui 模式开箱可用，无需联网补装**；
- 未内置（刻意排除）：`gradio`（根 webui.py 已被排除出包，webui 走 runtime/api.py 零 gradio）、`sounddevice/FreeSimpleGUI/numba`（realtime 依赖，当前包内 realtime 不可用，见 L2）。

**L2（发布阻断已转标注）· realtime 模块实验性、整合包未包含**
- `rvc.cmd realtime` 调用 `python -m runtime.realtime_gui`，但**当前整合包未包含 `runtime\realtime_gui.py` 模块**（仓库 runtime\ 下无该源码，仅 `__pycache__` 有 pyc 残留；根目录另有 50 KB 的 `realtime_gui.py`，与 trial 包内 36 KB 版本不同源）；
- **结论（T3 收尾决定）：realtime 为实验性模式，整合包不提供该模块，`rvc.cmd realtime` 暂不可用**；实时功能由独立重写链维护，文档如实标注即可，**不复制/不新建 realtime_gui.py 进包**。

**L3 · 训练走 numpy CPU / 无 GPU 加速**
- 训练 GPU 化默认关闭（`RVC_TRAIN_CONV1D_BWD_GPU=1` 显式启用，单步 -33%）；本包不承诺训练 GPU 加速。

**L4 · numba 缺失（性能影响，非阻断）**
- vendor 不含 numba（optDeps 声明但本次未装）；运行时全部 try/except 回退 numpy，功能可用，仅性能影响。

**L5 · 实时设备模式不可实时（既定结论 VK-03）**
- 稳态单块 367 ms vs 块长 250 ms；文件模式稳定，设备模式不承诺实时。

**L6 · 支持设备窄**
- 仅验证 Windows 10+ / AMD Radeon Pro VII（Vega20）；其他设备自负责任。

**L7 · zip 条目反斜杠**
- PS 5.1 `Compress-Archive` 产物用 `\` 分隔符；Windows 资源管理器/7-Zip/Expand-Archive 正常，非 Windows 标准 zip 工具不保证；发布平台仅 Windows。

**L8 · cffi/pycparser 意外随包（轻微）**
- 脚本注释声明"cffi: NOT vendored"，实际因 av 传递依赖带入 `cffi==2.1.1 pycparser==3.0`；无硬导入点（ctypes 直调），运行时无害，建议下次 vendor 时确认来源并在注释修正。

---

## 5. 转正前置清单（摘要）

1. ~~解决 L1（webui 依赖）~~ **已完成**：vendor 已内置 fastapi/uvicorn/pydantic-v1（见 §4 L1），"解压即用"兑现；
2. **L2（realtime）已转标注**：整合包不包含 `runtime.realtime_gui` 模块，`rvc.cmd realtime` 标注为"实验性/暂不可用"（独立重写链维护）；
3. **结构审计整改已完成**（tools/ 仅保留下载脚本、dist/测试/--help 排除、engine 仅保留 rvc_core.dll，详见 `t3_remaining_ready.md` §2 审计表与 §7 实施结果）；
4. 实跑完整打包（默认模式）→ 包内 `rvc.cmd check` 冒烟 → WebUI 冒烟 → 178s 全长实测补足（打包步骤本次仅 -ValidateOnly，未出包）；
5. 全部完成后由用户决定 git commit（本次不提交）。