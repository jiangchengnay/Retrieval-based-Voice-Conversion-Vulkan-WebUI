# T3 剩余工作核验报告 — READY

> 子代理核验完成｜2026-09-27｜上游：b289942f `_diag/t3_vendor_ready.md`、`_diag/vk07_packaging.md`、`docs/发布说明-v0.99.0.md`
> 红线遵守声明：未修改 runtime/、engine/ 与 b289942f 全部 tools 脚本（全程只读）；未 git commit；**未启动任何训练/推理服务**（训练代理 PID 16976 未触碰）；未删除任何历史文件；0 字节 `python` 文件未删除（建议见 §4）。

---

## 1. rvc.cmd 一键启动核验（静态，未实际启动 GUI）

### 1.1 核验方式与红线边界

- 逐行静态审读 `tools/rvc.cmd.template`（100 行）并比对 `_tmp\gf_unpack\...\rvc.cmd`（trial 样例产物，一致）；
- 对 vendor python 执行 **import 冒烟**（非 GUI、非推理服务）：`numpy/scipy/soundfile` → PASS；`fastapi/uvicorn/sounddevice/numba` → ModuleNotFoundError（预期命中，证明缺口，exit 1 属预期）；
- 未执行 `rvc.cmd` 本身、未开服务端口。**全部为静态 + import 级核验，输出标为「静态核验」**。

### 1.2 核验结论表

| 检查项 | 结论 | 证据 |
|---|---|---|
| python 查找顺序 vendored>venv>PATH | ✅ PASS | template L23-26：`python\python.exe` → `.venv\Scripts\python.exe` → `set "PY=python"` |
| `python311._pth` 非 isolated 关键行 | ✅ PASS | vendor `python311._pth` = `{python311.zip, ., Lib\site-packages, import site}`（embeddable 可导入 site-packages 的关键） |
| engine DLL 硬检查 | ✅ PASS | template L36-41；`engine\zig-out\bin\rvc_core.dll` 存在（1.7 MB） |
| 依赖检查 `import numpy,scipy,soundfile` | ✅ PASS（对 vendor 而言通过 → **不触发 pip 安装**） | template L44-54；vendor 三包均装 → 条件分支不进 |
| 模式路由 webui/cli/realtime/check/help | ✅ PASS（路由逻辑正确） | template L56-62 |
| **cli 模式 vendor 兼容性** | ✅ PASS | `runtime/cli.py` = 纯 stdlib+numpy+torch_compat+包内模块，无 fastapi/uvicorn 依赖 |
| **check 模式 vendor 兼容性** | ✅ PASS（需 numpy + 引擎 DLL） | template L70 仅 `from runtime import backend`；backend.py 顶层 numpy |
| **webui 模式 vendor 兼容性** | ❌ FAIL（发布阻断，无法静态消除） | `runtime/api.py` L24-25 顶层 `from fastapi import ...` + L938 `import uvicorn`；**vendor 无 fastapi/uvicorn/pydantic/gradio** → 分类版双击 `rvc.cmd`（默认 webui）启动即 ModuleNotFoundError |
| **realtime 模式 vendor 兼容性** | ❌ FAIL（模块级缺失） | `rvc.cmd` L90 调 `python -m runtime.realtime_gui`；**当前仓库 `runtime\` 无 realtime_gui.py**（仅 `__pycache__\realtime_gui.cpython-311.pyc` 残留；根目录另有 50 KB realtime_gui.py，trial 包内为 36 KB 版本——源漂移） |
| vendor 完整性（312.83 MB / 6022 文件） | ⚠️ 部分 | 仅核心数值/音频依赖（numpy/scipy/soundfile/packaging/av + pip/setuptools/wheel/typing_extensions + 传递 cffi/pycparser）；**缺 fastapi/uvicorn/pydantic/gradio/sounddevice/FreeSimpleGUI/numba** |

### 1.3 关键结论（必须上报）

1. **webui 依赖缺口是发布阻断项**：vendor 无任何 Web/实时依赖，而 `rvc.cmd` 默认模式是 webui、依赖检查又只测 numpy/scipy/soundfile（vendor 全有 → 跳过安装）→ 用户解压即点 `rvc.cmd` 必然 `ModuleNotFoundError: fastapi`。这不是 rvc.cmd 逻辑 bug，而是 **vendor 目标集（coreDeps）与 distribution 默认入口（webui）不匹配**。
2. **realtime 模块源漂移**（第二个阻断项）：`runtime.realtime_gui` 源码缺失。
3. **cli / check 模式在纯 vendor 下可用**：整合包作为「CLI 推理器」是自洽的。

---

## 2. 整合包结构审计表（设计 vs 实际）

数据来源：`tools/package_vulkan.ps1 -ValidateOnly -PythonVendorDir _pkg\vendor\python` **实跑成功** → `_diag/vk07_packaging.md`（2026-09-27 04:21:16 我的这次跑，非 b289942f 旧版 4:13:26）。

### 2.1 实测清单总览

- 清单文件数：**315**（含生成条目 rvc.cmd / VERSION.txt），未压缩 **14.56 MB**；vendor 整目录复制为 `python\`（6022 文件 / 312.83 MB，import 自检 PASS）；
- 排除规则逐条核对：**全部 PASS**（_diag/_measure/_tmp_*/.tmp_*/_pkg/_tmp/workspaces/logs/models/校验/输出/__pycache__/*.wav/*.pkf/*.pyc/.git/infer/RVCRealtimeVST/runtime tests_*/assets）；
- 引擎 DLL 存在：True；
- 造包时生成的伪条目：`rvc.cmd`、`VERSION.txt`。

### 2.2 设计 vs 实际差异表

设计目标树（来自 t3_vendor_ready §4）+ ValidateOnly 实际分组（vk07_packaging 4:21:16）：

| 路径/组 | 设计 | 实际（ValidateOnly） | 差异判定 |
|---|---|---|---|
| `python\`（vendor） | 内置 3.11.9 | 6022 文件 / 312.83 MB；import PASS | ✅ 一致 |
| `runtime\`（剔 tests/__pycache__） | 运行时模块 | 48 文件 / 828.5 KB | ✅ 一致（tests_* 已排除） |
| `engine\zig-out\bin\rvc_core.dll` | DLL 存在性检查 | engine 组 53 文件 / 7352.6 KB | ⚠️ **engine 组 53 文件的组成待细分**：zig-out 含多版本变体（.bak/.debug/.releasefast/.new/.old/pdb/lib），排除规则只命中 `rvc_core.dll.*`（.bak/.debug 等带点变体），**`rvc_core_new.dll` / `rvc_core_old.dll` / `rvc_core.pdb` / `rvc_core.lib` 不会被排除** → 会全部进包 |
| `configs\` | 配置 | 7 文件 / 14.8 KB | ✅ 一致 |
| `docs\cn\` | 中文文档 | docs 组 6 文件 / 57.1 KB | ✅（cn 3 文件；docs 根发布说明/ROADMAP/项目总入口 3 文件进包，与设计 docs\cn\ 略宽，判定可接受） |
| 根 `rvc.cmd`（生成） | 启动器 | ✔ 生成条目 | ✅ |
| 根 `VERSION.txt`（生成） | 版本 | ✔ 生成条目 | ✅ |
| 根 `SHA256SUMS.txt` | 校验 | ✔（打包时生成，见 vk07 §4/VERSION 逻辑，ValidateOnly 不落盘包内文件，此处按生成逻辑核验） | ✅ |
| 根 `README.md` / `LICENSE` / `MIT协议暨相关引用库协议` / `requirements-vulkan.txt` / `torch_compat.py` | 根文件白名单 | 各 1 文件（11.2/1.1/2/1/37.3 KB） | ✅ 一致（白名单机制生效；`--help/` 根 0KB 文件、`scripts` 等其他根文件均被排除） |
| `tools\` | 设计仅"download 脚本" | **整目录 160 文件 / 1277.9 KB** | ❌ **差异**：tools/ 全量进包（含 package_vulkan.ps1 / vendor_python.ps1 / rvc.cmd.template / pymss 子目录 / pymss_core / torchgate / crossref_check.py / cuda_graph.py / run_all_tests.py 等，远不止 download_weights/download_fcpe） |
| `dist\`（旧产物） | 不应在包 | **2 文件 / 1764.3 KB** | ❌ **差异**：`dist\rvc-vulkan-v0.99.0-20260925-trial.zip`（1.7MB）+ SHA256SUMS 会随包复制（Get-ChildItem 递归全收集，dist 不在排除表） |
| 根 `--help\` | 不应在包 | **1 文件 / 0 KB** | ⚠️ 遗留：`--help\extract_f0_feature.log`（0 字节）进包（0 大小文件，无实际影响但属垃圾条目） |
| `测试\` | 不应在包 | **20 文件 / 3446.9 KB** | ❌ **遗留**：测试输出（png/wav 等）进包；*.wav 被排除但非 wav 测试文件在。t3_vendor_ready §8 已提示，本次确认仍在 |
| `train\`（根级） | 未在目标树明确 | 11 文件 / 109.6 KB | ⚠️ 训练脚本进包（data_utils/losses/train.py 等）；不在排除表，属"设计未列"项 |

### 2.3 完成态判定与建议

- **红线合规**：排除表红线全部 PASS（无 _diag/_pkg/workspaces/校验/输出/wav/pkf/pyc/infer 等），不违反 b289942f 既定排除清单；
- **待决策项（非红线，需 Lead/用户裁决）**：
  1. `tools\` 全域进包是否接受（若否，需在排除表加 `tools` 除 download 脚本白名单——需改脚本，超出本次只读边界）；
  2. `dist\`（旧 zip 自嵌套 1.7MB）与 `测试\`（3.4MB）是否排除（改排除表即可，同为脚本改动，留给 Lead 决策）；
  3. engine 多版本 DLL 变体（new/old/pdb/lib，~5MB）是否只保留 `rvc_core.dll`（当前 `rvc_core.dll.*` 规则漏掉 `_new/_old` 命名，属可修 bug，改脚本前需标注并说明，本次只读未改）。
- **本次未实跑完整打包**（红线：不启动服务；且完整打包会写 dist/ 与压缩文件，位置属交付动作，留给 Lead 决策后执行）。

---

## 3. 发布文档草案摘要

落盘：`_diag/t3_release_docs_draft.md`

- **使用说明**：解压即用（受限）— 内置 Python 3.11.9 无需自装；`rvc.cmd` 五模式表；内置 DLL 硬检查与依赖自动安装提示逻辑；硬件 = Win10+/Radeon Pro VII(Vega20)+Vulkan 驱动；权重默认不带，`download_weights.py`/`download_fcpe.py` 获取，自研 .pth 由 `torch_compat.py` 纯 Python 读取无需 PyTorch；
- **版本号建议**：沿用 v0.99.0；命名 `rvc-vulkan-v0.99.0-<yyyyMMdd>.zip`；vendor 落地不升主版本，构建差异由 VERSION.txt built/mode 行体现；
- **SHA256SUMS**：包外 `<base>.SHA256SUMS.txt`（含 zip 自身哈希）+ 包内 SHA256SUMS.txt + VERSION.txt 三层；示例校验命令；
- **已知限制（8 条）**：L1 webui/realtime 依赖不在 vendor（**发布阻断**，含补救：联网 pip install -r requirements-vulkan.txt 或扩展 vendor）、L2 realtime 模块源漂移（**发布阻断**）、L3 训练 numpy CPU、L4 numba 缺失性能影响、L5 实时设备模式不可实时（VK-03 既定）、L6 设备窄、L7 zip 反斜杠条目、L8 cffi/pycparser 意外随包（无害）。

---

## 4. 根级 0 字节 `python` 文件评估

- **存在确认**：`E:\valkyr-api-python\projects\rvc-vulkan\python` — Length=0、Attributes=Archive、CreationTime=2026/9/25 11:24:55（与 install.bat / go-webui.bat / go-realtime_gui.bat 同批日期，疑似某安装/部署工具误建的空文件）；
- **谁创建**：无法确认（无日志证据）；时间线与 9/25 的 install/go-*.bat 批次吻合，推测为该批脚本之一或部署动作误触（如 `if exist python mkdir` 分支写错）产生；
- **影响评估**：
  1. 对 `rvc.cmd`：**无影响** — `if exist "python\python.exe"` 要求 `python` 为目录且含 python.exe；0 字节文件不构成目录 → 该分支永不命中，回退逻辑正常；
  2. 对打包：**无影响** — 根级白名单机制（非核心根文件不打包）会排除 `python` 单文件；且 vendor 复制是整目录 `_pkg\vendor\python → stage\python\`，与根 0 字节文件无关；
  3. 潜在风险：低 — 若后续某工具以 `Test-Path python` 判断目录存在会误判；`pip`/venv 工具也可能困惑。属卫生问题非功能问题；
- **处理建议（按红线不删）**：
  1. **首选**：保留并记录——README/发布文档已知限制中标注"根目录存在 0 字节 `python` 文件属历史误建，可安全忽略或删除"（t3_vendor_ready §9 已有提示，本次正式登记）；
  2. **次选（需用户批准后）**：删除或改名 `python.0byte`；删除动作超出本次红线（不删历史文件），留给 Lead/用户决策。

---

## 5. 剩余工作完成态

| # | 步骤 | 状态 |
|---|---|---|
| 1 | rvc.cmd 静态核验（vendor 兼容 + requirements 红线） | ✅ 完成（resolve：cli/check 兼容、webui/realtime 两阻断项） |
| 2 | 整合包结构审计（package_vulkan.ps1 设计 vs 实际 + -ValidateOnly 实跑） | ✅ 完成（315 文件/14.56MB，排除全 PASS；差异表见 §2） |
| 3 | 发布文档草案 `_diag/t3_release_docs_draft.md` | ✅ 完成 |
| 4 | 0 字节 `python` 文件评估 | ✅ 完成（不删，给出标注/改名建议） |
| 5 | 本报告落盘 | ✅ 完成 |

**遗留动作（需 Lead/用户决策，超出只读边界）**：
1. 决定 webui 依赖方案：扩展 vendor（改 vendor_python.ps1 依赖集后重跑）或文档标"webui 需联网补装"；
2. 恢复/同步 `runtime\realtime_gui.py`（realtime 模式模块缺失）；
3. 决定结构整改：tools/、dist/、测试/、engine 多版本 DLL 的排除规则（改 package_vulkan.ps1 排除表，属 b289942f 脚本修改，须标注理由）；
4. 完整打包实跑 + `rvc.cmd check` 冒烟 + WebUI 冒烟（发布前置，需用户确认）；
5. 0 字节文件删除/改名（需批准）。

---

## 6. T3 收尾实施结果（追加，2026-09-27）

> 实施范围：`tools/vendor_python.ps1`、`tools/package_vulkan.ps1`、`_diag/` 报告；**未触碰** runtime/、engine/、webui.py、api.py、train/；未 git commit。

### 6.1 ① WebUI 依赖集（调查结论 + 已落地）

- **硬依赖（runtime/api.py 实际 import）**：`fastapi` + `uvicorn`（L938 __main__ 内）+ pydantic-v1（fastapi<0.100 强制 v1）；
- **落地版本（按 requirements-vulkan.txt 约束）**：`fastapi==0.99.0`、`uvicorn==0.22.0`、`pydantic==1.10.13`；
- **刻意排除**：`gradio`（根 webui.py 已排除出包，webui 走 runtime/api.py 零 gradio）、`sounddevice/FreeSimpleGUI/numba`（realtime 依赖，realtime 不可用故不装）；
- **train/ 无额外需求**：仅 numpy（7 文件）+ soundfile（dataset/extract_hubert_feature.py），均已覆盖。

### 6.2 ② vendor 重跑结果（含 webui 依赖）

- 命令：`vendor_python.ps1 -PlanOnly:$false -OutDir _pkg\vendor\python -IncludeAV -Force -TmpDir E:\valkyr-api-python\_tmp_vendor`（exit 0）；
- **新大小：323.05 MB / 6557 文件**（原 312.83 MB / 6022 文件，+10.2 MB）；
- **manifest：17 → 25 行**（+8：fastapi/uvicorn/pydantic + 传递 starlette==0.27.0/anyio==4.15.1/click==8.5.0/h11==0.16.0/idna==3.20；pip 26.2.1/setuptools/wheel/packaging 为 get-pip 自带）；
- **import 自检全 PASS**（vendor 自身 python.exe）：numpy 2.4.6 / scipy 1.17.1 / soundfile 0.14.0 / packaging 26.3 / av 15.1.0 / **fastapi 0.99.0 / uvicorn 0.22.0 / pydantic 1.10.13**；
- 脚本改动：`-IncludeWebUI` 参数默认 ON（`$PSBoundParameters.ContainsKey` opt-out 惯用法）、`$webuiDeps` 依赖组、Plan/verify 增加 webui 显示与自检、`§` → `sec5` ASCII 化；脚本保持 ASCII-only（0 非 ASCII 字节）、解析 0 错误。

### 6.3 ③ 排除表整改 + ValidateOnly 前后对比

`package_vulkan.ps1` Test-IsExcluded 四类改动（UTF-8 BOM 已修复回写，解析 0 错误）：
1. **tools/**：新增白名单规则，仅保留 `download_weights.py` / `download_fcpe.py`（160 → 2 文件）；
2. **dist/**、**测试/** 加入目录级排除；
3. **engine DLL 变体**：`rvc_core_*.dll`（new/old）+ `rvc_core.pdb` / `rvc_core.lib` 排除，仅保留 `rvc_core.dll`（53 → 49 文件，7352.6 → 3829 KB）；
4. 误建根目录 `--help`（1 文件 0KB）加入排除。

**-ValidateOnly 实跑对比**：

| 指标 | 整改前 | 整改后 |
|---|---|---|
| 文件数 | 315 | **130** |
| 总大小 | 14.56 MB | **4.79 MB** |
| tools | 160 文件/1277.9KB | **2 文件/9.2KB** |
| engine | 53 文件/7352.6KB | **49 文件/3829KB** |
| dist | 2 文件/1764.3KB（进包） | **0（排除）** |
| 测试 | 20 文件/3446.9KB（进包） | **0（排除）** |
| vendor 自检 | numpy/scipy/soundfile PASS | **+fastapi/uvicorn/pydantic PASS**（Test-VendorPython 已增强） |
| 排除/包含规则核对 | PASS | PASS |

报告已刷新：`_diag/vk07_packaging.md`（2026-09-27 04:42:49）。

### 6.4 ④ 文档标注

- `_diag/t3_release_docs_draft.md`：
  - §1.1：webui 开箱可用（vendor 内置 fastapi 系）；realtime 标注实验性；
  - §1.2：webui 行去掉"需补装"；realtime 行标注「**实验性；当前整合包未包含 runtime.realtime_gui 模块，该模式暂不可用**，实时功能由独立重写链维护」；
  - §1.2 启动逻辑 4：默认 webui 模式不再启动即崩；
  - §4 L1：**已解决**（vendor 内置 webui 依赖清单全列）；L2：**发布阻断转标注**（不复制/不新建 realtime_gui.py 进包）；
  - §5 转正前置清单：1/2/3 项勾销，剩余完整打包实跑 + 冒烟（本次仅 -ValidateOnly 未出包）。

### 6.5 ⑤ 异常记录

1. **package_vulkan.ps1 BOM 丢失**：edit 工具回写后文件开头变为 `# -`（BOM 缺失），PS 解析中文注释产生 9 个语法错误；已用 `[IO.File]::WriteAllText(..., UTF8Encoding($true))` 恢复 BOM（EF BB BF），解析归 0。**教训：后续编辑此文件后必须复查 BOM**；
2. **vendor 重跑 stderr WARNING**：`packaging` / `packaging-26.3.dist-info` 目标目录已存在（get-pip 阶段已装 packaging 26.3，随后 pip --target 又装同版本）→ 2 条无害 WARNING；版本一致无覆盖问题；
3. **vendor_python.ps1 历史非 ASCII 字节**：`§`（rt_arch §5 注释）为原有遗留，已替换为 `sec5` 保持纯 ASCII；
4. **pip 下载走 USTC 镜像**（pypi.mirrors.ustc.edu.cn），装包全部命中缓存/镜像，无超时。

### 6.6 ⑥ 遗留（非本次范围）

- 完整打包实跑 + `rvc.cmd check` 冒烟 + WebUI 冒烟 + 178s 全长实测（发布前置）；
- 0 字节根 `python` 文件删除/改名（需用户批准）；
- realtime 独立重写链（不在整合包内维护）。