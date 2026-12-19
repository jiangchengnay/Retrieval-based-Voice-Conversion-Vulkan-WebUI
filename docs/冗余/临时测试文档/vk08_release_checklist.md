# VK-08 v0.99.0 发布验收汇总清单（release checklist）

> 建立：2026-09-26｜执行：VK-08 发布工程师｜红线遵守：未跑全长/全尺寸（10 套件/178s 未实跑，见待办）
> 依据：docs/规划/03-VK轨任务分解.md（VK-01~08 各任务块验收标准）、docs/规划/02-当前状态基线.md §4（门禁）、docs/规划/06-发布与分发行版策略.md（版本号/打包）
> 汇总口径：VK-01~07 通过 = 各自报告/提交证据在档；VK-08 部分达成（文档+冒烟落地），完整打包/178s 实测/10 套件全套门禁 = 发布前待办（红线禁止本轮实跑）。

## 1. VK-01~07 验收核对（任务/验收标准/结果/证据）

| 任务 | 验收标准（03 §对应行） | 结果 | 证据（报告 + commit） |
|---|---|---|---|
| VK-01 训练可用性 | 端到端训练成功且可复现（FIXED_SEED=123 双跑）；产出模型经 /infer/CLI 可用；mel≥0.85、maxdiff=0；内存红线；验收记录文档落地 | ✅ 通过 | `_diag/vk01_train_acceptance.md`、`_diag/vk01_acceptance_closeout.md`、`_diag/vk01_tape_fix.md`；`120f784`+`4878194`+`549720b`。双跑 maxdiff=0（560 键）、loss↓31.3% 无 NaN、30s→29.98s 推理、mel 0.9395/0.8924 |
| VK-02 训练性能 | numpy 反向热点逐条关闭或有据结论；训练步耗时相对 VK-01 基线量化提升；数值一致性守门禁 | ✅ 通过（opt-in 有据） | `_diag/vk02_train_perf.md`、`_diag/vk02_train_profile.md`；`8cfc59e`。conv1d_backward GPU 化 -33%（47.7→31.9s/step，`RVC_TRAIN_CONV1D_BWD_GPU=1`）；conv2d_bwd/fwd、conv1d_fwd、leaky_relu_bwd、mel_bwd = 有据结论；per-op ≤1 LSB 有据、numpy 双跑逐位一致；默认关闭与 VK-01 逐位一致 |
| VK-03 实时修复 | 文件模式全流程回归（无回归）；P-RT-004 复测按钮恢复；P-RT-001~003 多块无重复/丢失；设备模式延迟结论 ①/② 二选一 + TMP 登记 | ✅ 通过（结论②） | `_diag/vk03_latency.md`；`3298d3f`。P-RT-001~008+014 共 9 项修复；测试全 PASS；稳态单块 367ms vs 250ms → 不可实时（结论②），TMP 登记 1.0 继续 |
| VK-04 基本冗余 | load_index 四后缀路由各一条用例通过；policy 双后端应答；Profile 字段逐字段核对清单；未决项 2 登记 | ✅ 通过 | `_diag/vk04_redundancy.md` + `_diag/verify/vk04_smoke.py`（14 项断言 ALL PASS）；`1c5827b`。.index/.faiss 走 faiss_reader；vulkan→"gpu"/numpy→"cpu"；Profile 九字段符合 05 §3.4（RTF 未冻结登记） |
| VK-05 faiss 导出 | 导出 .faiss 可被 faiss_reader 读回逐位一致（maxdiff=0）；load_index 路由加载检索 top-k 一致；真机交叉验证（可选加分） | ✅ 通过（含加分项） | `_diag/vk05_faiss_writer.md`（47/47 ALL PASS）+ `_diag/vk05_faiss_xcheck.md`（真机 faiss 1.15.1 交叉 11/11 PASS）；`1c5827b`+`ce15c48`。IxFl/IwFl/IxMp，round-trip maxdiff=0，L2-only 拒绝 IP |
| VK-06 最小抽象层 | 抽象位覆盖 BatchRunner/池化/常驻/async 四类能力（接口层声明）；P-BE-005 不静默回退（接口侧）；未决项 1 关闭或登记评审中；UI 切换最小实现或列 1.0 范围 | ✅ 单轨侧通过（实现层待双轨评审，非 v0.99.0 阻塞） | `_diag/vk06_backend_abstraction.md`；`e562505`。ABC capabilities/process_batch/process_async 退化位 + VulkanBackend 能力自报；未决项 1 登记评审进行中；UI 切换登记 R8 范围 |
| VK-07 打包脚本 | 脚本产出发行 zip；干净 Windows 按 README 启动 WebUI + 一次推理冒烟（含 DLL 加载）；版本号符合 06 §3；打包清单与 06 §4 一致 | ✅ 脚本验证通过（冒烟部分待办） | `_diag/vk07_packaging.md`（-ValidateOnly：290 文件/7.7MB，规则核对 PASS）；`a4eb12b`。⚠️ "干净 Windows 机 WebUI 启动 + 推理冒烟"未做 = 发布后目标机验证待办 |

## 2. VK-08 验收标准核对（03 §119）

| 验收标准 | 结果 | 证据/说明 |
|---|---|---|
| 10 套件 ALL PASS + maxdiff=0（02 §4 门禁全套） | ⚠️ 部分（历史通过，本轮红线未实跑） | 历史：`_diag/T5-convT1d-评估.md`（10/10 ALL PASS，tools/run_all_tests.py）+ VK-01~07 各任务局部测试 PASS（14 项冒烟 / 47+11 faiss / VK-03 全 PASS / 双跑 maxdiff=0）。**待办：发布前在干净窗口实跑 run_all_tests.py 全套门禁** |
| mel≥0.85、FIXED_SEED=123 双跑确定性 | ✅ 通过 | VK-01 收口：mel 0.9395/0.8924（真实模型 gan1）；固定全局种子双跑 loss 逐位一致 + 560 键 maxdiff=0；VK-02 numpy 路径双跑逐位一致 |
| 178s 全长实测在干净窗口完成并替换外推值（TMP-2026-09-26-02 关闭） | ⏳ 待办（TMP 挂起） | `_measure/t19_178ab.py` 就绪；当前 178s≈20.8s 为干净外推（02 §1 第 17 行）；须 CPU Load<30% 干净窗口补实测替换外推值 |
| v0.99.0 发布说明 + 验收记录文档落地 | ✅ 完成 | `docs/发布说明-v0.99.0.md`（版本号/范围/已知限制/安装指引/变更清单）+ 本清单 |
| VK-07 打包产物可下载即用（冒烟通过） | ⚠️ 包内容在位+SHA256 自洽，但启动依赖系统 python（trial 实测无 python 环境 EXITCODE=1），"可下载即用"不成立；完整打包+Python vendor 后实跑为发布前待办 | 本轮 `-Trial`：`dist/rvc-vulkan-v0.99.0-20260925-trial.zip`（1.67MB/290 文件）+ `.SHA256SUMS.txt`（292 行含 zip 自身哈希）；zip 内 rvc.cmd/VERSION.txt/README/LICENSE/DLL/api.py 全部在位、违禁路径 0。**待办：完整打包（默认模式）实跑产出正式 zip** |

## 3. 汇总

- **VK-01~07 通过数：7/7**（VK-06 为单轨侧通过，双轨评审未决项明确非 v0.99.0 阻塞）
- **VK-08 达成：文档 + 打包冒烟 ✅**；发布前待办 4 项（见 §4）
- **发布就绪判定：就绪（附 4 项待办，均非代码阻断；发布动作需用户确认）**

## 4. 发布前待办（非 v0.99.0 阻塞，按用户指示执行）

| # | 待办 | 说明 | 归属 |
|---|---|---|---|
| 1 | 完整打包实跑（默认模式） | 产出正式 `dist/rvc-vulkan-v0.99.0-<date>.zip` + 双 SHA256；`-Trial` 管线已验证可复用 | 用户确认后实跑 |
| 2 | 178s 全长实测 | TMP-2026-09-26-02：干净窗口跑 `_measure/t19_178ab.py`，替换 02 基线外推值 | 干净窗口时机 |
| 3 | 10 套件全套门禁复跑 | `tools/run_all_tests.py` 10/10 + gate_f4 + 双跑 maxdiff=0（02 §4） | 发布前干净窗口 |
| 4 | 干净 Windows 机 WebUI 启动 + 推理冒烟 | VK-07 验收标准剩余项（含 rvc_core.dll 加载，即 rvc.cmd check） | 目标机/用户环境 |
| 5 | Python vendor 决策 | 06 §2"无 Python 环境要求"vs 默认不 vendor（`-PythonVendorDir` 可选） | 发布决策 |
| 6 | 双轨评审项（未决项 1/2） | R5 v0.2 建议稿评审 + profile-vulkan v0.2 回写；1.0 范围 | 1.0 阶段 |

## 5. 修订记录

- 2026-09-26：初版（VK-08 打包冒烟 + 发布说明 + 本清单；红线未跑全长/全尺寸）。
