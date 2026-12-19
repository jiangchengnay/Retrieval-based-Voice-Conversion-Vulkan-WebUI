# tools/bench — 长期复用的训练性能验证脚本

2026-11-07 从 `_diag/` 提升而来。按 `AGENTS.md` 的目录整洁约定，
`_diag/` 只保留结论性 Markdown，脚本一律放这里。

所有脚本都在**项目根**执行，`ROOT` 计算或硬编码路径均指向项目根。
**运行时产物一律不落 `_diag/`**（`AGENTS.md`：`_diag/` 只放结论性 md）：

- bench 训练输出 / `bf_steps_*.txt` / `loss_*.json` / 日志 →
  `_archive/2026-11-07-cleanup/bench_products_20261107/`
- 跨进程互斥锁 → `workspaces/.train_lock`（`workspaces/` 已被忽略）
- `_diag/` 里若出现 `bf_steps_*.txt`、`.train_lock`、`bf_out_*`，一律归档。

**运行环境：必须用 `.venv/Scripts/python.exe`**。系统 `python` 是 WorkBuddy
自带的 3.13，没装 numpy，直接跑会 `ModuleNotFoundError`。例：

```sh
.venv/Scripts/python.exe tools/bench_ready.py
.venv/Scripts/python.exe tools/bench/bench_final.py baseline 1
.venv/Scripts/python.exe tools/bench/test_graph_runner_destroy.py   # 纯 CPU 回归
```

所有脚本默认加载本仓 `engine/zig-out/bin/rvc_core.dll`（2026-11-07 修正，
旧版硬编码 `D:/tmp_zig_build/bin/rvc_core.dll` 是 10-15 的旧引擎）。

| 脚本 | 用途 | 用法 |
|---|---|---|
| `bench_final.py` | C 路线总账 bench，各配置 >=20 轮分布 | `python tools/bench/bench_final.py <config> <steps>` |
| **`submit_probe.py`** | **提交次数 / GPU 忙碌占比探针**（走引擎 `rvc_ts_stats`）。阶段 1 的基线工具 | `BF_B=<n> python tools/bench/submit_probe.py <steps> [config]` |
| **`submit_tax_probe.py`** | **提交税直测**（同 buffer 同 op，不跑模型）：A 逐 op 提交 181 次 / B 整段 1 次 / C 分 10 段。2026-11-08 结论：**0.10 ms/次，181 次合计 18ms**（K-97） | `.venv/Scripts/python.exe tools/bench/submit_tax_probe.py [N] [n_elem] [reps]` |
| **`adam_probe.py`** | **AdamW numpy vs numba 融合内核**，含 bit-exact 校验（34M: 0.394→0.204s，1.9x，max\|Δ\|=0）。注意：生产参数是 **float16**，numba 不支持 → 训练里默认关（K-99） | `.venv/Scripts/python.exe tools/bench/adam_probe.py [total_M]` |
| **`adam_native_ab.py`** | **AdamW numpy 15-pass vs zig 融合内核**，真实参数、同一次训练调用内交错计时 + 逐位比对 p/m/v。2026-11-09：**716.5 → 232.5ms/步**，3948/3948 数组全等（K-120） | `BF_B=1 .venv/Scripts/python.exe tools/bench/adam_native_ab.py [steps]` |
| **`adam_native_bench.py`** | 同上，但用合成 94.4M 元素（60 个大参数），不起训练。2026-11-09：f16 1829.8→163.8ms、f32 732.9→167.1ms | `.venv/Scripts/python.exe tools/bench/adam_native_bench.py` |
| `enc_p_bwd_ab.py` | enc_p 反向 A/B，dump 关键参数梯度 npz | `python tools/bench/enc_p_bwd_ab.py <graph\|tape> <tag> [P]` |
| `enc_p_bwd_loss_run.py` | N 步训练，dump 每步 loss 序列 JSON | `python tools/bench/enc_p_bwd_loss_run.py <tag> [steps]` |
| `enc_p_bwd_grad_compare.py` | enc_p 反向 gradcheck / 梯度逐项对拍 | 见文件内说明 |
| `m4_probe_run.py` | M4 阶段 0 埋点 GPU 实测（off/on 只差 `BWD_ASYNC`） | `python tools/bench/m4_probe_run.py [off\|on]` |
| `memtest.py` | 显存 / commit limit 压力探针 | 见文件内说明 |
| **`full_chain_bench.py`** | **全链路跑分基线**：preprocess → extract_f0 → extract_hubert → train → infer → smoke，每阶段 >=2 次重复，输出 mean/median/min/max/CV/相对极差 + 机器信息（GPU/CPU/内存/Python/DLL sha256）+ Markdown 汇总 + 原始 JSON | `python tools/bench/full_chain_bench.py [--reps 2] [--warmup] [--stages ...] [--train-steps 1,3,7] [--train-batches 1,3]`；报告落 `tools/bench/reports/`，中间产物落 `_archive/<date>-cleanup/bench_products_<date>/bench_fullchain/`；`--regen-md <json>` 只重生成 Markdown |

配套：`tools/bench_ready.py`（跑 bench 前的 6 项环境门禁）、
`tools/mem_guard.py`（显存守卫）、`_bench_lock.py`（跨进程互斥锁，
自动清理持有者已退出的陈旧 `.train_lock`）。

> ⚠️ 锁坑（2026-11-07 已修）：旧版脚本在 `try/finally` 外建锁、
> 之后才 `import numpy`；用错解释器时锁会残留，下一个 bench 白等 3600s。
> 现在三个训练脚本统一 `from _bench_lock import acquire, release`，
> 且所有 import 都放进 `try`。若仍遇到「跑了很久没输出」，先查
> `workspaces/.train_lock` 的 pid 是否存活，死了直接删该文件。

## 门控链（必须记住）

`_encbwd` 判定点在 `EncP._forward_graph` 内部。所以要让
`RVC_TRAIN_GRAPH_ENC_BWD=1` 真正生效，必须同时有：

```
RVC_TRAIN_GRAPH_ENC=1
RVC_TRAIN_ATTN_MATMUL=1
RVC_TRAIN_GRAPH_ENC_BWD=1
```

单设 `ENC_BWD=1` 会完全空转（走 `_forward_np`，新代码不可达）。
`runtime/train/adaptive.py` 的 `_NORMAL_ENV` 目前**不注入**
`GRAPH_ENC` / `GRAPH_ENC_BWD`，因此正常训练路径同样不可达。

干净的 A/B：两次都固定 `GRAPH_ENC=1`，只让 `ENC_BWD` 在 0/1 之间变化
（`GRAPH_ENC=1, ENC_BWD=0` = 20 个逐 op tape bp；`=1` = 单个 numpy 12 步 bp）。

`bench_final.py` 的配置：

| config | 含义 |
|---|---|
| `baseline` | 全关（所有图化开关显式归零） |
| `+disc` / `+dec` / `+encq` / `+flow` | 分模块图化 |
| `+encp` | enc_p 前向图化（B=1 only） |
| `+encbwd` | enc_p 前向 + 12 步反向（B=1 only） |
| `full` / `fullencbwd` | 全开 / 全开再叠加 enc_p 反向 |
| `+async` | disc 图化 + `BWD_ASYNC=1` |
| `fullasync` | full + `BWD_ASYNC=1` |
| `fullasyncencbwd` | full + async + enc_p 反向 |
| `fullc2b3` | full + `RVC_C2B3_ON=1`（disc bwd go/FM 上传批合并） |
| `fullcmt` | full + `RVC_TRAIN_BWD_COMMIT_ASYNC=1`（chain br 异步提交） |
| `fulladam` | full + `RVC_TRAIN_ADAM_THREADS=4`（8 核机多线程 AdamW） |
| `fulltune` | full + 上面三项全开 |
| `fullopt` | full + `RVC_TRAIN_GRAPH_OPT=1`（AdamW 整图，显存/数值风险，独立评估） |

> 2026-11-07 第二轮把「已实现但默认关」的传输/调度开关单独拉出来 A/B，
> 全部以 `full` 为基线，只差一个（或一组）开关。
> `bench_final.py` 现在会同时输出 `BF_LOSS_CFG` 并写 `loss_<cfg>.json`：
> **任何性能结论都必须附带逐步 loss 对齐证据**，否则不算可发布结果。
>
> 环境门禁 `bench_ready.py` 的「其他 python 进程」判据已改为
> **内存 ≥512MB**（训练残留才抢显存）；工具宿主 / `py_compile` 等短命
> 低内存 python 不再误报 FAIL。

> **口径**：`baseline` 会把所有图化开关显式归零；涉及 ENC 的配置强制 B=1。
> 跨配置比较必须用同一个 `BF_B`。单步只作连通性 + loss 对齐，
> 性能结论一律看 ≥10 轮稳态中位数（K-76 要求 ≥20 轮）。
>
> 2026-11-07 稳态结论（全部 20 轮 publish 级，clean 环境，B=1）：
> - `full` 干净地板 **≈4.42 s/步**（旧 §5.6 的 5.0 s 是次优状态上界，作废）。
> - **`RVC_TRAIN_ADAM_THREADS=4`（T6 多线程 AdamW）：-4.4%，尾段 std 0.045、loss 逐位一致
>   → 已写进 `adaptive._NORMAL_ENV` 默认开启（K-89）。**
> - `RVC_C2B3_ON` / `RVC_TRAIN_BWD_COMMIT_ASYNC`：各 -1.9% 边际，**不**默认开。
> - `RVC_TRAIN_GRAPH_OPT`（AdamW 整图化）：-2.6% 但 std 0.338、末步 loss 发散 → **否决**。
> - enc_p 反向 **+8% 负优化**、`BWD_ASYNC` 稳态无收益（相对对照，方向不变），均不写进 `_NORMAL_ENV`。
> 见 `_diag/STATUS_2026-11-07.md` §5.6 / §5.9。

## 硬件计数器口径（2026-11-07 新增，K-93）

**判断「哪一层是瓶颈」必须用硬件计数器，不能用「某段 wall 很长」推断。**

`submit_probe.py` 走 `RVC_TS=1` + `rvc_ts_stats`，拿到引擎累计的
`busy_ns`（GPU 真忙）与 `submits`（真实提交次数）增量：

```sh
BF_B=1 .venv/Scripts/python.exe tools/bench/submit_probe.py 4 full
BF_B=4 .venv/Scripts/python.exe tools/bench/submit_probe.py 4 full
```

实测基线（2026-11-07，full）：

| batch | 墙钟/步 | GPU busy/步 | 主机侧/步 | 提交数/步 |
|---|---|---|---|---|
| B=1 | 5.064 s | 0.911 s（18%） | 4.152 s（82%） | **181** |
| B=4 | 10.971 s | 2.744 s（25%） | 8.227 s（75%） | **181** |

⚠️ **两条硬纪律**：
1. `RVC_TS=1` 的 run 墙钟含 query 开销，**不可当性能基线**；性能基线只看
   `bench_final.py`（不带 RVC_TS）的 ≥10 轮中位。`RVC_TS` 的 run 只用来读
   submits / busy 占比。
2. 提交次数与 batch **完全无关**（恒 181）。任何"batch 变大提交变多/变少"的说法都是错的。

阶段 1 验收就是这条：submits `181 → ≤20`，固定主机税 `4.15s → ≤0.5s`。

`m4_probe_run.py` 的口径**不含** enc_p 反向图（`GRAPH_ENC` 不设、
`GRAPH_DEC=0`），它的分布不能用来推断 enc_p 反向的收益。
