# T0：50 步基线快照（训练性能极限压缩任务链）

> 生成：2026-09-27 13:15｜当前 commit：`ab5fc88`（优化前基线 = T1/T2 完成后状态：conv1d/conv2d backward GPU 默认开 + einsum path 缓存）
> 数据：`_diag\train_baseline50\base50_base50_train_summary.json` + `base50_train2.log`（逐步 wall/loss）+ `mem_base50.csv`（外部 2s 采样）

## 1. 训练统计（50 步，resume step20 → step21-70）

| 项 | 值 |
|---|---|
| 实际步数 | **50/50**（skipped_short=0） |
| 总 wall | **2339.2s（38.99 分钟）** |
| loss | **全部有限 PASS**（无 NaN/发散；total 区间 54.5-93.9，d/g/fm/mel/kl 正常波动） |
| 崩溃 | 无 |
| 峰值 WS | **7151.9 MB**（外部采样；<12GB 红线 ✅） |
| 系统可用最低 | **424 MB**（外部进程竞争所致，13 次采样 <1000MB；训练自身 WS 稳定 5-7GB 无泄漏） |
| ckpt | G_30/40/50/60/70.npz（各 143.7MB）+ resume_state（step70，1248MB） |

## 2. 时间曲线（逐步 wall，含负载波动）

- 前半段（step21-40，外部高负载）：**50-81 s/步**（平均 ~60s）
- 后半段（step41-70，外部低负载）：**26-34 s/步**（平均 ~30s，GPU+缓存路径真实速度）
- 注：系统常驻进程（wallpaperui/chrome 等）负载波动是主要时间影响因素；**低负载下 ~30s/步 为优化后真实基线**（与 T6 验收 31.63s 一致）。

## 3. 内存曲线

- WS 随训练稳定在 5-7GB（无泄漏/无持续增长）；可用内存波动系外部进程（chrome/node 等）占用。
- 内存红线（WS>12GB / 可用<1GB）：WS 未触发；可用最低 424MB 曾触红线区间（外部竞争），训练自身未 OOM、未崩溃。

## 4. 基线结论（优化前状态确认）

- **基线健康**：loss 收敛正常、无 NaN、无崩溃、内存无泄漏。
- **单步时间基线**：低负载 ~30s/步（波动 26-81s 受外部影响）。
- 任务链优化目标：从该基线继续压缩（目标 15s 阶段 / 10s 理想）。

## 5. 数据文件

- `_diag\train_baseline50\`：base50_base50_train_summary.json、base50_train2.log、mem_base50.csv、exp\（G_30/40/50/60/70 + resume_state）
- 注：wrapper 内置 peak_ws_mb 返回 0.0（已知问题），内存以外部采样为准。