# RVC-Vulkan 全链路跑分基线

> 自动生成：tools/bench/full_chain_bench.py。原始数据见同名 JSON。

- 生成时间：'2026-12-13T05:56:03+08:00'
- 运行目录：'run_20261213_044828_baseline'
- 每阶段重复次数：2（训练每个配置 2 次）
- 口径：CV = stdev/mean，相对极差 = (max-min)/mean。单步训练含一次性建图/alloc，不是稳态性能结论（AGENTS.md §2）。

## 机器

| 项 | 值 |
|---|---|
| GPU（Vulkan 设备） | AMD Radeon Pro VII |
| GPU 适配器 | GameViewer Virtual Display Adapter (driver 15.6.5.199)<br>Intel(R) HD Graphics 4600 (driver 20.19.15.4531)<br>AMD Radeon Pro VII (driver 31.0.21923.11000) |
| CPU | Intel(R) Core(TM) i7-4790K CPU @ 4.00GHz（4 核 / 8 线程） |
| 内存 | 31.88 GB（起始可用 9.91 GB） |
| Python | 3.11.9（<python>） |
| OS | Windows-10-10.0.28000-SP0 |
| rvc_core.dll | engine/zig-out/bin/rvc_core.dll，1462272 B，sha256 前 16 位 edbd244f937090b6 |
| git | e000b8533353（未提交文件 331 个） |

## 汇总

| 阶段 | 配置 | 主指标 | n | mean | median | min | max | CV | 相对极差 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| preprocess | subset=16 files, sr=48000, n_p=4, per=3.7 | wall_s (s) | 2 | 13.339 | 13.339 | 13.125 | 13.553 | 2.3% | 3.2% |
| extract_f0 | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_044828/preprocess/exp_r0, n_p=1 | wall_s (s) | 2 | 2.906 | 2.906 | 2.319 | 3.492 | 28.5% | 40.4% |
| extract_hubert | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_044828/preprocess/exp_r0, n_p=1 | wall_s (s) | 2 | 90.101 | 90.101 | 29.454 | 150.748 | 95.2% | 134.6% |
| train | batch=1 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 280.900 | 280.900 | 269.480 | 292.320 | 5.7% | 8.1% |
| train | batch=1 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 158.667 | 158.667 | 152.527 | 164.807 | 5.5% | 7.7% |
| train | batch=1 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 88.957 | 88.957 | 39.819 | 138.096 | 78.1% | 110.5% |
| train | batch=3 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 46.415 | 46.415 | 39.600 | 53.230 | 20.8% | 29.4% |
| train | batch=3 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 27.397 | 27.397 | 23.787 | 31.007 | 18.6% | 26.4% |
| train | batch=3 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 25.061 | 25.061 | 24.199 | 25.923 | 4.9% | 6.9% |
| infer | run.py model=gan1_e50_s4100.pth index_rate=0 f0=rmvpe in=input_5s.wav | pipeline_s (s) | 0 | - | - | - | - | - | - |
| smoke | smoke_test.py | total_sec (s) | 2 | 22.706 | 22.706 | 22.161 | 23.250 | 3.4% | 4.8% |
| smoke | runtime\smoke_test.py | total_sec (s) | 2 | 20.486 | 20.486 | 18.924 | 22.049 | 10.8% | 15.3% |

## 训练分段（STEP-PROF 各段均值，单位 s/step）

| 配置 | g_fwd | wave | prep | d_step | g_disc | kl | melcalc | mel | g_bwd | opt_g | tail | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_b1_s1 | 69.975 | 0.000 | 0.000 | 70.450 | 4.320 | 0.000 | 0.260 | 4.800 | 127.680 | 3.145 | 0.275 | 280.900 |
| train_b1_s3 | 38.983 | 0.000 | 0.000 | 26.842 | 2.737 | 0.000 | 0.202 | 3.827 | 76.870 | 2.157 | 7.047 | 158.667 |
| train_b1_s7 | 22.306 | 0.000 | 0.000 | 15.755 | 2.763 | 0.000 | 0.189 | 2.678 | 42.466 | 2.102 | 0.698 | 88.957 |
| train_b3_s1 | 7.510 | 0.000 | 0.000 | 6.990 | 1.645 | 0.000 | 0.060 | 0.985 | 27.725 | 1.445 | 0.065 | 46.415 |
| train_b3_s3 | 4.995 | 0.000 | 0.000 | 4.257 | 1.170 | 0.000 | 0.013 | 1.410 | 14.727 | 0.787 | 0.045 | 27.397 |
| train_b3_s7 | 4.420 | 0.000 | 0.000 | 3.971 | 1.136 | 0.000 | 0.018 | 0.776 | 13.603 | 0.966 | 0.175 | 25.061 |

> g_bwd = 生成器反向，d_step/g_disc = 判别器前向/反向，opt_g = AdamW 更新。

## 推理输出质量

| repeat | wall s | pipeline s | 输出时长 s | peak | rms |
|---:|---:|---:|---:|---:|---:|
| 0 | 34.785 | - | 4.980 | 0.4375 | 0.1566 |
| 1 | 26.227 | - | 4.980 | 0.5155 | 0.1548 |

## 最慢环节排序（按各阶段主指标均值）

| # | 阶段 | 配置 | 指标 | mean | 单位 |
|---:|---|---|---|---:|---|
| 1 | train | batch=1 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 280.900 | s/step |
| 2 | train | batch=1 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 158.667 | s/step |
| 3 | extract_hubert | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_044828/preprocess/exp_r0, n_p=1 | wall_s | 90.101 | s |
| 4 | train | batch=1 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 88.957 | s/step |
| 5 | train | batch=3 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 46.415 | s/step |
| 6 | train | batch=3 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 27.397 | s/step |
| 7 | train | batch=3 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 25.061 | s/step |
| 8 | smoke | smoke_test.py | total_sec | 22.706 | s |
| 9 | smoke | runtime\smoke_test.py | total_sec | 20.486 | s |
| 10 | preprocess | subset=16 files, sr=48000, n_p=4, per=3.7 | wall_s | 13.339 | s |
| 11 | extract_f0 | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_044828/preprocess/exp_r0, n_p=1 | wall_s | 2.906 | s |

> 全链路单次总耗时（各阶段中位相加，含进程启动）：776.935 s

## 失败 / 限制

- 无失败阶段。
- preprocess 输入为 workspaces/gan2/gan2/exp/0_gt_wavs 的前 16 个切片（仓库内最接近原始音频的既有数据，只读复制到工作目录）。
- 训练默认走 adaptive 自动模式（本机 16GB 显存 -> normal，注入图化门控）；实测 RVC_ADAPTIVE=0 + batch=3 会在 rvc_mem_upload 处 VkFailed。
- 单步 smoke 只证明能跑通 + loss 对齐，含一次性建图/alloc，不得当稳态性能结论（AGENTS.md §2；K-76 要求 >=10 轮中位才有区分力）。
- 推理模型用仓库现存可复现的 gan1_e50_s4100.pth；原始 gan7 模型已丢失（docs/19-验证基线与性能实测.md §1.2b）。
- 所有中间产物在 _archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_044828，不进源码目录。
- 本次运行期间检测到其它训练/bench 进程：pid=29444(19.8MB)
