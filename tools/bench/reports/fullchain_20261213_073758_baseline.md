# RVC-Vulkan 全链路跑分基线

> 自动生成：tools/bench/full_chain_bench.py。原始数据见同名 JSON。

- 生成时间：'2026-12-13T07:37:58+08:00'
- 运行目录：'run_20261213_061227_baseline'
- 每阶段重复次数：2（训练每个配置 2 次）
- 口径：CV = stdev/mean，相对极差 = (max-min)/mean。单步训练含一次性建图/alloc，不是稳态性能结论（AGENTS.md §2）。

## 机器

| 项 | 值 |
|---|---|
| GPU（Vulkan 设备） | AMD Radeon Pro VII |
| GPU 适配器 | GameViewer Virtual Display Adapter (driver 15.6.5.199)<br>Intel(R) HD Graphics 4600 (driver 20.19.15.4531)<br>AMD Radeon Pro VII (driver 31.0.21923.11000) |
| CPU | Intel(R) Core(TM) i7-4790K CPU @ 4.00GHz（4 核 / 8 线程） |
| 内存 | 31.88 GB（起始可用 9.87 GB） |
| Python | 3.11.9（<python>） |
| OS | Windows-10-10.0.28000-SP0 |
| rvc_core.dll | engine/zig-out/bin/rvc_core.dll，1462272 B，sha256 前 16 位 edbd244f937090b6 |
| git | e000b8533353（未提交文件 334 个） |

## 汇总

| 阶段 | 配置 | 主指标 | n | mean | median | min | max | CV | 相对极差 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| preprocess | subset=16 files, sr=48000, n_p=4, per=3.7 | wall_s (s) | 2 | 20.743 | 20.743 | 16.464 | 25.022 | 29.2% | 41.3% |
| extract_f0 | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_061227/preprocess/exp_r0, n_p=1 | wall_s (s) | 2 | 5.190 | 5.190 | 4.301 | 6.078 | 24.2% | 34.2% |
| extract_hubert | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_061227/preprocess/exp_r0, n_p=1 | wall_s (s) | 2 | 39.044 | 39.044 | 37.489 | 40.599 | 5.6% | 8.0% |
| train | batch=1 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 30.915 | 30.915 | 15.710 | 46.120 | 69.6% | 98.4% |
| train | batch=1 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s (s/step) | 2 | 9.428 | 9.428 | 8.810 | 10.045 | 9.3% | 13.1% |
| train | batch=1 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s (s/step) | 2 | 59.056 | 59.056 | 49.268 | 68.843 | 23.4% | 33.1% |
| train | batch=3 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s (s/step) | 2 | 79.240 | 79.240 | 64.090 | 94.390 | 27.0% | 38.2% |
| train | batch=3 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s (s/step) | 1 | 196.100 | 196.100 | 196.100 | 196.100 | 0.0% | 0.0% |
| train | batch=3 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s (s/step) | 2 | 114.726 | 114.726 | 63.572 | 165.880 | 63.1% | 89.2% |
| infer | run.py model=gan1_e50_s4100.pth index_rate=0 f0=rmvpe in=input_5s.wav | pipeline_s (s) | 2 | 87.900 | 87.900 | 37.900 | 137.900 | 80.4% | 113.8% |
| smoke | smoke_test.py | total_sec (s) | 2 | 30.053 | 30.053 | 28.422 | 31.683 | 7.7% | 10.9% |
| smoke | runtime\smoke_test.py | total_sec (s) | 2 | 38.498 | 38.498 | 33.700 | 43.296 | 17.6% | 24.9% |

## 训练分段（STEP-PROF 各段均值，单位 s/step）

| 配置 | g_fwd | wave | prep | d_step | g_disc | kl | melcalc | mel | g_bwd | opt_g | tail | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_b1_s1 | 12.840 | 0.000 | 0.000 | 8.005 | 0.595 | 0.000 | 0.020 | 0.540 | 7.975 | 0.890 | 0.050 | 30.915 |
| train_b1_s3 | 1.565 | 0.000 | 0.000 | 2.448 | 0.330 | 0.000 | 0.002 | 0.368 | 4.653 | 0.675 | 0.042 | 9.428 |
| train_b1_s7 | 15.853 | 0.000 | 0.000 | 13.549 | 1.768 | 0.000 | 0.059 | 0.454 | 33.474 | 1.791 | 1.929 | 59.056 |
| train_b3_s1 | 23.215 | 0.000 | 0.000 | 18.910 | 2.120 | 0.000 | 0.040 | 1.945 | 31.315 | 1.545 | 0.150 | 79.240 |
| train_b3_s3 | 37.633 | 0.000 | 0.000 | 24.557 | 5.360 | 0.000 | 0.130 | 2.580 | 110.987 | 1.673 | 2.970 | 196.100 |
| train_b3_s7 | 18.679 | 0.000 | 0.001 | 18.409 | 2.845 | 0.000 | 0.084 | 4.574 | 57.109 | 9.549 | 3.419 | 114.726 |

> g_bwd = 生成器反向，d_step/g_disc = 判别器前向/反向，opt_g = AdamW 更新。

推理实时率：5s 音频 → 中位 87.90s，倍速 0.06×（>1 表示比实时快）。

## 推理输出质量

| repeat | wall s | pipeline s | 输出时长 s | peak | rms |
|---:|---:|---:|---:|---:|---:|
| 0 | 49.287 | 36.700 | 4.980 | 0.4663 | 0.1566 |
| 1 | 49.148 | 37.900 | 4.980 | 0.4766 | 0.1554 |
| 2 | 148.637 | 137.900 | 4.980 | 0.4716 | 0.1563 |

## 最慢环节排序（按各阶段主指标均值）

| # | 阶段 | 配置 | 指标 | mean | 单位 |
|---:|---|---|---|---:|---|
| 1 | train | batch=3 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s | 196.100 | s/step |
| 2 | train | batch=3 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s | 114.726 | s/step |
| 3 | infer | run.py model=gan1_e50_s4100.pth index_rate=0 f0=rmvpe in=input_5s.wav | pipeline_s | 87.900 | s |
| 4 | train | batch=3 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 79.240 | s/step |
| 5 | train | batch=1 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s | 59.056 | s/step |
| 6 | extract_hubert | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_061227/preprocess/exp_r0, n_p=1 | wall_s | 39.044 | s |
| 7 | smoke | runtime\smoke_test.py | total_sec | 38.498 | s |
| 8 | train | batch=1 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_mean_s | 30.915 | s/step |
| 9 | smoke | smoke_test.py | total_sec | 30.053 | s |
| 10 | preprocess | subset=16 files, sr=48000, n_p=4, per=3.7 | wall_s | 20.743 | s |
| 11 | train | batch=1 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto) | step_steady_s | 9.428 | s/step |
| 12 | extract_f0 | exp=_archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_061227/preprocess/exp_r0, n_p=1 | wall_s | 5.190 | s |

> 全链路单次总耗时（各阶段中位相加，含进程启动）：710.891 s

## 失败 / 限制

- train_b1_s1（batch=1 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto)）：status=partial
- train_b1_s3（batch=1 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto)）：status=partial
- train_b1_s7（batch=1 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto)）：status=partial
- train_b3_s1（batch=3 steps=1 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto)）：status=partial
- train_b3_s3（batch=3 steps=3 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto)）：status=partial
  - repeat 0 rc=1：RuntimeError: rvc_mem_upload 失败: VkFailed
  - repeat 1 rc=1：RuntimeError: tape.backward op#819（out 形状 (3, 384, 368)）bp 失败（bp@763）: rvc_mem_upload 失败: VkFailed
- train_b3_s7（batch=3 steps=7 (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto)）：status=partial
  - repeat 0 rc=1：RuntimeError: tape.backward op#1031（out 形状 (3, 384, 368)）bp 失败（bp@763）: rvc_mem_upload 失败: VkFailed
- preprocess 输入为 workspaces/gan2/gan2/exp/0_gt_wavs 的前 16 个切片（仓库内最接近原始音频的既有数据，只读复制到工作目录）。
- 训练默认走 adaptive 自动模式（本机 16GB 显存 -> normal，注入图化门控）；实测 RVC_ADAPTIVE=0 + batch=3 会在 rvc_mem_upload 处 VkFailed。
- 单步 smoke 只证明能跑通 + loss 对齐，含一次性建图/alloc，不得当稳态性能结论（AGENTS.md §2；K-76 要求 >=10 轮中位才有区分力）。
- 推理模型用仓库现存可复现的 gan1_e50_s4100.pth；原始 gan7 模型已丢失（docs/19-验证基线与性能实测.md §1.2b）。
- 所有中间产物在 _archive/2026-12-13-cleanup/bench_products_20261213/bench_fullchain/run_20261213_061227，不进源码目录。
- 本机环境在跑分期间不干净（其它训练/bench/API 进程共存，内存漂移），按 AGENTS.md §8 的脏环境协议：这些数字只作基线记录，不作判负依据；CV 偏高的阶段必须在干净窗口复测。
- 本次运行期间检测到其它训练/bench 进程：pid=12600(20.1MB)
