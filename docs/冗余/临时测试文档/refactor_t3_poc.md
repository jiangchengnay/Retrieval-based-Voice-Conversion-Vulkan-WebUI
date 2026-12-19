# R-T3 POC：async_run/wait_all 机制验证（2026-10-01）

> goal-97da2d97 阶段二第 4 项。职责：验证「GraphRunner.async_run + wait_all」机制正确性与收益模式，为 T4 逐段接入训练循环提供依据。
> 脚本：`_diag/refactor_t3_poc.py`（真实判别器 S 图 A/B 双缓冲，8 轮同步 vs 异步双提交）。

## 1. 改动（Python 侧，Zig 零改动）

`runtime/graph_runner.py`：
- `async_run(g)`：`rvc_graph_run(g, 1)`（commit_async 不等待，MAX_INFLIGHT=4 在途）
- `wait_all()`：`rvc_graph_wait`（engine-wide，需任意有效图句柄，无在途 no-op）
- `__init__` 记 `_last_async`（wait_all 用句柄）

## 2. 实测（真实判别器 S 图，T=1024, B=1，权威 DLL）

| 指标 | 值 | 判定 |
|---|---|---|
| 数值一致性（同步 vs 异步同图输出） | **maxdiff=0.000e+00** | ✅ PASS |
| 同步双提交中位 | 9.1ms | 基线 |
| 异步双提交中位 | 5.0ms | **-45%** |
| 收益来源 | 消除中间同步往返（A 完成后才提交 B）+ set_input CPU 工作与 GPU 执行重叠 | 机制确认 |

## 3. 机制结论

1. **异步提交正确**：async_run 后 wait_all 结果与同步逐段完全一致（maxdiff=0）。
2. **收益模式成立**：两个无依赖图连续 async 提交，wall 接近单图执行（GPU 队列流水线衔接无空隙，CPU 侧不再逐段阻塞）。
3. **真实训练放大预期**：POC 单图 ~5ms（小图，收益以往返开销为主）；训练步 298 次 submit/步（判别器 18 次 bwd ×2 + 多段 fwd），步内 4 段并行 + 批量 wait barrier 的收益应远超 POC（R-T2 §4.1 预估 4.8-6.7s 回收）。

## 4. T4 接入要点（下一步）

- 把 train_step 的逐段 `gr.run(...)` 改为「提交→延迟 wait」：g_fwd async → d_step real async → barrier → g_disc + g_bwd async → barrier → opt。
- 注意 BatchTensor 惰性下载：wait 必须在**首次消费图输出（numpy 下载）之前**——T4 需核对每段输出的首个消费点，确保 wait 位置正确。
- 保持 env 开关（默认 0）零回归，逐段灰度门禁 G1（p≤1e-8）后再全开。

## 5. 遗留

- RVC_TS 污染（23s/步）仅限测量工具，T4 全程关闭，性能以干净 STEP-PROF 为准。