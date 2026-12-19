> 已归档至 docs/archive/2026-09-performance/，归档日期 2026-09-26，原因：1.0 规划体系重建。

# RVC-Vulkan 逐算子 Profile 报告（P0-1）

> 2026-09-20，AMD Radeon Pro VII，2s 音频 pm 路径，warm，RVC_PROFILE=1。

## 阶段耗时（min）
| 阶段 | 耗时 | 占比 |
|---|---|---|
| **rmvpe_f0** | **1822 ms** | **49.2%** |
| hubert_encode | 639 ms | 17.3% |
| dec_infer | 446 ms | 12.0% |
| 其他（pipeline/传输/后处理） | ~800 ms | ~21% |

## 逐算子（dispatch / numpy）
| 名称 | 次数 | 单次 us | 总 us | 占比 | 设备 |
|---|---|---|---|---|---|
| conv1d/gpu | 114 | 2854 | 325357 | 8.8% | GPU（Vulkan dispatch） |
| conv2d/cpu | 71 | 5984 | 424854 | 11.5% | **CPU（numpy 回退！）** |
| conv1d/cpu | 15 | 1147 | 17200 | 0.5% | CPU |
| matmul/gpu | 4 | 6035 | 24139 | 0.7% | GPU |
| layer_norm/gpu | 1 | 4661 | 4661 | 0.1% | GPU |
| embedding/cpu | 6 | 49 | 292 | 0.0% | CPU |

## 结论（实锤，回答"算子是否真走 GPU"）
1. **最大瓶颈 = rmvpe f0（49%）**，其中 **conv2d 大量回退 CPU**（71 次/425ms，
   即每调用 ~6ms 的 numpy 卷积）——这是"小/中层 conv2d 走 numpy"策略导致的，
   **不是 GPU 算不了**（引擎有 kern_conv2d，之前实测中层 im2col+BLAS 比 GPU 快，
   但用户明确要求：GPU 必须真正跑起来，不许解释成硬件特性）。
2. hubert/dec 的 conv1d 走 GPU（325ms），但 hubert attention ~300ms 未打标
   （batch runner 内，需细化）。
3. 未被打点的部分（约 2.0s）为模型层 runner/批量/numpy 处理，需下一轮细化打点。

## 下一步（按用户要求执行）
- A. rmvpe conv2d 全量切 GPU（RVC_RMVPE_CONV=vulkan 强制验证 + batch 化小层），
  目标：conv2d/cpu 71 次 → GPU，rmvpe 1822ms 显著下降。
- B. rmvpe mel/BiGRU/decode 的 numpy 热点定位并 GPU/优化。
- C. hubert attention 段细化打点。
- D. 报告随进度更新；存档 #97+。