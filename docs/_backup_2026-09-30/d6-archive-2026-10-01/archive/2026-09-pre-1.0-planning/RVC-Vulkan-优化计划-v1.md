> 已归档至 docs/archive/2026-09-pre-1.0-planning/，归档日期 2026-09-26，原因：1.0 规划体系重建。

> 已合并至 [docs/优化主线计划.md](../优化主线计划.md)。本文件为归档历史，内容不再更新。

# RVC-Vulkan 优化计划 v1

> 基线：RVC-Vulkan-性能基线-v1.md（archive #123）
> 建立日期：2026-09-21 | 最后更新：2026-09-21
> 纪律：见第二节 | 当前进行中：见第三节 | 进度日志：见第六节

## 一、长期目标

把 RVC-Vulkan 端到端 RTF 从当前（12s pm 正常频率 14.6s / 150s pm 131.6s）
压缩到 CUDA 参考的 1.5 倍以内（12s pm ≤ 5s / 150s pm ≤ 60s），
且不破坏确定性、不引入崩溃、不牺牲输出质量。

成功标准（按优先级）：
1. dec 搬运从 2.40GB/1.36GB 降到 <200MB/100MB（12s pm）
2. CPU numpy 回退从 ~4.3s 降到 <1s（12s pm）
3. 同步等待从 ~7s 降到 <2s（12s pm）
4. 12s pm 墙钟 ≤ 5s，150s pm ≤ 60s
5. rmvpe 同步受益（150s rmvpe ≤ 100s）
6. 确定性和输出质量不回归（maxdiff=0 对 FIXED_SEED）

## 二、纪律（全程遵守）

1. **一次只做一项任务**。做完一项、回归测试、更新文档，再做下一项。
2. **每项改动前先存档**当前 commit / 配置，改坏了能回。
3. **每项完成后必须回归测**：12s pm + 12s rmvpe（省电模式即可），
   对比基线文档数值，记录前后。
4. **输出质量不可回归**：每项改动后跑 FIXED_SEED=123 确定性测试，
   并与基线输出 wav 对比 maxdiff（应为 0 或可解释）。
5. **遇到阻塞**：记录到第六节"阻塞项"，跳过，做下一项，不卡死。
6. **不擅自扩大范围**：任务清单外的优化，先记到第六节"候选"，不直接做。
7. **每次继续前先读第三节"当前进行中"**，避免忘记做到哪。
8. **每完成一项，更新第三节 + 第六节**。

## 三、当前进行中

> 每次开工先读这里。

- 当前任务：**P1（T2.1-2.4）+ T1.3 完成**；**T1.1 wall 达标**（12s pm 15.5→6.5s<8s 验收线）；**T1.1 方案完备**（docs/T1.1引擎grid分段设计.md 代码级落点 + docs/T1.1实施草案.md slice_batch API/conv_t1d 段边界数学）——搬运字节（2.92GB）治本需引擎 grid 分段，专门会话可直接开工
- 状态：**T2.1 完成**（einsum→matmul，02a2587）；**T2.2 评估=无收益**（enc_p T5 固定布局+引擎固定开销）；**T2.3 完成**（leaky numba，4b4cd90）；**T2.4 完成**（resblocks 上传一次，12287f4）；T2.5 完成（音质 F3-B 填零池）；**T1.3 完成**（download HOST_CACHED+invalidate c73658a；池 24/1024 56d0412——12s pm 6.5s / 150s pm 93.9s，逐位一致）；**F4 门禁全过**（正确参考参数 rms=1.0/prot=0.33，mel 全段 0.81-0.90，等用户听感确认）
- 上次更新：2026-09-22

## 四、任务清单（按优先级，含预期与验收）

### 阶段一：搬运消除（P0，预期最大收益）

**T1.1 dec resident 高级别 ups 超限只降级该级**
- 现状：12s 块第 3 级后 oL 576000×192 超 GRID → 整段回退逐级，搬运 2.40GB up / 1.36GB dn（B1/B2/B3 实测）
- 目标：只降级超限的那一级（ups 或 ResBlock），其余级保持 resident 驻留
- 预期：12s 搬运 → <200MB，wall 14.6s → ~6s
- 验收：12s pm wall < 8s，搬运 < 500MB，输出 maxdiff=0
- 参考：B1/B2/B3 数据；docs/dec搬运修复方案.md（含实现草稿；注意：此前自主尝试"降级级下载 x→_dec_ups_single→上传"实测无效——高级别 x 本身 ~1.2GB，需**重新诊断为什么降级未触发/未减搬运**，可能需 GPU 内级联而非下载）

**T1.2 gan1 resident ups 列对齐**
- 现状：gan1 ups rate=[10,10,2,2] 与 noise_strides 推断 [40,4,2,1] 不对齐，同进程 f0G48k→gan1 切换崩溃（差 8 列）
- 目标：resident 按实际 ups oL 对齐 noise，或该级降级
- 验收：同进程连续切换模型不崩，输出正常
- 参考：扩展 1（分进程 gan1 12s 27.83s 正常；残留疑 _wn 类缓存或 dec_batch）

**T1.3 staging 同步批量化**
- 现状：每次 upload/download 都 submitOneShot + vkQueueWaitIdle，212 次 up + 133 次 dn 全队列等待（C1/C2）
- 目标：批量 submit + 单次 wait，或异步提交
- 预期：搬运中同步部分（~7s）大幅下降
- 验收：12s 搬运 wall < 5s，输出 maxdiff=0
- 参考：C1/C2

### 阶段二：CPU 回退算子 GPU 化（P1，预期中等收益）

**T2.1 einsum bmm GPU kernel（hubert attention）**
- 现状：30 次 1.28s
- 预期：→ ~0.2s
- 验收：hubert 段 wall 下降 ≥1s，maxdiff=0

**T2.2 pad GPU kernel**
- 现状：57 次 1.07s
- 预期：→ ~0.2s

**T2.3 leaky_relu + gelu GPU kernel**
- 现状：0.51s + 0.36s
- 预期：→ ~0.1s

**T2.4 ascontiguousarray 布局优化**
- 现状：535 次 0.91s
- 目标：减少不必要拷贝（能原地就原地）

**T2.5 mem_alloc buffer 池复用**
- 现状：272 次 0.97s
- 目标：复用 buffer，减少分配

### 阶段三：调度 / overlap 探索（P2，预期小收益）

**T3.1 多队列 / 异步提交**
- 现状：引擎单队列 + mutex 串行化，BP=2/4 无收益（F1）
- 目标：评估引擎级多队列改造的可行性与收益
- 注意：需引擎级改造，可能是大工程，先评估再决定

**T3.2 CPU / GPU overlap**
- 现状：严格串行
- 目标：把 CPU numpy 段与 GPU 段重叠

### 不做清单（已确认无收益，禁止做）

- BiGRU GPU 化（D2 实测逐帧 dispatch 更慢：估算 0.54s>host 0.155s）
- mel FFT GPU 化 / conv-STFT 替代（D4 实测慢 78 倍）
- FP16 conv（E1 本机无 HW 加速，matmul 也仅 1.1x）
- 多 stream 在单队列 mutex 下（F1 实测 GPU busy 不变）

## 五、每项任务的执行流程

1. 读第三节"当前进行中"，确认任务号
2. 读第四节对应任务的现状/目标/验收
3. 存档当前状态（commit / 配置）
4. 改代码
5. 回归测：12s pm + 12s rmvpe + FIXED_SEED 确定性
6. 对比基线数值，记录前后
7. 更新第三节（下一项）、第六节（进度日志）
8. 若阻塞，记第六节"阻塞项"，跳到下一项

## 六、进度日志 / 阻塞项 / 候选

### 基线数据（P1+T1.3 完成后实测，2026-09-21，正常频率）
| 指标 | 12s pm | 150s pm | 150s rmvpe |
|---|---|---|---|
| 墙钟 | **6.5s**（原 14.6s 正常频率基线） | **93.9s**（原 131.6s） | **177.7s**（原 257.3s） |
| GPU busy | 1.18s（~16%） | — | — |
| up/dn | 1.28GB/1.64GB（12s 块，原 2.66/1.64） | — | — |
| CPU 回退 | einsum 0（T2.1 消除）/pad 0.16s/leaky 0.07s（numba）/gelu 0.15s/ascontig 0.13s/mem_alloc 0.04s（池） | — | — |
| 同步等待 | 固定开销实测仅 1.2-1.6ms/次（非旧估 50ms）；download 带宽原 0.4GB/s 已修到 2GB/s | — | — |

### 进度日志
| 日期 | 任务 | 前后对比 | 结果 | commit |
|---|---|---|---|---|
| 2026-09-21 | T1.2 | 同进程切模型：崩→11.15s 6s pm 正常 | 完成（get_vc 加 _weights.free_all；单模型 2s 1.77s 不受影响） | fix(T1.2) |
| 2026-09-21 | T1.2 回归 | 12s pm 15.72s（基线省电 16.2s）持平略好；12s rmvpe 26.94s（基线 31.1s）好 7s | 无破坏（free_all 清理更干净） | — |
| 2026-09-21 | 音质回归修复 | 输出池复用污染：2s 带宽 15.8→20.2k、16k 处 -61.8→-59.0dB；0-2s 段 24k 健康 | 完成（RVC_OUT_NO_POOL=1）；确定性 maxdiff=0、性能正常、尾音噪声底 1.3dB<3dB | c789e21 |
| 2026-09-21 | 音质验证（决定性） | torch 对照：我们 dec 与 torch 逐位一致（maxdiff=0，16k 均 -82.8dB） | **dec 无缺陷**；参考 16k+ 差异系参考链路固有（非回归）；验证实质通过 | —（REPORT 7 轮） |
| 2026-09-21 | T2.1 评估 | enc_p attention 中间件 numpy einsum（30 次 1.28s/12s）→ GPU 化：attn_qk 布局不兼容（分离头+相对 bias），需 matmul batch 适配+softmax GPU（中等工程） | 评估→候选/需干净上下文实施 | — |
| 2026-09-21 | T2.5 | mem_alloc buffer 池复用（RVC_OUT_NO_POOL） | **完成**（音质修复 c789e21 一并落地：复用污染修复） | c789e21 |
| 2026-09-21 | T2.3 评估 | gelu_erf 6 处（hubert numpy 路径+enc_p FFN）需重构所在路径（中等），收益 0.32s 小 | 评估→候选 | — |
| 2026-09-21 | T2.5（音质 F3-B 落实） | mem_alloc buffer 复用改为**填零版**（engine rvc_mem_fill_zero GPU 填零+池命中填零）——复用安全（无旧值污染）且保留池复用（防 VkFailed） | 完成（彻音质 F3-B，dedd8c3） | dedd8c3 |
| 2026-09-21 | T2.1 落地 | enc_p attention 4×einsum（numpy 慢路径，30 次 0.58s）→ np.matmul（BLAS bmm；同 hubert _attn_numpy 教训） | 12s pm 15.5→14.3s；确定性✓；输出 1LSB 舍入差（BLAS 路径，可解释） | 02a2587 |
| 2026-09-21 | T2.2 评估 | pad 57 次 0.78s：大头=enc_p T5 相对位置固定布局（不可动）；引擎单算子固定开销 6-13ms/次 vs numpy 小 pad → 57 次全 GPU 更慢 | **无收益，不做**（现状已≈目标 0.2s） | — |
| 2026-09-21 | T2.3 落地 | leaky_relu（dec 逐级回退路径 6 次 0.31s，数据在 CPU 上 GPU 无益）→ numba 并行内核；gelu 批量路径已 GPU（conv 栈超限回退已 numba） | 12s pm 14.3→11.7s；leaky 0.31→0.07s；逐位一致 | 4b4cd90 |
| 2026-09-21 | T2.4 落地 | _resblocks_batch 每 rb 上传同一 x_np（copy+leaky 各一，108 次 1.75GB ascontig 拷贝）→ x_np 上传一次为 BatchTensor，各 rb 工作副本 GPU 内 copy | 12s pm 11.7→10.5s；拷贝 1.75GB→0.46GB；逐位一致 | 12287f4 |
| 2026-09-21 | T1.3 落地 | download staging HOST_COHERENT→HOST_CACHED+invalidate（AMD 读回对 coherent 慢，实测 0.4GB/s；non-coherent+读前 invalidate 恢复 ~2GB/s）；upload 保持 COHERENT（实测持平） | 12s pm 10.5→7.3s；读回 5 倍；下载 5.33→1.03s；逐位一致（pm+rmvpe maxdiff=0） | c73658a |
| 2026-09-21 | T1.3 池优化 | 输出池参数扫描 8/512→24/1024 + 字节预算 3GB（dec 同尺寸并发持有超限导致重复 mem_alloc；150s rmvpe 曾 VkFailed——池 24/1024 无字节限制时 UNet+池叠加超 16GB） | 命中 40%→~70%；12s pm 7.3→6.5s；**150s pm 93.9s / 150s rmvpe 177.9s（均 <历史 131.6/257.3s）**；逐位一致 | 86d4bba + 56d0412 + 52e0875 |

### 阻塞项
| 任务 | 原因 | 需要什么 |
|---|---|---|
| T1.1 | 12s 块 ups1/2/3 输出点数 2.2x/4.4x/8.8x 超 GRID（诊断实测：oL=72000/144000/288000，pts=36.9M/73.7M/147.5M）；"只降级该级（下载 x→切分→上传）"已实测无效（下载 ups3 输入 x=295MB 本身即大搬运）；**2026-09-22 重新诊断（T2.4 后）**：dec 级间 numpy 往返 = 搬运大头（12s 块 ups 每级 dn ~172MB、resblocks dn 56-100MB、ups up 175MB，TOTAL 1.28GB up/1.64GB dn；resident 0 命中因 12s 超限整段回退）——Python 层无解（ResBlock 时间维切分需 numpy 段间拼接），治本需引擎统一 grid 分段（15+ shader 加段偏移 uniform + dispatch 循环） | 新会话/专门引擎改动（大改造） |
| T1.1 wall 已达标 | 经 T2.1-2.4 + T1.3（下载读回 5 倍 + 池命中 40→70%）累计，12s pm 15.5→**6.5s**（<T1.1 验收线 8s）；搬运仍 2.92GB（up1.28/dn1.64，PCIe 带宽 2GB/s 已到顶）——wall 达标、字节未达标，剩余需引擎 grid 分段 | 引擎统一 grid 分段（大改造） |

### 候选（任务清单外，先记不做）
| 想法 | 来源 | 优先级 |
|---|---|---|
| T1.3 批量提交（engine upload 异步化：memUpload submit 不 wait + 依赖时统一 wait——省 133×~50ms wait；但 engine 改造中等+风险） | T1.3 评估（实测固定开销仅 1.2-1.6ms/次，非 50ms；download 带宽 0.4GB/s 才是大头——已用 HOST_CACHED+invalidate 修到 2GB/s，c73658a） | P0（已部分落地） |
| T1.1 引擎统一 grid 分段（15+ shader 加段偏移 uniform + dispatch 循环） | T1.1 阻塞分析 | P0 |
| slice_length 切块（5s/3s）规避 dec 超限 → resident | 实测 12s pm 反慢（6.59→7.72s：上传次数 162→768、hubert 每块重算）+ 输出 maxdiff 44594（切块拼接语义差异，与不切分不一致）——**弃用**；治本仍 T1.1 | 放弃 |