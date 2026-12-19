# 训练性能优化现状 2026-11-26 汇总

> 汇总 K-168~K-178 用 submit_probe（rvc_ts_stats 硬件计数器）验证的结论。
> 墙钟在本机 5.6GB 内存下不可信（swap/降频，med 25s vs 正常 2.7s），
> 但 GPU busy / submits 是硬件计数器，不受影响、可复现。

## 一、根因与数字（可靠口径）

- 每步 GPU busy：B=1 916ms，B=3 2126ms
- submits/步：182（B=1/B=3 完全不变）
- GPU busy 占比：约 30%（CPU 侧占 70%）
- batch 1→3，submits 不变但 GPU busy ×2.32 → batch 串行

按调用点（gpu_split_probe，K-174）：
- _ypre_bp（dec 整图反向）：278→821ms（2.95×，最严重）
- bwd_run（判别器反向，36次）：409→831ms（2.03×）

## 二、已用硬件口径封死的方向（不要再试）

- ILP 双累加器 mode3（K-175）：busy 2119 vs 2126（-0.3%，噪声）
- FULLGPU 逐算子（K-170/172）：busy 2138 vs 2126（无收益），submits +28
- batch 拆 grid mode4+reduce（K-177）：busy 2289 vs 2126（慢 7.7%）
- ReleaseFast shader -O（K-178）：busy 901 vs 916（-1.6%），loss 逐位一致
- 梯度合并搬 GPU（K-101）：+49%
- numba / 连续化 / GC / download 合批 / tile：旧决策全无收益
- async 提交（K-105/106）：无信号

## 三、batch 串行为何难解

K-169：conv1d_groups_bwd.comp mode1 的 for bb 在 workgroup 内看似串行，
但 K-177 实测把 bb 拆到 grid.z 反而慢 7.7% —— workgroup 内循环已有足够
并行度，拆分只增加调度+归约开销。batch 方向三条路全封死。

## 四、唯一剩余方向（需立项，非单点）

1. 段级录图（K-104 / docs/14 §10.4 步骤4）：把还在 numpy 的反向段
   （vits_train.py 56 处、nn_backward.py 79 处 nb.*/asarray）改成
   bp 产节点、攒段一次录放，让梯度以 BatchTensor 流动不出显存。
   收益上限：主机侧 70% 的大块；风险：等于重写反向链，须逐位一致。
2. dec 反向 kernel 优化（K-174 靶点）：_ypre_bp 2.95× 最严重，
   其 conv_t1d_bwd 结构与判别器不同，需单独评估（不能套 K-177 方案）。

## 五、代码状态

- 所有实验（mode3/mode4）已完整回退，engine/shader 残留 0
- zig build 通过，B=1 loss=151.61515361253248 逐位零回归
- 决策记录 K-168~K-178 完整留痕
- 环境：需 ≥8GB 内存才能做完整训练 wall A/B（当前 5.6GB 仅硬件口径可靠）

## 六、环境恢复（2026-11-26 04:15）

内存已恢复 8.2GB（bench_ready 全 OK），墙钟重新可信：
BF_B=1 full 20 步基线 **med=3.631s / std=0.079**（干净锚点，与历史 3.4~3.6s 一致），loss 首步 151.61515361253248 逐位一致。
之前 5.6GB 环境下 wall 不可用（med 25s），现在 wall + 硬件计数器双口径均可靠。
段级录图（K-104）等之前无法验收的方向现在可做，但仍是周级工程。

## 七、环境恢复后的复核与断链精确定价（K-179~K-185）

可信墙钟 + 硬件计数器双口径复核旧结论，全部确认：
- FULLGPU（K-179）：med 3.676 vs baseline 3.631（慢 1.2%），loss 逐位 → 封死
- GRAPH_ASYNC（K-180）：med 3.601 vs 3.631（-0.8%，std 3.5 倍无显著性）→ 封死

K-181（可信 LOOP_PROF，推翻 K-166）：G 步 pre+merge 仅 6%，bp() 内部 1.65s 占 88% 是绝对大头。
K-182（per-op 分桶）：40 个 op 分散、无单点银弹，top4 占 61%（_ypre_bp 3.37s / matmul 1.98s / conv1d 1.91s / deweight 1.14s per 12步）。
K-183（__array__ 断链精确统计）：588 次/步，FULLGPU 开关完全不变（解释 K-179）。来源：_snap 100、conv1d_backward_gpu 65×2、_td 57、mul_backward 47、_c1/_c2_bp 各 36。
K-184（mul_const bp GPU PoC）：loss 逐位但断链 588→588，逐元素接线无效，已回退。
K-185（_reduce_to 探针）：需归约 BatchTensor 0 次 —— 断链在每个 bp 函数内直接 np.asarray，无集中入口。

**最终靶点**：断链大头是归约/快照类（_snap 100 必须 + _td 57 + conv backward），且 GPU 链上的 bp 已全 GPU（go_bt/x_bt），剩下都是链外段。消除它们 = 把链外段纳入 GPU + 配套归约/快照 kernel = 重写整条反向链。**至今 engine/runtime 实验残留 0，loss 逐位基线 151.61515361253248 保持**。

## 八、最终收益天花板（K-188，决定性）

hook __array__ 实测：断链累计墙钟 **298.6ms/步**（整步 3.704s 的 **8.2%**），下载 272.7MB/步。
即使完美消除全部 588 次断链的【下载/等待】部分，收益上限为 **8.2%**；断链后的 numpy 计算（约 1.35s/步）是另一块，其 GPU 化已被 K-98/108/157 封死，
且这 298ms 含 GPU 等待重叠部分，实际更少。

这解释了所有单点优化只有 0~8%（K-175/177/178/179/180）——主线天花板就是 8%。
剩余 92% = GPU 真算（30%）+ 无法下沉的 numpy 纯计算（top4 分散、deweight 判负、conv_t1d 不逐位）。

**最终结论**：不动模型 / 不换硬件 / 逐位一致三条硬约束下，性能优化空间已被实测封顶 8.2%。
继续投入需破逐位约束（用户裁决）或改算法/硬件（约束禁止）。这是数据支撑的绝对壁。


## 九、终局结论（K-189~K-191）

- K-189：全开所有被逐位封死的 GPU 路径（FULLGPU+GRAD_ADD+DEWEIGHT），墙钟反而慢 4.3%。破逐位约束也无收益。
- K-190：未接线的 GPU fused AdamW（op61）数值有效（p maxdiff 1.19e-7，m/v 逐位一致），收益上限约 8%。
- K-191：op61 接线会把梯度回读后的 loss 计算也搬 GPU，违反「不动模型」约束，封死。

**最终判定**：三条硬约束（不动模型 / 不换硬件 / 逐位一致）下，训练性能优化空间实测封顶 8%，
所有单点方向封死；两条剩余大改（段级录图 / GPU 优化器常驻）都需周级重写训练链并分别触碰
逐位红线 / 不动模型红线。需用户裁决：接受现状 / 立项段级录图（放宽逐位）/ 放宽不动模型约束。
