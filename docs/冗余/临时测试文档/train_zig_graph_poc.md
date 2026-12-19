# T2 POC：Zig 图执行器最小验证（判别器 S forward 链）

> goal-b9365551 第三阶段｜日期：2026-10-01｜状态：**PASS**
> 上游：T1 设计（docs/参考/11-训练图下沉Zig设计.md，commit 046a0ee 之后续提交）
> 目标：一个训练子图用 Zig 图执行器跑通，对比 Python 驱动有明显提速，内存/磁盘保护生效。

## 1. 新增代码（本次 commit）

| 文件 | 内容 |
|---|---|
| `engine/src/graph.zig`（新，~140 行） | **图执行器核心**：`GraphNode` extern struct（完全镜像 `rvc_batch_add` 的 op/a/b/c/p[0..11] 扁平参数）、`Graph.create/destroy/run/wait`；run = batchBegin → 逐节点 dispatch → commit/commit_async（整图**一次提交**） |
| `engine/src/engine.zig`（+~230 行） | `pub fn batchAddOp(op,a,b,c,p)`——把 ffi.zig `rvc_batch_add` 的 26 分支 switch 抽为引擎方法，**单一来源**（ffi 与 graph 共用，消除双份 switch 漂移） |
| `engine/src/ffi.zig`（+~95 行） | 图执行器 C ABI：`rvc_graph_create(h, nodes, n) → handle`（深度拷贝节点表）、`rvc_graph_run(g, async)`、`rvc_graph_wait(g)`、`rvc_graph_destroy(g)`；handle = 堆指针 i64（与 engine 同款） |
| `engine/test_graph_poc.py`（新，~330 行） | 自包含 POC：预检 + ctypes 直调 + numpy f64 参考 + 双驱动基准（保留，可复跑） |
| `engine/_bench_br_vs_graph.py`（新，~120 行） | 公平对比：BatchRunner（Python 驱动现状）vs 图执行器，同一引擎句柄（保留，可复跑） |

设计要点：
- **SSA buffer 句柄编码数据流**：GraphNode 的 a/b/c/p9 直接引用引擎 buffer 句柄（Python 分配常驻），依赖关系天然由句柄编码，recorder 依赖跟踪屏障自动处理——图执行器只做连续 dispatch 编排。
- **生命周期约定**：Python 管理 buffer（上传/分配/释放），Graph 零 GPU 内存管理——最小侵入、可回退（env/路径切换即可回退 Python）。
- **零回归**：`batchAddOp` 是从 ffi switch 原样抽取（行为等价），引擎自测 test_ffi.py **PASS**（EXIT=0）。

## 2. 构建与自测

```
zig build --cache-dir D:\tmp_zig_build\cache --global-cache-dir D:\tmp_zig_build\global -p D:\tmp_zig_build\out   → EXIT=0
test_ffi.py（引擎全量自测，RVC_CORE_DLL=D:\tmp_zig_build\out\bin\rvc_core.dll）                                → PASS
```

产物 rvc_core.dll 1.81MB（D 盘临时目录，测试产物 ≤1GB 约束内）。

## 3. 数值验证（maxdiff）

判别器 S 结构（vits_train.py:2267-2274）：6×`conv1d_groups`（stride 1/4、groups 1/4/16/64/256、K 15/41/5）+ 6×leaky(0.1) 就地 + 1×`conv1d` post——**13 节点子图**。

- **单层矩阵**（stride 1/3/4 × groups 1/2/4/16/64/256）：引擎 vs numpy 模拟 shader 公式 **位级一致**（md=0.000），vs numpy f64 参考 **≤1.6e-7**。
  - 排查记录：初次 FAIL 源于 POC 脚本的 numpy 参考两个 bug（①stride>1 切片少元素 ②groups>1 时 w 索引用了组内 co 而非全局 co_g），**引擎本身正确**——修复参考后全 PASS。
- **整链**：图执行器输出 vs numpy f64 参考 `maxdiff=1.13e-6`（rel 6.7e-6，|ref|max=0.17）——远低于 1e-3 容差，**PASS**（f32 引擎 vs f64 精确链的典型误差水平）。
- **交叉验证**：图执行器 vs BatchRunner（真实 Python 驱动）输出 **maxdiff=0.000**（位级一致，同引擎同 shader）。

## 4. 收益数据（干净 wall）

| 驱动 | 每步耗时（30 次中位） |
|---|---|
| BatchRunner（Python 逐算子录制 + 一次 commit） | 6.075 ms |
| **Zig 图执行器（graph_run 单调用）** | **4.073 ms** |
| **提速** | **1.49x** |

裸 ctypes 基线（同引擎、无 BatchRunner 簿记）：Python 逐 `rvc_batch_add`×13+commit 4.02ms vs graph_run 3.89ms（1.03x）——说明收益大头正是 **BatchRunner 的 Python 簿记开销**（_resolve_input/_alloc_output/_record/BatchTensor 对象/链式检查等），图执行器把它们全部下沉 Zig。

外推（T1 设计预期）：训练步固定开销 ~1.5s（J27 batch=1 口径）中 Python 簿记是主要成分；判别器链每步 d_step+g_disc 出现两次 + B1 反向链，全图化后预期固定开销降 50-70%。

## 5. 内存/磁盘保护（生效记录）

- 预检：`mem_avail=10.9-11.0GB`（>4GB）、`disk_free(D:)=139.5GB`（>10GB）→ 放行。
- 单次测试产物：构建产物 1.81MB DLL + 无文件输出（全内存）——远 <1GB。
- 临时文件：构建缓存/产物全部走 `D:\tmp_zig_build\`，脚本零文件写入；`_dbg_*.py` 临时调试脚本已删除。
- 运行时监控：每次基准迭代 `monitor()` 检查可用内存 <3GB 即中止——全程 10.8-11.0GB 稳定。
- E 盘未写一字节（红线盘不动）。

## 6. 结论与下一步

**T2 达成**：Zig 图执行器最小验证通过（13 节点判别器 S forward 链，数值 PASS，对比 Python 驱动 1.49x 提速），内存/磁盘保护全程生效，可回退（rvc_graph_* 为纯新增 FFI，现有路径零改动）。

**T3 计划**（按 T1 设计分段落回策略）：
- T3-a：D1 全链（S+P 5 周期 forward）图化 → 训练中判别器段接入（RVC_TRAIN_GRAPH=1 灰度）
- T3-b：B1 段（conv1d_groups_bwd op24/25/26 + leaky_bwd op22）图化 → 判别器 backward 链
- T3-c：F3 dec forward 主体链图化
- T3-d：F1 attn 链图化
- 每步 maxdiff/loss/收益验证，改动前 commit，收益用干净 wall。
