# T4-② AdamW 图化实现规格（父代理定稿，等待引擎 op30-35 扩展完成）

## 形态
**方案 C+ 简化版**：逐参数节点打包进**单张图**（或按形状分组图），每步全流程 GPU：
1. 上传全部 g（560 参数）到共享 g/gg 槽（逐参数 set_input 覆写）
2. run 图（m/v/p 就地更新）
3. 下载 p 回 params_dict（每步末）；m/v 同步下载回 numpy（保 AdamW.state 可续训）

## 每参数节点序列（13 节点，方案 X——无需向量除）
| # | op | 语义 | 槽 |
|---|----|------|-----|
| 1 | 32 mul_const | p *= 1-lr*wd | p |
| 2 | 32 mul_const | m *= b1 | m |
| 3 | 33 madd_const | m += (1-b1)*g | m, g |
| 4 | 4 mul | gg = g*g（就地） | gg |
| 5 | 32 mul_const | v *= b2 | v |
| 6 | 33 madd_const | v += (1-b2)*gg | v, gg |
| 7 | 36 mul_buf_scalar | m *= mhat_denom（b=1元素槽） | m, denom_m |
| 8 | 36 mul_buf_scalar | v *= vhat_denom | v, denom_v |
| 9 | 35 add_const | v += eps | v |
| 10 | 31 div_const | v = 1/v（rcp，s=1.0） | v |
| 11 | 32 mul_const | m *= lr | m |
| 12 | 4 mul | m *= v（就地） | m, v |
| 13 | 34 sub_inplace | p -= m | p, m |

## 槽分配
- p_i / m_i / v_i：每参数 3 个常驻槽（N×3 个 mem_alloc）
- gg 槽：**共享一个最大参数尺寸槽**（gg 被节点 6 消费后不再用；g 上传也复用此槽——g 被节点 3 消费后不再用）
- g 上传：set_input(g, gg_slot) 逐参数覆写 → 节点 3/4 读 gg_slot

## 图组织
- 试单图：全部参数节点拼接（~560×13=7280 节点）。若引擎图节点上限/构建超时 → 按形状分组（同形状参数一组，每组一张图，每步多图 run）。
- 标量位模式：`struct.pack('<f', s)` → i32 位 → 存 p_tuple11 的 p1。
- denom：mhat_denom=1-b1**t、vhat_denom=1-b2**t 每步 Python 算（标量），div_const 的 s 每步不同 → **节点 p 参数不可每步改**（图编译后固定）→ **方案：denom 用共享 denom 槽**？不行——div_const 是标量就地。
  **修正**：div_const 的 s 是编译时常量 → 每步 denom 变化需重构图？不行！
  **改用**：`m *= (1/mhat_denom)`（op32 mul_const——s 编译时固定也不行）…
  **最终方案**：mhat_denom/vhat_denom 每步上传到**标量 buffer 槽**，用**向量/标量乘**——引擎没有「buffer标量×buffer向量」算子！
  **再修正**：AdamW denom 在 t 大时趋近 1（b1**t 指数衰减）——但 t=1 时 mhat_denom=1-b1=0.2、vhat_denom=1-b2=0.01——非 1！
  **方案 Z（每步重构图代价）**：图按 t 重建？每步 560×13 节点构建 ~ms 级？引擎 graph_create 开销未知。
  **方案 W（最简正确）**：denom 就地用**除常量的倒数**——不行仍常量。
  **方案 V（标量槽算子）**：引擎加 op36 `mul_buf_scalar`：a[i] *= b[0]（b 是 1 元素 buffer，可每步上传）——1 个新算子解决 denom 变化！
  同理 lr 固定、eps 固定、b1/b2 固定、wd 固定——只有 denom 每步变。
  **选定方案 V**：新增 **op36 mul_buf_scalar**（a[i]*=b[0]，b 为 1 浮点 buffer）。节点 7/8 改用 op36（m *= denom_buf[0]），denom_buf 每步 upload（mhat_denom/vhat_denom 两个 1 元素 buffer，每步覆写）。
  节点表更新：7→op36(m, denom_m)、8→op36(v, denom_v)。
  **需求变更**：子代理需加 op36（mul_buf_scalar）——**发补充消息**。

## 验证（DLL 重建后）
1. **引擎算子自测**（临时脚本，用完即删）：op30-36 每算子小数组对比 numpy（sqrt/div_const/mul_const/madd_const/sub/add_const/mul_buf_scalar 各 1e-6 内）。
2. **门禁** `_t4_opt_gate.py`：同权重同梯度，AdamW numpy vs 图化多步（t=1..5），m/v/p maxdiff（numpy 全程 f32 数组+标量 Python f64 vs 引擎 f32 位模式 → 允许 ULP 级差，阈值 m/v/p ≤1e-5；多步不累积发散）。
3. **灰度** `_t4_opt_gray.py`：完整 train_step（RVC_TRAIN_GRAPH_OPT=1 vs 0）×5 步 6 分量 loss Δ（参照 _t4_train_gray 模板，Δ≤1e-5 且多步不放大）。
4. **收益** `_t4_opt_bench.py`：opt_g.step 单步 wall（numpy vs 图化，batch-invariant 0.35s 基线）。
5. **回归**：test_ffi 全量 PASS（DLL 铁律）。

## 分派
- env `RVC_TRAIN_GRAPH_OPT=1` → train.py AdamW.step 走图化（opt_g/opt_d 共用）；默认 numpy。三态同 T4-1 模式。
