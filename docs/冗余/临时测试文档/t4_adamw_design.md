# T4-② AdamW 优化器图化设计（父代理草拟，实施前定稿）

## 目标
train.py AdamW.step（L57-111）560 参数×~10 数组运算的 numpy 循环（opt_g 0.35s/步，batch-invariant）下沉引擎图执行。消除 Python 逐参数循环 + 数组往返。

## AdamW 表达式（每参数 p，形状任意 (Co,Ci,K)/(Co,)）
```
if wd: p *= 1 - lr*wd                 # mul_const
m = b1*m + (1-b1)*g                    # mul_const(m,b1); madd_const(g,(1-b1)) → m
v = b2*v + (1-b2)*g*g                  # mul(g,g) → gg; mul_const(v,b2); madd_const(gg,(1-b2)) → v
mhat = m / mhat_denom                  # div_const
vhat = v / vhat_denom                  # div_const
p -= lr * mhat / (sqrt(vhat) + eps)    # sqrt(vhat); add_const(eps); div(mhat, den) → t; mul_const(t,lr); p -= t
```
mhat_denom=1-b1**t、vhat_denom=1-b2**t（Python 每步算标量）。

## 引擎新增算子（仿 op6 leaky：标量经 p 位模式传）——6 个
| op | 语义 | a | b | p |
|----|------|---|---|---|
| 30 sqrt_inplace | a[i]=sqrt(a[i]) | 就地 | - | p0=n |
| 31 div_const | a[i]/=s | 就地 | - | p0=n, p1=s 位模式 |
| 32 mul_const | a[i]*=s | 就地 | - | p0=n, p1=s |
| 33 madd_const | a[i]+=s*b[i]（b=另一向量） | 就地 | 向量 | p0=n, p1=s |
| 34 sub_inplace | a[i]-=b[i] | 就地 | 向量 | p0=n |
| 35 add_const | a[i]+=s（vhat+=eps） | 就地 | - | p0=n, p1=s |

AdamW 每参数节点序列（gd=g 上传槽；m/v/p 常驻槽）：
```
p *= (1-lr*wd)        # op32 mul_const(p)
m *= b1               # op32 mul_const(m)
m += (1-b1)*g         # op33 madd_const(m, g)
gg = g*g              # op4 mul(gg=g*g 就地)——gg 临时槽
v *= b2               # op32 mul_const(v)
v += (1-b2)*gg        # op33 madd_const(v, gg)
m /= mhat_denom       # op31 div_const(m)  → mhat（就地）
v /= vhat_denom       # op31 div_const(v)  → vhat（就地）
v += eps              # op35 add_const(v)
sqrt(v)               # op30 sqrt_inplace(v)  → sqrt(vhat)（就地）
t = lr*mhat/(sqrt(vhat))  # 无 div 两向量——改用：m 就地 *= lr → op32 mul_const(m)
                         # m /= v → 需要 op34 变体？——改为：v 就地 = 1/v（新 op36 rcp_inplace？）
                         # 或复用 op31 div_const 只支持标量——需要向量/向量除
```
**修正**：`p -= lr*mhat/(sqrt(vhat)+eps)` 需要向量/向量除法。选择：
- 方案 X：加 **op36 rcp_inplace**（v[i]=1/v[i]）→ p -= lr*(mhat * (1/(sqrt(vhat)+eps))): `v` 就地 rcp（1/sqrt(vhat)+eps 后 rcp）→ `m` 就地 *= lr（op32）→ `m` 就地 *= v（op4 mul 向量×向量）→ `p -= m`（op34 sub_inplace）。
  即：v = sqrt(v)+eps → rcp(v) → m *= lr → m *= v → p -= m。**9 节点/参数，无新算子除向量除**。
- 方案 Y：加向量/向量 div op37（a/=b）。节点数同。
**选定方案 X**（只需 op30-35 + 复用 op4/op32/op34；rcp 可用 op31 div_const 的 s=1.0 实现——div_const(v, 1.0) 即 rcp！无需新 op36）。
- 方案 A（逐参数小图）：560 参数 × ~10 节点 = 5600 节点单图？引擎图节点上限？风险。
- 方案 B（形状分组图）：按形状聚类（同 (Co,Ci,K) 的参数组共享一张图，每图节点数=组内参数数×10）。m/v/p/g 槽每步 set_input（参数数×3 上传——仍大量上传）。
- 方案 C（Python 循环保留、算子下沉）：逐参数仍 Python 循环，但每参数 10 个数组 op 打包成一次图 run（减少引擎往返）——opt 每步一次 run 提交 10 节点×560=5600 节点。

## 收益预估
opt_g 0.35s/步 → 若图化后 0.1s 内（5600 节点 shader 批处理 vs numpy 逐数组）→ 每步省 0.25s×5步=1.25s/5步轮（约 1.4%）。收益有限——**T4-③ 训练循环整合才是大头**（消 g_bwd 后跨链下载重传 + opt 与 fwd/bwd 同 ctx）。

## 前置
引擎扩展需重建 DLL（D:\tmp_zig_build）+ 全量 test_ffi 回归（DLL 铁律）。新增 op30-34 的 zig kernel（sqrt/div/mul_const/madd_const/sub）+ dispatch case + 测试。

## 风险
- 5600 节点单图：引擎 GraphNode 数组上限/构建时间（需实测）。
- m/v 状态每步 set_input 上传（560×2 数组）→ 上传开销可能抵消。
- 位级一致：引擎 f32 sqrt/div 与 numpy 逐位（IEEE sqrt 一致；div f32 与 numpy f64→f32 有 ULP 差——AdamW 梯度更新非「同 kernel 双路径」比较，允许 ULP 级差（门禁口径：与 BR 版对比 maxdiff ≤1e-6 级？）——**待定：AdamW 图化后与 numpy AdamW 的 loss 差须 Δ≈0（ULP 累积在 1e-5 内）**。
