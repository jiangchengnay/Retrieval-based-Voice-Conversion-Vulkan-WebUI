# T4-1 设计笔记：enc_q PosteriorEncoder + flow 图化

状态：设计定稿（侦察完成），待实现。日期：T4 阶段。

## 1. 目标
把 enc_q（pre→16 层 WN→proj）与 flow（4 层耦合，每层 slice→pre→3 层 WN→post→add→concat→flip）的
前向卷积链下沉到图执行器（EncGraph 分段图集），Python 只做无图 op 的衔接
（tanh/sigmoid/slice/exp/concat/flip）与数据搬运。backward 走既有 GPU 链
（record_* bp 回写 BatchTensor，J19 模式）。

## 2. 三态分派（完全仿 enc_p L1996-2010 / T3-d）
- enc_q：`RVC_TRAIN_GRAPH_ENCQ=1` → `_forward_graph`；`=0` 且 `RVC_TRAIN_BR_FWD_ENCQ=1` → `_forward_br`
  （GPU 链式基准，同 kernel）；默认 → `_forward_np`（现有 numpy）。
- flow：同，开关 `RVC_TRAIN_GRAPH_FLOW` / `RVC_TRAIN_BR_FWD_FLOW`。
- 两 GPU 路径（graph vs br）同 kernel（引擎 conv1d op2）→ 门禁位级一致期望 0.000000000000e+00。

## 3. 图段划分与槽布局
kernel/pad 全部从权重 shape 动态推导（K=w.shape[2], s=1, pad=(K-1)//2, dil=1）——图结构固定于 key 缓存，
训练中权重形状不变。

### enc_q 图集（key=("encq", B, F)，35 图）
- `pre`：conv1d(x, pre_w, pre_b) + mul_inplace(xmask) → h 槽（2 节点）
  - record 拆两笔：`record_conv1d(h0_bt, x, pre_w, pre_b, pad)` + `record_mul(h_bt, h0_bt, xmask_full)`
  -（h0_bt/h_bt 同 buffer 不同 BatchTensor 对象，J19 梯度 id 分离；mul bp 的 b 侧梯度被
    x_mask 的 mark_const 跳过——a 快照为覆写后值的误差无碍）
- `cond`：conv1d(g, cond_w, cond_b) → g_cond 槽（1 节点，K=1, pad=0）
- 每层 i（0..15）：
  - `in.{i}`：conv1d(cur, in_w, in_b, pad=2) → x_in 槽（1 节点）
  - Python 衔接：g_l=slice(g_cond)；acts_in=x_in+g_l；t=tanh(..0..hid)；s=sigmoid(..hid..)；
    acts=t*s（全部 tape op，bp 写回 x_in_bt）
  - `rs.{i}`：conv1d(acts, rs_w, rs_b, pad=2) → res_skip 槽（1 节点）
  - Python：res/skip=slice；cur=(cur+res)*x_mask；out=add(out,skip)（末层 out=res_skip）
- `proj`：conv1d(h, proj_w, proj_b) + mul_inplace(xmask) → stats 槽（2 节点，同 pre 拆两笔）
- m/logs = tape.slice(stats)；z = (m + exp(logs)*randn) * x_mask（Python，无图 op）

### flow 图集（key=("flow", B, F)，4 层 × 8 图 = 32 图）
每层 idx∈(0,2,4,6)，与 ResidualCouplingLayerTrain.forward 同构：
- `l{idx}.pre`：conv1d(x0, pre_w, pre_b) + mul_inplace → h（2 节点）
- `l{idx}.in.{i}` / `l{idx}.rs.{i}`（i=0..2）：同 enc_q WN 段（3 层）
- `l{idx}.post`：conv1d(h, post_w, post_b) + mul_inplace → m（2 节点）
- x1' = (m+x1)*x_mask（tape op）；x = concat([x0,x1'])→flip（tape op，Python）

## 4. 衔接与梯度链
- 图输出全部 bt(name)=BatchTensor(chain_br, bid, shape) 包装；衔接/激活用 tape op
  （slice/tanh/sigmoid/mul/add/exp/concat/flip 现成带 bp）→ bp 写回 BatchTensor id → 保 GPU 链。
- record_* 仅登记 bp（不重算 fwd），与 forward_br 同 record 序列 → backward 零上传消费图 buffer。
- WN 权重 deweight：每步 `tape.deweight_norm(w_v, w_g)` → set_input（f32）+ record 输入
  （dec 现有模式，梯度经 deweight bp 回 w_v/w_g）。
- 每层衔接传输量：x_in 下载 [1,2hid,F] + acts 上传 + res_skip 下载 + cur 上传 ≈ 4MB×28 层（enc_q 16 + flow 12）≈ 110MB/步。

## 5. 门禁 / 灰度 / 收益（脚本）
- `engine/_t4_graph_same.py`：交替 GRAPH=1 vs BR=1（enc_q 与 flow 一起测），compare
  z/m/logs（fwd）maxdiff + 全参数梯度 maxdiff，B=2/P=64 与 B=1 两轮，期望 0.000000000000e+00。
- `engine/_t4_train_gray.py`：冷启动 5 步 6 分量 loss Δ=0.000（仿 _t3d_train_gray）。
- `engine/_t4_bench_alt.py`：两模式×3 轮交替取 clean wall 中位（仿 _t3d_bench_alt）。
- DLL 铁律：`$env:RVC_CORE_DLL='D:\tmp_zig_build\out\bin\rvc_core.dll'`（需含 graph 符号）。

## 6. 实现位置
- graph_runner.py：`GraphRunner.encq_graph()/flow_graph()`（复用通用 enc_graph 缓存语义）+ `_build_encq` / `_build_flow`。
- vits_train.py：`PosteriorEncoder.forward` 分派 + `_forward_np/_forward_br/_forward_graph`；
  `ResidualCouplingLayerTrain._forward_br/_forward_graph`；`ResidualCouplingBlockTrain.forward` 分派。

## 7. 风险
- record_mul 的 a 快照为覆写后值：仅影响 b 侧（mask）梯度，mark_const 跳过——已论证安全。
- 图内 mul_inplace 幂等冗余（enc_p 同款）；pre/proj 的 mask 乘在 conv **输出侧**（语义正确，
  不能学 enc_p 预乘输入）。
- B>1（门禁用）：xmask/buffer 长度按 B·hid·F 分配；g_cond slice 同向广播。