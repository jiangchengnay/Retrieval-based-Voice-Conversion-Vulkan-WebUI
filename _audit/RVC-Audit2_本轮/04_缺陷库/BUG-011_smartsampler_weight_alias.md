# BUG-011: SmartSampler 保存"段最优"时持有参数引用而非快照 → 落盘的是最新权重

- **严重度**: 中等（功能异常：best_segment/best_global 保存的不是最优步的权重，静默错误）
- **模块**: runtime/train/smart.py : observe/_update_segment/_finalize_segment (L155-207)
  + save_checkpoint (L27-34)；调用点 train.py:1016
- **发现时间**: 2026-10-11

## 现象
SmartSampler 的段最优/全局最优保存的权重，是**触发 finalize 那一刻（段末）的当前权重**，
而非段内 loss 最低步的权重。

## 复现
脚本: sandbox/bug_smart.py
- step1: loss=0.1（最优），参数 = [1,1,1] → _seg_best_weights 记引用
- step2: loss=0.5（更差），参数被就地改成 [9,9,9] → step%2==0 触发 finalize
- best_segment_01.npz 内容 = **[9,9,9]**（期望 [1,1,1]）

命令: .venv\Scripts\python.exe "E:\valkyr-api-python\projects\RVC-Audit2\sandbox\bug_smart.py"
输出:
    best_segment weights: [9. 9. 9.] (expected [1,1,1])
    global: [9. 9. 9.]

## 根因
train.py:1016 传 `net_g.parameters()`——返回 {k: ndarray}，ndarray 是**模型权重的
同一对象**（非拷贝）。SmartSampler._update_segment 把该 dict 存进 `_seg_best_weights`
（仅记引用）。训练主循环的 AdamW 就地更新这些 ndarray（L170-188 `p -= ...`），
故 `_seg_best_weights` 的内容随训练**持续变化**。_finalize_segment 调 save_checkpoint
时 `np.asarray(v)` 对 ndarray 不拷贝，直接写当前内容 → 落盘的是最新权重。

## 预期依据
"段最优"语义要求保存 **loss 最低那一步**的权重快照。当前保存的是段末权重，
与语义不符（best_segment_{seg}.npz / best_global.npz 名不副实）。

## 影响
- SmartSampler（方案二）产出的"最优模型"实际是"段末模型"——可能明显差于真最优。
- best_global.npz 同理（跨段比较 loss 但存的是引用）。
- _in_memory 内存池同样持引用（淘汰/排序基于历史 loss 但权重已变）。
- 仅当 smart_sampling.enabled=True 时触发（WebUI 方案二/工作区 smart 配置）。
