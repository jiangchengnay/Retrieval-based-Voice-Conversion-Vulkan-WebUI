# 说话清晰度参数设计（_diag/clarity_param_design.md）

> 日期：2026-09-22 | 状态：**设计文档——为"说话清晰度参数"铺路** | 基于 B1–B4 已实锤事实，不编造
> 关联：_diag/faiss_diff.md（B2 根因）、_diag/repro_muddy.md（B3 复现）、runtime/pipeline.py（B4 落地）

---

## 1. 目的

本设计文档为**未来的"说话清晰度参数"**铺路：把当前已实锤的检索语义问题（糊/口齿不清/咬字怪）
与已落地的 B4 修复参数（`retrieval_mode` / `brute_mix`）整理成可继续演进的清晰度控制体系，
明确"该控哪些变量、各变量预期什么效果、有什么副作用、怎么标定"，并为后续扩展
（nprobe 暴露、per-purpose 预设、A/B 听感测试）预留位置。

一句话目标：**把"检索近邻集合"从用户不可见的内部实现，变成可调、可标定、可验证的清晰度旋钮**，
且不破坏与正版 RVC 检索语义的对齐基线（`retrieval_mode="ivf"` 默认）。

---

## 2. 糊的来源维度分析

### 2.1 根因链（B1+B2+B3 已闭合，事实）

```
faiss_reader 解析正确（B1：maxdiff=0 逐字节对齐 faiss.reconstruct_n）
  ↓
但检索语义不一致（B2：正版 faiss index.search() = IndexIVFFlat 近似检索，
  nprobe=1 只搜 query 最近 1 个簇中心所在桶；旧实现把 .index 解析成
  FeatureIndex 后做全量暴力 L2，搜全部 74606 条）
  ↓
top-k 命中重合率仅 0.1364（每帧中位 1/8），加权混合特征 maxdiff 2.23
  （能量 0.111 vs 0.097）——检索近邻集合不同 → 混合特征分布显著偏移
  ↓
模型 G 在"正版 IVF 近似检索混合特征"分布上训练，喂入不同分布
  → 输出退化（糊/口齿不清/咬字怪）（B3：index_rate 0→0.75 时
    mel 相关 0.8353→0.8240，检索在拉偏而非修正）
```

### 2.2 按维度拆解"糊"

| 维度 | 机制 | 证据 |
|---|---|---|
| 检索近邻集合不同 | 近似检索（簇内候选）vs 全量暴力（全局候选），top-k 成员高度不一致 | 重合率 0.1364（B2） |
| 混合特征分布偏移 | 近邻集合不同 → (1/d)² 加权混合出的特征向量不同 → 偏离训练分布 | maxdiff 2.23（B2） |
| G 输出退化 | 输入分布偏移 → 解码器输出在音色/清晰度上漂移 | mel 相关下降、听感糊（B3） |
| 检索强度放大 | index_rate 越大，检索特征的权重越大，分布偏移越被放大 | index_rate 0→0.75 拉偏（B3） |

要点：**"糊"不是单一变量造成的，而是"近邻集合 + 混合比例（index_rate）+ 检索强度"三者耦合的结果**。
清晰度参数体系必须同时覆盖这三者，否则单独调 index_rate 只是在两个坏分布之间折中。

---

## 3. 已实现的参数（B4 落地）及语义

### 3.1 参数一览

| 参数 | 类型/范围 | 默认值 | 语义 |
|---|---|---|---|
| `retrieval_mode` | `"ivf"` / `"brute"` | `"ivf"` | 主检索路径：`"ivf"`=正版 IVF 近似（对齐 faiss nprobe 语义，默认）；`"brute"`=全量暴力 L2 为主 |
| `brute_mix` | float 0~1 | `0.0` | 另一路检索结果按比例混入主结果。`mode="ivf"` 时混入暴力结果；`mode="brute"` 时混入 IVF 结果。0 = 只用主检索不混合 |

### 3.2 与用户原始需求的对应

用户原话方案：
- **主检索切换开关**（默认正版 IVF 原版；打开开关 → 暴力检索为主）= `retrieval_mode`；
- **混合条**（默认 0% = 只用正常检索；如 20% = 混 20% 暴力结果；开关打开则反过来暴力为主、混 20% 普通检索）= `brute_mix`；
- **混合方式由实现者决定** —— 当前实现落地为**检索特征层面的线性混合**：

```
feat_final = (1 - brute_mix) * feat_main + brute_mix * feat_aux
```

其中 `feat_main` / `feat_aux` 是各自检索路径按 `(1/d)²` 加权归一化后的混合特征
（每帧一个 768 维向量），再经 `index_rate` 与 hubert 原始特征融合：
`feats = blend * index_rate + feats * (1 - index_rate)`（pipeline.py `_vc_prepare`）。

> 注：混合发生在**检索特征层**（检索结果 → 特征向量 → 线性加权），而非 top-k 候选集层面，
> 是"由实现者决定"的当前选择；未来若需候选集层面混合可另行演进（见 §7）。

### 3.3 落点（vc_single → pipeline）

```
vc.vc_single(..., retrieval_mode="ivf", brute_mix=0.0)          # runtime/vc.py:425-426
  └─ pipeline.pipeline(..., retrieval_mode=..., brute_mix=...)   # runtime/vc.py:508-509
       └─ pipeline._vc_prepare(index, index_vectors, index_rate,
                               retrieval_mode="ivf", brute_mix=0.0)   # pipeline.py:408
            ├─ _ivf_strict_search(index, npy, k=8)   # 严格逐行桶检索（对齐 faiss nprobe）
            ├─ search_l2(npy, full, k=8)             # 全量暴力（IVFIndex 内部全量存储）
            └─ blend = (1-brute_mix)*main + brute_mix*aux   # 特征层线性混合
```

参数默认值定义处：`runtime/pipeline.py`（`_vc_prepare` / `pipeline` 签名，`retrieval_mode="ivf"`、`brute_mix=0.0`）、
`runtime/vc.py`（`vc_single` 签名同默认）。WebUI 可暴露这两个参数（设计预留，见 §7）。

### 3.4 B4 修复验证（事实）

- 严格桶检索 vs faiss blend **maxdiff 3.6e-7**（数值对齐）；
- 候选充足帧重合率 **100%**（14/14 帧逐位一致，含 distance 排序一致）；
- 与 `IVFIndex.search`（块内各行桶取并集，超集语义）区分：`_ivf_strict_search` 按行严格取桶，
  对齐 faiss 单行 nprobe 语义（实测并集语义命中率 0.62 vs 严格语义 1.0）。

---

## 4. 应控制哪些变量

清晰度旋钮体系 = **四个相互协同的变量**：

| 变量 | 控制对象 | 当前状态 | 建议口径 |
|---|---|---|---|
| `nprobe`（检索桶数） | 近似检索的搜索广度：搜最近几个簇中心所在桶 | 从索引读（gan1.index = 1），`_ivf_strict_search` 支持参数但未暴露 | 未来暴露为参数（§7）；nprobe 越大越接近暴力、越"宽"，1 = 正版基线 |
| `retrieval_mode`（检索模式） | 主检索路径：IVF 近似 vs 全量暴力 | 已实现，默认 `"ivf"` | 切换即换主分布；默认保持正版对齐 |
| `brute_mix`（混合比例） | 主结果中掺入另一路检索特征的比例 | 已实现，默认 0.0 | 0 = 纯主检索；小比例 = 轻微"拉宽"近邻集合 |
| `index_rate`（检索强度） | 检索特征与 hubert 原始特征的融合比例（既有参数） | 已有（默认 0.75 场景） | 与 brute_mix 协同：先定近邻集合（mode+nprobe+mix），再定整体掺入强度 |

**协同关系**：
- `brute_mix` 增大会在**检索特征层**上把近邻集合从"簇内 8 近邻"拉向"全局 8 近邻"（反之亦然）；
  该偏移幅度受 `index_rate` 放大——`index_rate` 越大，`brute_mix` 造成的分布移动越明显。
- `nprobe` 增大与 `brute_mix` 增大方向相似（都引入更广的候选），但语义不同：
  nprobe 仍在 IVF 语义内（保持与 faiss 同构、可复现对齐），brute_mix 则刻意偏离正版基线换取细节。
- 建议标定时固定 `retrieval_mode`，先扫 `brute_mix ∈ {0, 0.1, 0.2, 0.5}`，再扫 `index_rate`，
  最后（若暴露）扫 `nprobe ∈ {1, 2, 4, 8}`。

---

## 5. 预期效果

1. **brute_mix 小比例可能提升清晰度/细节**：暴力检索引出的是全局 L2 更近的近邻
   （不受簇中心量化限制），候选更"贴" query；少量混入可为簇内近似结果补上
   全局近邻信息，预期在口齿/咬字细节上有可听改善——但这只是**假设**，需听感标定确认。
2. **过度混入会偏离训练分布**：G 是在正版 IVF 检索特征分布上训练的（B2 根因），
   `brute_mix` 越大、`index_rate` 越大，混合特征越偏离该分布 → 引入音染/不自然感
   （B2 对照3 已证明全量暴力特征与正版特征 maxdiff 2.23，显著差异）。
3. **存在"清晰度-自然度"折中带**：预期存在一个小的最优 `brute_mix` 区间
   （例如 0.1~0.3 量级，具体须实测），在该区间内细节增益大于分布偏移代价；
   超出后收益递减、副作用上升。**该区间必须通过 A/B 听感测试标定，不能仅凭指标推断**。
4. **确定性不受影响**：检索与混合全为确定性计算（FIXED_SEED 下逐次一致，B3 已证），
   调参只改变分布、不引入随机性，可重复标定。

---

## 6. 副作用与风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 暴力检索更慢 | 全量 L2：74606×768 距离计算/帧 vs 桶内（nprobe=1 时仅单簇，通常 <8 候选） | 仅 `mode="brute"` 或 `brute_mix>0` 时才计算暴力路径（pipeline.py:451 已按需短路）；WebUI 暴露时提示该模式耗时 |
| 输出确定性 | 两种模式均为确定性计算，**maxdiff=0**（同参数同输入逐次输出一致） | 无需额外处理；标定时可放心复现 |
| 分布偏移/音染 | 过度 `brute_mix` 或 `mode="brute"` 让特征偏离训练分布（B2 maxdiff 2.23 的证据链） | 默认 `mode="ivf"`、`brute_mix=0` 保持正版对齐；标定找最优区间 |
| 参数爆炸 | mode × mix × index_rate × nprobe 组合过多，难以听感遍历 | 建议固定 mode，先扫 mix，再扫 index_rate；nprobe 先不暴露 |
| 桶内候选不足 | nprobe=1 时小簇候选 <8，faiss 用 -1/inf 填充，重合率按 k 归一化被稀释（B2 已证，本次 query 85/99 帧落在 size=5 的小簇） | 这是正版语义，保持对齐即可；`brute_mix` 混入暴力恰可补偿小簇候选不足 |

---

## 7. 未来扩展

1. **nprobe 暴露**：`_ivf_strict_search` 已支持 `nprobe` 参数（默认取索引值），
   可经 `vc_single` → pipeline → WebUI 暴露，作为"近似检索广度"旋钮；
   需同步 faiss_reader 保留索引内 nprobe 值（gan1=1），并保证自定义 nprobe 时
   与 faiss 语义仍一致（逐行取桶，不退化到并集语义）。
2. **per-purpose 清晰度预设**：按使用场景提供预设（如"默认/清晰优先/自然优先"），
   每个预设 = `(retrieval_mode, brute_mix, index_rate, nprobe)` 元组，
   落点 WebUI 下拉框；预设值须由 A/B 听感测试产出，不拍脑袋。
3. **A/B 听感测试方案**：
   - 素材：B3 的 60-90s 切片（out_index0 / out_index75 / ref 已可复现）；
   - 变量：固定 `mode="ivf"`，扫 `brute_mix ∈ {0, 0.1, 0.2, 0.3, 0.5}`，`index_rate ∈ {0.5, 0.75}`；
   - 指标：mel 相关（参考 >0.8 门禁）+ flatness + 低能帧（B3 口径）+ 盲听打分；
   - 判定：清晰度主观分提升且 mel 相关不明显下降（<0.005 量级）的组合入选预设。
4. **候选集层面混合**（备选演进）：若特征层线性混合听感不佳，可改为
   "两路 top-k 候选集合并 → 统一 (1/d)² 加权"，与 index_rate 融合时序不变；
   需要重跑 B2 对照2 验证对齐。
5. **清晰度一键开关**：未来可在 WebUI 放"清晰度增强"开关 = 预设好的
   `brute_mix` 小比例 + `index_rate` 建议值，默认关（保持正版基线）。

---

## 8. 结论：与门禁（mel>0.8 等）的配合建议

1. **门禁是"不过度退化"的底线，不是"更好听"的判据**：B3 显示 index_rate=0.75
   的检索输出 mel 0.8240 仍过宽松门禁（>0.8），但听感就是糊——门禁只能挡大退化，
   挡不住"拉偏但仍在带内"的分布偏移。清晰度标定必须在门禁之上叠加听感判据。
2. **标定流程建议**：以 `mel>0.8`（或项目现行门禁）为**硬性过滤**，
   在过门禁的配置里再做 A/B 盲听选优；不达标配置直接淘汰，不进入预设。
3. **默认值策略**：出厂默认必须保持正版基线（`mode="ivf"`、`brute_mix=0`），
   保证与正版 RVC 输出可对照；清晰度参数作为**显式开启的增强**，避免默认值
   把分布偏移风险带给所有用户。
4. **回归保障**：每次调整检索相关代码后，复跑 B2 对照（严格桶 vs faiss blend
   maxdiff 3.6e-7、候选充足帧重合率 100%）与 B3 复现脚本，确保未破坏
   正版语义对齐；确定性（FIXED_SEED 逐次 maxdiff=0）作为回归附加项。
5. **落地状态**：`retrieval_mode` / `brute_mix` 已实现并贯通 vc_single → pipeline
   （见 §3.3）；nprobe 暴露与 per-purpose 预设属后续工作（§7），需要听感数据支撑后再定默认值。

---

### 附：关键事实索引（勿改动）

- B2 根因：_diag/faiss_diff.md（重合率 0.1364、maxdiff 2.23、IVFFlat nprobe=1）
- B3 复现：_diag/repro_muddy.md（mel 0.8353→0.8240、必然复现条件）
- B4 落地：runtime/pipeline.py `_ivf_strict_search` + `retrieval_mode`/`brute_mix`（验证 maxdiff 3.6e-7、重合率 100%）
- 参数落点：runtime/vc.py `vc_single`（425-426）→ pipeline.pipeline（508-509）→ `_vc_prepare`（408）
