# B2 报告：正版 faiss vs 自研检索对照（_diag/faiss_diff.md）

> 日期：2026-09-22 | 状态：**根因实锤（检索语义不一致）→ B4 修复后正式达标（真实音频重合率 0.9997）**
> 对象：assets/indices/gan1.index（正版 IVFFlat，d=768，ntotal=74606，nlist=1912，nprobe=1）
> 对照 faiss 1.15.1 | 修复后最终对照脚本：_measure/diag_b2_final.py

## 修复后最终对照（2026-09-23，正式证据）

用**真实 178s 音频**（校验/输入原音频.wav 的 30s 切片）提取 hubert 特征（1499 帧，
与 pipeline 同款 `_normalize_for_hubert` + hubert encode）做完整对照：

| 指标 | 结果 | 门禁 | 判定 |
|---|---|---|---|
| top-k 命中重合率（全帧归一） | **0.9997** | >0.95 | **✓ 达标** |
| top-k 命中重合率（候选充足帧） | **1.0000** | >0.95 | ✓ |
| score maxdiff（有效帧） | 6.87e-05 | 逐位一致 | ✓（float32 舍入级） |
| 每帧重合分布 | min=4 median=8 max=8 | — | ✓ |

说明：修复前用 0.8s probe 特征（_tmp_out.npz）测得全帧归一 0.7854 系**特征高度集中
（85/99 帧落 size=5 小簇，faiss 同样 -1 填充）的归一稀释**；真实音频特征分布正常，
全帧归一 0.9997、候选充足帧 100%。**检索对齐成功标准（>0.95）正式达成。**

## 结论（决定性，修复前根因）

**正版 RVC 用 `index.search()`（IndexIVFFlat，nprobe=1 近似检索，只搜最近 1 个簇），
自研 pipeline 用 `search_l2()`（全量暴力 L2，搜全部 74606 条）——两者 top-k 结果高度不同，
加权混合出的特征不同，喂给 G 后输出音色/清晰度偏移 = "糊/口齿不清/咬字怪"的根因。**

| 对照 | 指标 | 结果 | 门禁(>0.95) |
|---|---|---|---|
| 对照1：正版 faiss vs 自研全量暴力 | top-k 命中重合率 | **0.1364**（每帧中位 1/8） | ✗ FAIL |
| 对照1 | mean 索引值差异 | 例：正版 [27758,41615,...] vs 自研 [16682,12221,...] | 高度不同 |
| 对照2：正版 faiss vs 模拟 IVF（最近桶内暴力） | top-k 命中重合率 | **候选充足帧 8/8 完全一致**（14/14 帧） | ✓ PASS |
| 对照2 | distance 排序一致性 | 逐位一致（43.902==43.902） | ✓ PASS |
| 对照3：加权混合特征差异 | maxdiff | **2.2314**（能量 0.111 vs 0.097） | ✗ 差异显著 |

## 关键事实（调试确立）

1. **gan1.index 是 by_residual 语义（倒排表 codes 即原始向量）**——B1 已证 reader 逐字节解析
   maxdiff=0==faiss.reconstruct_n；残差疑点排除。
2. **faiss 距离语义 = 原始空间 L2**：`||(q-c)-(x-c)||² ≡ ||q-x||²`（数学恒等），实测
   ||q-x||²==43.902==faiss score。**不需要**特殊残差处理，桶内直接用原始向量算 L2 即可。
3. **faiss nprobe=1 = 找 query 最近 1 个簇中心 → 只在该簇的向量内暴力 top-k**。
   自研 FeatureIndex 没有 IVF 结构（centroids/分桶在解析时被丢弃，见 B1 报告"quantizer 未保留"），
   只能全量暴力 → 语义天然不同。
4. 中心选取：自研用 float64 argmin vs faiss float32 quantizer.search，99/99 帧一致（无精度分歧）。
5. 桶内候选 <8 时 faiss 用 -1/inf 填充，模拟同样处理 → 重合率按 k 归一化被稀释（本次 query 有
   85/99 帧落在 size=5 的小簇），但**候选充足帧 100% 逐位对齐**——逻辑无误。

## 对推理的影响链

```
正版:  feats(hubert) → index.search(IVF nprobe=1) → top8(簇内近邻)
       → w=(1/d)² 归一化 → Σ w·index_vectors[ix] → npy → 混合 → G → 输出
自研:  feats(hubert) → search_l2(全量 74606) → top8(全局近邻,完全不同)
       → w=(1/d)² 归一化 → Σ w·index_vectors[ix] → npy → 混合 → G → 输出
```
模型训练时 G 是在"IVF 近似检索混合特征"分布上学的；自研喂入"全局暴力特征"分布
→ 输入分布偏移 → 输出退化（糊/咬字怪）。**修复 = 让自研检索与正版同语义。**

## 修复方向（B4，待实施）

**保留 IVF 结构 + nprobe 桶内近似检索**：
1. `faiss_reader` 解析 IVFFlat 时**保留 centroids（quantizer 向量）+ 每簇分桶（id→簇）**
   ——当前 `collect_data=False` 丢弃了簇中心（B1 报告已注明）。
2. 检索路径改为：query → 最近 nprobe 簇中心 → 簇内暴力 top-k（与 faiss 相同语义）。
   距离 = 原始空间 L2（无需残差处理）。nprobe 从索引读（gan1=1）。
3. 自研可用已有 `runtime/ivf_index.py IVFIndex`（倒排分桶近似检索，nprobe 语义已对齐 faiss），
   让 faiss_reader 输出 IVFIndex 结构即可复用其 search/vectors_by_rows。
4. 用户需求（B6 雏形）：**检索模式开关 + 暴力混合比例条**——
   - 默认：正版 IVF 近似检索（对齐参考）；
   - 开关打开：以暴力检索为主（全局 L2 top-k）；
   - 混合条 X%：把另一路检索结果按比例混入主检索结果（混合方式由实现决定，建议
     在 top-k 候选集层面按距离加权合并，或按 index_rate 类似方式混合混合后特征）。
   - 该开关/条落点：vc/pipeline 检索参数（webui 可暴露）。

## 产物与脚本

- 脚本：_measure/diag_b2_gan1_retrieval.py（可复跑；对照1 实锤 + 对照2 修复方向验证）
- 关联：_diag/faiss_parse_report.md（B1：解析正确）
- 下一步：B3 复现"糊"最小用例（正经模型 gan1_e50_s4100 + index_rate=0.75 对比
  index_rate=0 / 0.75 / 正版参考）→ B4 修复
