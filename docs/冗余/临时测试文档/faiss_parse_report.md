# B1 报告：faiss 解析核对（_diag/faiss_parse_report.md）

> 日期：2026-09-22 | 状态：**解析正确（残差疑点排除）** | 只测不改
> 对象：assets/indices/gan1.index（正版 RVC 训练，IndexIVFFlat）
> 对照：faiss 1.15.1（正版库，本次为对照安装，未接入推理链）

## 结论（决定性）

**自研 runtime/faiss_reader.py 对 gan1.index 的解析与正版 faiss 完全一致**：
reader 逐字节解析出的 `vectors` vs `faiss.reconstruct_n(0, ntotal)`（权威原始向量）
按 id 对齐后 **maxdiff = 0.000000**（float32 逐位一致）；ids 集合 74606 条唯一、数量一致。

**关键澄清——"残差未加回簇中心"疑点排除**：
- 指令预设疑点：IVFFlat 倒排表 codes 存残差（x - centroid），搜索时需加回簇中心。
- 实测 gan1.index：倒排表 codes **即原始向量**（`by_residual=false` 特性），
  并非残差存储。因此 reader 直接拼接 codes 得到的 vectors 就是原始向量，
  **无需**加回中心（对照2 反证：强行加中心反而 maxdiff=4.12 对不上）。
- 结论：**faiss_reader 的 IVFFlat 解析路径数值正确**，口齿不清/糊的根因不在解析。

## 核对明细（逐字段）

| 字段 | faiss 权威 | 自研 reader | 一致 |
|---|---|---|---|
| magic/fourcc | IwFl (0x6c467749) | 同 | ✓ |
| index_type | IndexIVFFlat | 同 | ✓ |
| d | 768 | 768 | ✓ |
| ntotal | 74606 | 74606 | ✓ |
| nlist | 1912 | 1912 | ✓ |
| nprobe | 1 | 1 | ✓ |
| is_trained | True | True | ✓ |
| metric | L2 | L2 | ✓ |
| 原始向量 | reconstruct_n(0,74606) | reader._vectors | **maxdiff=0.000000** ✓ |
| ids | 0..74599（顺序） | 74606 唯一 | ✓ |
| 倒排表布局 | ilar/full | ilar/full | ✓ |
| code_size | 3072（=768×4） | 3072 | ✓ |
| quantizer | IndexFlatL2 1912 中心 | 解析时跳过（不读数据） | 解析无碍（见下） |

## 说明：quantizer（簇中心）未被 reader 保留

reader 解析 IVF 时 `collect_data=False` 跳过 quantizer 向量体——这是**有意设计**
（解析为 FeatureIndex 全量暴力检索，不需要中心）。但它同时意味着：
**reader 产物丢失了 IVF 结构（centroids + 每向量分桶）**，后续若要走与正版一致的
IVF 近似检索，需要 reader 保留这部分（B4 修复方向，见 _diag/faiss_diff.md）。

## 与检索糊的因果关系

解析正确 → 糊的根因不在"读错向量"，而在**检索语义不一致**（B2 实锤：
正版 IVF 近似 nprobe=1 vs 自研全量暴力，top-k 重合率仅 0.1364）。
详见 _diag/faiss_diff.md。

## 产物与脚本

- 脚本：_measure/diag_b1_gan1_parse.py（可复跑；faiss 1.15.1 需安装，仅对照用）
- 合成/单元验证：runtime/tests_faiss_reader.py（含模拟字节构造 + 真机对照分支）
