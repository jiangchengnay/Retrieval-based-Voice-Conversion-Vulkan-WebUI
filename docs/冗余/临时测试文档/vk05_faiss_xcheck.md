# VK-05 真机 faiss 交叉验证报告（_measure/vk05_xcheck_faiss.py）

> 日期：2026-09-25 11:19 | 状态：**ALL PASS**（11/11）| 对照：faiss 1.15.1（仅验证，不接入推理链）

| 用例 | 断言 | 结果 |
|---|---|---|
| flat: 顶层 fourcc 'IxFl' + ntotal/d/metric 正确 + reconstruct maxdiff=0 | maxdiff=0 | ✅ PASS |
| flat: search top-8 scores 一致(1e-4) + inds 一致 | scores maxdiff=4.43e-05 | ✅ PASS |
| ivf: 顶层 'IwFl' + 内嵌 quantizer fourcc 'IxF2'（faiss 原生同位） | quantizer=b'IxF2' | ✅ PASS |
| ivf: ntotal/nlist/nprobe 正确 | ntotal=1000 nlist=16 nprobe=1 | ✅ PASS |
| ivf: reconstruct_n(重排序) 与分桶序多集等价（排序后逐位一致） | maxdiff(行排序后)=0 | ✅ PASS |
| ivf: faiss reconstruct_from_offset vs 文件原始字节逐位一致 | maxdiff worst=0 | ✅ PASS |
| ivf: search(nprobe=nlist) scores 与同数据 faiss 全量暴力一致(1e-4) | scores maxdiff=0 | ✅ PASS |
| idmap: 顶层 fourcc 'IxMp' + ntotal/d 正确 | ntotal=300 d=32 | ✅ PASS |
| idmap: faiss 读到 id_map 长度 == ntotal | len=300 | ✅ PASS |
| idmap: faiss.search 返回外部自定义 id（期望 100） | actual=100 | ✅ PASS |
| idmap: 文件大小与 faiss 自写 IDMap 完全一致 | ours=40890 faiss=40890 | ✅ PASS |

## 说明

- scores 逐位比较使用 1e-4 容差：faiss 检索核（SIMD）与本项目 numpy 求和序不同，位级有 ~1e-7 差异，属有据差异；
- IndexIVFFlat 在 NoMap（本写入器布局）下 faiss.reconstruct_n 返回**重排序**向量，故用多集等价断言（排序后逐位一致）；逐位存储序已由 faiss.reconstruct_from_offset vs 文件原始字节 maxdiff=0 另行验证；
- faiss 1.15.1 × numpy 2.4 下 IndexIDMap.reconstruct_n 原生崩溃（faiss 自写文件同样崩溃），IDMap 侧改用 search 验证 id_map 保留。
