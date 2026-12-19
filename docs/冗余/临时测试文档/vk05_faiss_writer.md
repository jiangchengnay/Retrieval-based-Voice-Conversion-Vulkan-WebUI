# VK-05 faiss 导出写入器验证报告（_measure/vk05_writer_test.py）

> 日期：2026-09-25 11:19 | 状态：**ALL PASS**（47/47）| 零外部 faiss 依赖
> 验证方式：写 `runtime/faiss_writer.py` → 本项目 `faiss_reader` 读回 → 逐位比对（自读自验闭环）。

## 1. 支持格式与二进制布局（与 reader 字节级对称，小端）

| 类型 | fourcc | 布局 | 输入形态 |
|---|---|---|---|
| IndexFlatL2 | `IxFl` | 通用头(d/ntotal/dummy×2/trained/metric=1) + u64 元素数 + float32[ntotal×d]（C 行序） | FeatureIndex / 裸 ndarray |
| IndexIVFFlat | `IwFl` | 通用头 + u64 nlist/nprobe + 内嵌 IndexFlat（ntotal=nlist 的中心矩阵）+ direct_map(NoMap) + `ilar`(nlist, code_size=d×4) + `full` sizes + 逐 list float32 codes/int64 ids | IVFIndex / dict |
| IndexIDMap | `IxMp` | 外层通用头 + 内嵌底层 index + u64 n + int64[n] id_map （Flat 自定义 ids 自动包裹保留） | Flat 输入带自定义 ids / 显式 id_map |

## 2. 度量铁律（P-RET-001 / P-RET-002 写侧闭环）

- 仅接受 **L2（faiss metric_type=1）**；
- 输入 IP（metric=0，含 FeatureIndex/IVFIndex metric='IP'）或其它度量（>1，如 L1≈2）→ **显式 NotImplementedError**，绝不静默写成 L2；
- 校验顺序：度量检查先于一切数据检查，拒绝路径不落盘任何文件。

## 3. 写前一致性校验（P-RET-006 精神）

- vectors 必须 [N,D] 二维、1<=d<2^31；ids 长度 == N；
- IVF：centroids [nlist,D] 且维度 == D；assignments 长度 == N 且值域 [0, nlist)（P-RET-005 精神）；nlist 与 centroids 行数一致；nprobe>=1；
- 不一致数据写前抛 ValueError（不产生坏文件）。

## 4. 读写对称性验证（round-trip）

| 用例 | 断言 | 结果 |
|---|---|---|
| fourcc 字节 == 'IxFl' | b'IxFl' | ✅ PASS |
| ntotal=1000 | 1000 | ✅ PASS |
| dim=128 | 128 | ✅ PASS |
| metric 保留 L2 | L2 | ✅ PASS |
| vectors 逐位一致 maxdiff=0 | maxdiff=0 | ✅ PASS |
| ids == arange(1000) |  | ✅ PASS |
| probe: IndexFlat | IndexFlat | ✅ PASS |
| 检索 top-k 与源逐位一致 | scores/inds 均相等 | ✅ PASS |
| fourcc 字节 == 'IxFl' |  | ✅ PASS |
| ntotal=500 / dim=64 | ntotal=500 dim=64 | ✅ PASS |
| vectors 逐位一致 maxdiff=0 | maxdiff=0 | ✅ PASS |
| fourcc 字节 == 'IxMp' |  | ✅ PASS |
| 读回 ids 全保留 | ids[:4]=[100, 107, 114, 121] | ✅ PASS |
| 读回 vectors 逐位一致 maxdiff=0 | maxdiff=0 | ✅ PASS |
| probe: IndexIDMap | IndexIDMap | ✅ PASS |
| 显式 id_map 读回一致 |  | ✅ PASS |
| fourcc 字节 == 'IwFl' |  | ✅ PASS |
| load_index 路由为 IVFIndex |  | ✅ PASS |
| ntotal=1000 / dim=128 | ntotal=1000 dim=128 | ✅ PASS |
| nlist=16 / nprobe=1 | nlist=16 nprobe=1 | ✅ PASS |
| 读回(分桶序) maxdiff=0 | maxdiff=0 | ✅ PASS |
| 读回 ids == 分桶序 ids |  | ✅ PASS |
| 按 id 对齐源索引 maxdiff=0 | maxdiff=0 | ✅ PASS |
| probe: IndexIVFFlat / nlist / nprobe | {'magic': 1816557385, 'index_type': 'IndexIVFFlat', 'd': 128, 'ntotal': 1000, 'nlist': 16, 'nprobe': 1, 'is_trained': True, 'metric': 'L2'} | ✅ PASS |
| 检索 scores 逐位一致（vs 源 / vs 全量暴力） | rb==src: True; rb==brute: True | ✅ PASS |
| fourcc 字节 == 'IwFl' |  | ✅ PASS |
| ntotal=400 / nlist=8 | ntotal=400 nlist=8 | ✅ PASS |
| 读回(分桶序) maxdiff=0 | maxdiff=0 | ✅ PASS |
| 读回 ids == 分桶序 ids |  | ✅ PASS |
| id 集合一致 |  | ✅ PASS |
| 自动分桶 round-trip ntotal/nlist | ntotal=400 nlist=8 | ✅ PASS |
| 拒绝 FeatureIndex(metric='IP') 对象 | faiss_writer 仅支持写出 L2 度量索引（faiss metric_type=1，IP=0  | ✅ PASS |
| 拒绝 IVFIndex(metric='IP') 对象 | faiss_writer 仅支持写出 L2 度量索引（faiss metric_type=1，IP=0  | ✅ PASS |
| 拒绝 metric 参数='IP' | faiss_writer 仅支持写出 L2 度量索引（faiss metric_type=1，IP=0  | ✅ PASS |
| 拒绝 metric 参数=0 | faiss_writer 仅支持写出 L2 度量索引（faiss metric_type=1，IP=0  | ✅ PASS |
| 拒绝 metric 参数=3(L1) | faiss_writer 仅支持写出 L2 度量索引（faiss metric_type=1，IP=0  | ✅ PASS |
| 拒绝 metric 参数='L1' | faiss_writer 仅支持写出 L2 度量索引（faiss metric_type=1，IP=0  | ✅ PASS |
| 拒绝路径未产生文件 |  | ✅ PASS |
| 拒绝 ids 长度 != vectors 行数 | ValueError: ids 长度 49 != vectors 行数 50（P-RET-006 一致性校验） | ✅ PASS |
| 拒绝 assignments 越界(>= nlist) | ValueError: assignments 越界：值域 [0, 4]，须落在 [0, nlist=4) | ✅ PASS |
| 拒绝 centroids 维度 != vectors 维度 | ValueError: centroids 维度 11 != vectors 维度 10（nlist 不一致） | ✅ PASS |
| 拒绝 nlist 与 centroids 行数不一致 | ValueError: nlist 5 与 centroids 行数 4 不一致 | ✅ PASS |
| 拒绝 nprobe < 1 | ValueError: nprobe 必须 >= 1，实际 0 | ✅ PASS |
| 拒绝路径未产生文件 |  | ✅ PASS |
| 导出路径默认 .index | E:\valkyr-api-python\projects\rvc-vulkan\_measure\_vk05_out\feat.index | ✅ PASS |
| 读回 ntotal=200 / dim=32 | ntotal=200 dim=32 | ✅ PASS |
| 读回 vectors maxdiff=0 | maxdiff=0 | ✅ PASS |

## 5. 产物文件（_measure/_vk05_out/）

- `flat.index`（512045 字节）
- `flat_bare.index`（128045 字节）
- `flat_custom_ids.index`（40890 字节）
- `flat_explicit_idmap.index`（40890 字节）
- `ivf.index`（528459 字节）
- `ivf_dict.index`（55627 字节）
- `ivf_autoassign.index`（55627 字节）
- `feat.index`（25645 字节）

## 6. 复跑方式

    python _measure/vk05_writer_test.py

## 7. 真机 faiss 交叉验证（加分项，可选）

环境有 faiss 时运行 `python _measure/vk05_xcheck_faiss.py`：
用 faiss 1.15.1 直接读本脚本产物，验证 flat reconstruct maxdiff=0、IVF 与 faiss 自写文件结构同位（含 quantizer fourcc 'IxF2'）、offset 重建逐位一致、IDMap search 返回外部自定义 id。结果见 `_diag/vk05_faiss_xcheck.md`。
