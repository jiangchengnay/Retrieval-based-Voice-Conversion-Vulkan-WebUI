# GC-C2 faiss_writer 真实性与兼容性复核报告

> 核查日期：自动生成 | 核查人：独立核查工程师（子代理） | 结论：**真实有效**
> 背景：用户质询 faiss 是否依赖原版、"昨晚真机交叉 11/11 是否可复现"。
> 红线遵守：运行时禁 import faiss（runtime/__init__.py:16）；原版 faiss 仅测试对照；未改源码、未 git commit、数据量 ≤ 几千条。

## 1. 自主性证据（import 清单）

| 文件 | import faiss | 实现方式 |
|---|---|---|
| `runtime/faiss_writer.py` | **零**（grep 无匹配） | 纯 `struct` + `numpy` 小端二进制写出 |
| `runtime/faiss_reader.py` | **零**（grep 无匹配） | 纯 `struct` + `numpy` memmap 解析 |
| `runtime/retrieval.py` | 零 | export_faiss 内部延迟导入 `runtime.faiss_writer`（自家模块） |
| `runtime/ivf_index.py` | 零（未发现） | 自家 IVF 实现 |
| 红线声明 | — | `runtime/__init__.py:16`："所有模块禁止 import torch / transformers / faiss / librosa" |

全 runtime 目录 grep `import faiss|from faiss` 仅 2 处，均不违反红线：
- `runtime/tests_faiss_reader.py:45` `import faiss` —— **测试对照**（docstring 明确"faiss 需安装，仅对照用"）；
- `runtime/pipeline.py:1227` `from runtime import faiss_reader` —— 导入**自家**纯 numpy 模块，非外部 faiss 库。

**结论：写器/读器零原版 faiss 依赖，自主性成立。**

## 2. 自读闭环实测（_measure/vk05_writer_test.py，可复跑）

`python -u _measure/vk05_writer_test.py`（numpy 2.4.6，数据 ≤1000×128）：

- **通过 47 / 47，全部 PASS，真实复现**（含 fourcc 字节、ntotal/dim/metric、
  vectors 逐位 maxdiff=0、ids 保留、检索 top-k 与源逐位一致、load_index 路由、
  IVF 分桶序/按 id 对齐/检索三路一致、metric 铁律 6 例、一致性校验 5 例、export 入口）。
- 独立最小复现（`_tmp/gc_c2_indep_check.py`，构造 100×16 数据）：
  写 → reader 读回 → 逐位比对 **maxdiff=0，roundtrip=True**，与官方脚本结果互证。

## 3. 真机 faiss 交叉实测（_measure/vk05_xcheck_faiss.py）

`python -u _measure/vk05_xcheck_faiss.py`（环境确有 faiss **1.15.1**）：

- **通过 11 / 11，全部 PASS，真实复现**：
  - flat：faiss.read_index 打开、ntotal=1000/d=128/metric=1、reconstruct maxdiff=0、search 与自家 reader 一致（scores maxdiff 4.4e-5，SIMD 求和序差异，1e-4 容差内）；
  - ivf：quantizer fourcc 'IxF2' 与 faiss 原生同位、reconstruct_n 多集等价（排序后逐位 0）、reconstruct_from_offset vs 文件原始字节 **逐位一致 worst=0**、search(nprobe=nlist) 与 faiss 全量暴力一致（maxdiff=0）；
  - idmap：'IxMp' + ntotal/d 正确、id_map 长度 300、search 返回外部自定义 id=100、**文件大小与 faiss 自写 IDMap 完全一致（40890 = 40890 字节）**。
- **faiss 用法核对：仅"对照验证"**——脚本用 faiss 读本项目产物做比对，并现场生成 faiss 自写参考文件对照；`faiss_writer.py` 本身零 faiss 引用，不构成被写器依赖。IDMap 侧不做 reconstruct（faiss 1.15.1 × numpy 2.4 原生崩溃，脚本已注明，属 faiss API 兼容问题），改用 search 验证。

## 4. export_faiss 入口用例

- `runtime/retrieval.py:250` `def export_faiss(path, out_path=None, *, metric="L2")` 存在：`load_index` 读入 → `faiss_writer.write_faiss_index` 写回。
- 官方用例（测试 8）：200×32 .npz → feat.index → load_index 读回 ntotal/dim/maxdiff=0 **PASS**。
- 独立用例：100×16 自建 .npz → `feat.index` → 自研 reader 读回 **maxdiff=0，ok=True**。

## 5. 健壮性抽查（独立构造小用例实测）

| 场景 | 预期 | 实测 |
|---|---|---|
| metric='IP'（参数/对象） | NotImplementedError，不落盘 | ✅ 抛 NotImplementedError，**文件不存在** |
| metric=0 / 3 / 'L1' | NotImplementedError | ✅ 6 例全拒（官方测试 6） |
| ids 长度 99 ≠ vectors 100 | ValueError | ✅ "ids 长度 99 != vectors 行数 100" |
| dim=32 ≠ 实际 16 | ValueError | ✅ "dim 参数 32 与 vectors 维度 16 不一致" |
| assignments 越界 / centroids 维度不符 / nlist 不一致 / nprobe<1 | ValueError | ✅ 官方测试 7 全拒，拒绝路径不落盘 |

## 6. 结论

**真实有效。** 证据链完整：
1. 自主性：写器/读器零 `import faiss`，纯 struct/numpy，红线声明一致；
2. 自读闭环 47/47 与真机交叉 11/11 **均可复现**（本次实测逐项 PASS），"昨晚 11/11"得到证实；
3. faiss 1.15.1 仅作对照验证（读产物、对比参考文件），从未进入写器/推理链依赖；
4. export 入口与健壮性（IP 拒写、一致性校验）均独立实测通过。

无虚假、无夸大。产物文件：`_measure/_vk05_out/`（8 个 .index + .npz）、
`_diag/vk05_faiss_writer.md`、`_diag/vk05_faiss_xcheck.md`（本次复跑已更新）。

## 附：复现命令

```
python _measure/vk05_writer_test.py     # 自读闭环 47/47
python _measure/vk05_xcheck_faiss.py    # 真机交叉 11/11（需 faiss，仅对照）
python _tmp/gc_c2_indep_check.py        # 独立最小复现（本核查新增）
```
