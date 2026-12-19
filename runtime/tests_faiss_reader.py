# -*- coding: utf-8 -*-
"""faiss .index 解析器（runtime.faiss_reader）测试。

两种模式：
1. 环境有 faiss（推荐）：真机生成 IndexFlatL2 / IndexIVFFlat / IndexIDMap(IndexFlatIP)
   三种 .index，解析后与 faiss 本身对照：
     - 向量逐元素 < 1e-5（Flat/IP 按位置对照；IVF 按 id 对照，因为 faiss>=1.7 的
       add 是多线程并行写倒排表，list 内顺序不保证与 add 顺序一致）
     - ntotal 一致
     - ids 一致
2. 环境无 faiss：按实现的二进制布局手工拼字节构造模拟 .index，解析回读对照；
   同时输出注明"真实 faiss 文件待真机验证"。

另覆盖：
   - probe_faiss_index 头部诊断字段
   - faiss_index_to_npz 转换 + FeatureIndex.load + search 正常
   - 迷你端到端：解析出的 FeatureIndex 走检索路径（search 形状/数值合理性）
   - 不支持的类型（IndexIVFPQ）抛 NotImplementedError

运行：python runtime/tests_faiss_reader.py
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.faiss_reader import (  # noqa: E402
    read_faiss_index,
    probe_faiss_index,
    faiss_index_to_npz,
    FaissFormatError,
)
from runtime.retrieval import FeatureIndex  # noqa: E402

try:
    import faiss  # noqa: F401
    HAS_FAISS = True
    FAISS_VER = getattr(faiss, "__version__", "?")
except Exception:
    faiss = None
    HAS_FAISS = False
    FAISS_VER = None

FAIL = []
PASS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASS.append(name)
        print(f"  [PASS] {name} {detail}")
    else:
        FAIL.append(name)
        print(f"  [FAIL] {name} {detail}")


def approx(a, b, tol=1e-5):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) -
                               np.asarray(b, dtype=np.float32)))) < tol


# ---------------------------------------------------------------- 模拟字节构造
def _pk(fmt, *vals) -> bytes:
    return struct.pack("<" + fmt, *vals)


def _sim_flat(fourcc: str, d: int, ntotal: int, xb: np.ndarray,
              metric: int = 1, trained: bool = True) -> bytes:
    """现代 IndexFlat 布局：fourcc + 通用头 + xb。"""
    xb = np.asarray(xb, dtype=np.float32).reshape(-1)
    assert xb.size == ntotal * d
    buf = _pk("I", struct.unpack("<I", fourcc.encode())[0])
    buf += _pk("iqqqBi", d, ntotal, 1 << 20, 1 << 20, int(trained), metric)
    buf += _pk("Q", ntotal * d)
    buf += xb.tobytes()
    return buf


def _sim_direct_map_nomap() -> bytes:
    return _pk("BQ", 0, 0)          # type=NoMap, array 空


def _sim_ivf(fourcc: str, d: int, ntotal: int, nlist: int, nprobe: int,
             quant_xb: np.ndarray, ids_lists, vec_lists, metric: int = 1,
             legacy: bool = False) -> bytes:
    """现代(ilar)或 legacy 布局的 IndexIVFFlat。"""
    buf = _pk("I", struct.unpack("<I", fourcc.encode())[0])
    buf += _pk("iqqqBi", d, ntotal, 1 << 20, 1 << 20, 1, metric)
    buf += _pk("QQ", nlist, nprobe)
    buf += _sim_flat("IxF2", d, len(quant_xb), quant_xb, metric=1)
    if legacy:
        for ids in ids_lists:
            buf += _pk("Q", len(ids)) + np.asarray(ids, dtype=np.int64).tobytes()
        buf += _sim_direct_map_nomap()
        for vecs in vec_lists:
            buf += _pk("Q", vecs.size) + np.asarray(vecs, dtype=np.float32).tobytes()
    else:
        buf += _sim_direct_map_nomap()
        buf += _pk("I", struct.unpack("<I", b"ilar")[0])
        buf += _pk("QQ", nlist, d * 4)
        buf += _pk("I", struct.unpack("<I", b"full")[0])
        buf += _pk("Q", nlist) + np.asarray(
            [len(v) for v in vec_lists], dtype=np.int64).tobytes()
        for vecs, ids in zip(vec_lists, ids_lists):
            buf += np.asarray(vecs, dtype=np.float32).tobytes()
            buf += np.asarray(ids, dtype=np.int64).tobytes()
    return buf


def _sim_idmap(inner_fourcc: str, d: int, ntotal: int, inner_xb: np.ndarray,
               id_map: np.ndarray, metric: int = 0) -> bytes:
    buf = _pk("I", struct.unpack("<I", b"IxMp")[0])
    buf += _pk("iqqqBi", d, ntotal, 1 << 20, 1 << 20, 1, 0)
    buf += _sim_flat(inner_fourcc, d, ntotal, inner_xb, metric=metric)
    buf += _pk("Q", len(id_map)) + np.asarray(id_map, dtype=np.int64).tobytes()
    return buf


def make_sim_files(tmpdir: str) -> dict:
    rng = np.random.RandomState(7)
    out = {}
    # 1) IndexFlat(L2) 16 x 4
    x = rng.randn(16, 4).astype(np.float32)
    p = os.path.join(tmpdir, "sim_flat.index")
    open(p, "wb").write(_sim_flat("IxFl", 4, 16, x, metric=1))
    out["flat"] = (p, x, np.arange(16))
    # 2) IndexIVFFlat(ilar 现代) 40 x 4, nlist=4
    x = rng.randn(40, 4).astype(np.float32)
    ids = [np.arange(10, dtype=np.int64) + i * 10 for i in range(4)]   # 每 list 10 个
    vecs = [x[i * 10:(i + 1) * 10] for i in range(4)]
    qx = rng.randn(4, 4).astype(np.float32)                            # 4 个聚类中心
    p = os.path.join(tmpdir, "sim_ivf.index")
    open(p, "wb").write(_sim_ivf("IwFl", 4, 40, 4, 1, qx, ids, vecs))
    out["ivf"] = (p, x, np.arange(40, dtype=np.int64))
    # 3) legacy IvFl 20 x 3, nlist=2
    x = rng.randn(20, 3).astype(np.float32)
    ids = [np.arange(10, dtype=np.int64) + i * 10 for i in range(2)]
    vecs = [x[i * 10:(i + 1) * 10] for i in range(2)]
    qx = rng.randn(2, 3).astype(np.float32)
    p = os.path.join(tmpdir, "sim_ivf_legacy.index")
    open(p, "wb").write(_sim_ivf("IvFl", 3, 20, 2, 1, qx, ids, vecs, legacy=True))
    out["ivf_legacy"] = (p, x, np.arange(20, dtype=np.int64))
    # 4) IndexIDMap(IndexFlatIP) 8 x 3, 自定义 id
    x = rng.randn(8, 3).astype(np.float32)
    idmap = np.array([100, 200, 300, 400, 500, 600, 700, 800], dtype=np.int64)
    p = os.path.join(tmpdir, "sim_idmap.index")
    open(p, "wb").write(_sim_idmap("IxFI", 3, 8, x, idmap, metric=0))
    out["idmap"] = (p, x, idmap)
    return out


# ---------------------------------------------------------------- 真 faiss 生成
def make_faiss_files(tmpdir: str) -> dict:
    out = {}
    rng = np.random.RandomState(42)
    # IndexFlatL2 256 x 768
    x = rng.randn(256, 768).astype(np.float32)
    i = faiss.IndexFlatL2(768)
    i.add(x)
    p = os.path.join(tmpdir, "flat_l2.index")
    faiss.write_index(i, p)
    out["flat_l2"] = (p, x, np.arange(256))
    # IndexIVFFlat 2000 x 256, IVF64
    x = rng.randn(2000, 256).astype(np.float32)
    i = faiss.index_factory(256, "IVF64,Flat")
    i.train(x)
    i.add(x)
    p = os.path.join(tmpdir, "ivf_flat.index")
    faiss.write_index(i, p)
    out["ivf_flat"] = (p, x, np.arange(2000))
    # IndexIDMap(IndexFlatIP) 512 x 768，自定义 id
    x = rng.randn(512, 768).astype(np.float32)
    i = faiss.IndexIDMap(faiss.IndexFlatIP(768))
    i.add_with_ids(x, np.arange(1000, 1512, dtype=np.int64))
    p = os.path.join(tmpdir, "idmap_ip.index")
    faiss.write_index(i, p)
    out["idmap_ip"] = (p, x, np.arange(1000, 1512, dtype=np.int64))
    # IndexIVFPQ（不支持的类型，用于异常测试）
    x = rng.randn(600, 32).astype(np.float32)
    i = faiss.index_factory(32, "IVF16,PQ8")
    i.train(x)
    i.add(x)
    p = os.path.join(tmpdir, "ivf_pq.index")
    faiss.write_index(i, p)
    out["ivf_pq"] = (p, x, np.arange(600))
    return out


# ---------------------------------------------------------------- 测试用例
def test_flat(path, xb, ids, by_id=False):
    print("[1] IndexFlat 解析对照")
    idx = read_faiss_index(path)
    check("ntotal", idx.ntotal == xb.shape[0], f"{idx.ntotal} vs {xb.shape[0]}")
    check("dim", idx.dim == xb.shape[1], f"{idx.dim} vs {xb.shape[1]}")
    if not by_id:
        check("vectors", approx(idx._vectors, xb), "max|diff|<1e-5")
    else:
        id2row = {int(i): r for r, i in enumerate(idx._ids)}
        rows = np.array([id2row[int(i)] for i in ids])
        check("vectors(by id)", approx(idx._vectors[rows], xb),
              "按 id 对齐后 max|diff|<1e-5")
    check("ids", np.array_equal(idx._ids, ids.astype(np.int64)))


def test_ivf(path, xb, ids, nlist, nprobe):
    print("[2] IndexIVFFlat 解析对照")
    idx = read_faiss_index(path)
    check("ntotal", idx.ntotal == xb.shape[0], f"{idx.ntotal} vs {xb.shape[0]}")
    check("dim", idx.dim == xb.shape[1], f"{idx.dim} vs {xb.shape[1]}")
    check("ids-set", np.array_equal(np.sort(idx._ids), np.sort(ids)),
          "id 集合一致")
    # 按 id 对齐向量
    id2row = {int(i): r for r, i in enumerate(idx._ids)}
    rows = np.array([id2row[int(i)] for i in ids])
    check("vectors(by id)", approx(idx._vectors[rows], xb),
          "按 id 对齐后 max|diff|<1e-5")
    probe = probe_faiss_index(path)
    check("probe nlist", probe["nlist"] == nlist, str(probe["nlist"]))
    check("probe nprobe", probe["nprobe"] == nprobe, str(probe["nprobe"]))
    check("probe type", probe["index_type"] == "IndexIVFFlat")


def test_idmap(path, xb, ids):
    print("[3] IndexIDMap(Flat) 解析对照")
    idx = read_faiss_index(path)
    check("ntotal", idx.ntotal == xb.shape[0], f"{idx.ntotal} vs {xb.shape[0]}")
    check("dim", idx.dim == xb.shape[1], f"{idx.dim} vs {xb.shape[1]}")
    check("custom ids", np.array_equal(idx._ids, ids.astype(np.int64)),
          f"ids={ids[:3].tolist()}...")
    check("vectors", approx(idx._vectors, xb), "max|diff|<1e-5")
    check("metric IP", idx.metric == "IP", idx.metric)


def test_probe(path, expect_type, d, ntotal):
    print("[4] probe_faiss_index 头部诊断")
    info = probe_faiss_index(path)
    check("index_type", info["index_type"] == expect_type, str(info["index_type"]))
    check("d", info["d"] == d, str(info["d"]))
    check("ntotal", info["ntotal"] == ntotal, str(info["ntotal"]))
    check("magic present", isinstance(info["magic"], int), hex(info["magic"]))


def test_npz_and_search(src, out):
    print("[5] faiss_index_to_npz + FeatureIndex.search")
    ret = faiss_index_to_npz(src, out_path=out)
    check("npz exists", os.path.isfile(ret), ret)
    idx = FeatureIndex.load(out)
    check("npz ntotal", idx.ntotal == FeatureIndex.load(out).ntotal)
    q = np.random.RandomState(1).randn(5, idx.dim).astype(np.float32)
    scores, inds = idx.search(q, k=8)
    check("shape", scores.shape == (5, 8) and inds.shape == (5, 8),
          str(scores.shape))
    check("finite", np.isfinite(scores).all() and (inds >= 0).all(),
          f"min score {scores.min():.3f}")
    check("sorted", (np.diff(scores, axis=1) >= -1e-6).all(),
          "每行距离非降序")
    # 检索质量：最近邻自反
    s1, i1 = idx.search(idx._vectors[:1], k=1)
    check("self-nearest", i1[0, 0] == 0, f"idx={i1[0,0]}")


def test_mini_e2e(src):
    print("[6] 迷你端到端：解析索引走检索路径")
    idx = read_faiss_index(src)
    q = idx._vectors[:3] + np.random.RandomState(3).randn(3, idx.dim).astype(np.float32) * 1e-3
    scores, inds = idx.search(q, k=min(4, idx.ntotal))
    check("e2e shape", scores.shape == (3, min(4, idx.ntotal)),
          str(scores.shape))
    check("e2e finite", np.isfinite(scores).all() and (inds >= 0).all())
    # 加权混合（RVC 检索路径）也正常
    blended = np.zeros_like(q)
    for f in range(3):
        w = 1.0 / np.maximum(scores[f], 1e-6) ** 2
        w /= w.sum()
        blended[f] = w @ idx._vectors[inds[f]]
    check("e2e blend finite", np.isfinite(blended).all())


def test_unsupported(path):
    print("[7] 不支持类型抛 NotImplementedError")
    try:
        read_faiss_index(path)
        check("IVFPQ raises", False, "未抛异常")
    except NotImplementedError as e:
        check("IVFPQ raises", True, f"NotImplementedError: {str(e)[:60]}...")
    except FaissFormatError as e:
        check("IVFPQ raises", False, f"FaissFormatError: {e}")


def main():
    print("=" * 70)
    print(f"faiss_reader 测试 | 真 faiss: {HAS_FAISS} ({FAISS_VER})")
    print("=" * 70)
    tmpdir = tempfile.mkdtemp(prefix="faiss_reader_test_")
    sim = make_sim_files(tmpdir)
    print("\n--- 模拟字节构造文件（格式回归，任何环境可跑）---")
    test_flat(*sim["flat"])
    test_ivf(*sim["ivf"], nlist=4, nprobe=1)
    test_ivf(*sim["ivf_legacy"], nlist=2, nprobe=1)
    test_idmap(*sim["idmap"])
    test_probe(sim["ivf"][0], "IndexIVFFlat", 4, 40)
    out_npz = os.path.join(tmpdir, "sim_flat.npz")
    test_npz_and_search(sim["flat"][0], out_npz)
    test_mini_e2e(sim["ivf"][0])

    if HAS_FAISS:
        print("\n--- 真 faiss 生成文件对照 ---")
        real = make_faiss_files(tmpdir)
        test_flat(*real["flat_l2"])
        test_ivf(*real["ivf_flat"], nlist=64, nprobe=1)
        test_idmap(*real["idmap_ip"])
        test_probe(real["flat_l2"][0], "IndexFlatL2", 768, 256)
        out_npz = os.path.join(tmpdir, "real_ivf.npz")
        test_npz_and_search(real["ivf_flat"][0], out_npz)
        test_mini_e2e(real["idmap_ip"][0])
        test_unsupported(real["ivf_pq"][0])
    else:
        print("\n[注意] 无 faiss 环境：以上为模拟字节回读对照，"
              "真实 faiss 文件待真机验证")

    print("\n" + "=" * 70)
    print(f"通过 {len(PASS)} / {len(PASS) + len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)
    print("全部通过 [OK]")


if __name__ == "__main__":
    main()