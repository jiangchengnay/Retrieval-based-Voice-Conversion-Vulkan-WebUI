# -*- coding: utf-8 -*-
"""tests_ivf：P2 倒排分桶检索（IVFIndex）自测。

运行：``python runtime/tests_ivf.py``（工作目录 projects/rvc-vulkan）

用例：
1. 小数据（2000×64 高斯混合）召回对照：IVFIndex(nlist=64, nprobe=4) 与
   FeatureIndex 暴力检索的 **top-k 命中率** >= 90%（IVF 是近似检索，
   允许少量召回损失）；nprobe=nlist 时两者结果 100% 一致（数学等价）。
2. 大数据（20 万×64 随机）：构建时间与批量查询时间打印；验证查询只扫
   nprobe/nlist 比例的桶（候选扫描数、查询暂存内存均远低于全量暴力，
   向量本身仍全量存储）。
3. pipeline 加权混合对照：IVFIndex.search + vectors_by_rows 取回向量后，
   (1/d)^2 加权结果与暴力索引的差距（L2 距离）打印。
4. save/load 往返：键齐全、桶重建、结果可复现、FeatureIndex 兼容读取。
5. 接口/边界：train 前 add 报错、nlist>N 自动收缩、空索引 search、
   vectors_by_rows 无效行号 → 零向量、to_flat 与暴力一致。
6. train_index 集成：mode="ivf"（默认）产出 .ivf.npz；mode="flat" 产出
   .npz；pipeline._resolve_index / _load_index_cached 按后缀分派两种索引。

全部通过打印 PASS，否则抛 AssertionError。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from runtime.ivf_index import IVFIndex
from runtime.retrieval import FeatureIndex, search_l2


# ---------------------------------------------------------------------------
# 公共构造
# ---------------------------------------------------------------------------

def _gauss_mixture(n_per_cluster: int, n_clusters: int, dim: int,
                   spread: float = 4.0, seed: int = 0) -> np.ndarray:
    """高斯混合数据 [n_per_cluster*n_clusters, dim]（可聚类、贴近真实特征分布）。"""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)) * spread
    parts = [rng.standard_normal((n_per_cluster, dim)) + c for c in centers]
    return np.concatenate(parts, axis=0).astype(np.float32)


def _weighted_blend(scores, inds, db):
    """RVC 检索加权混合（(1/d)^2 行归一）：pipeline.vc 检索段的 numpy 等价。"""
    valid = inds >= 0
    w = np.zeros_like(scores)
    w[valid] = 1.0 / np.maximum(scores[valid], 1e-6) ** 2
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    F, D = db.shape[1], db.shape[2]
    out = np.zeros((scores.shape[0], D), dtype=np.float32)
    for r in range(scores.shape[0]):
        if not valid[r].any():
            continue
        out[r] = w[r, valid[r]] @ db[r, valid[r]]
    return out


def _make_feature_dir(exp_dir: str, version: int = 2, n_files: int = 4,
                      frames: int = 300, dim: int = 8, seed: int = 5) -> None:
    """构造模拟 3_feature 目录（对齐 tests_mel_index 的辅助函数）。"""
    sub = "3_feature256" if version == 1 else "3_feature768"
    fdir = os.path.join(exp_dir, sub)
    os.makedirs(fdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n_files):
        a = (rng.standard_normal((frames, dim)) * 0.5).astype(np.float32)
        np.save(os.path.join(fdir, "feat_%d.npy" % i), a)


# ---------------------------------------------------------------------------
# 1. 小数据召回对照
# ---------------------------------------------------------------------------

def check_small_recall(tmp: str) -> None:
    """2000×64：nprobe=4 top-k 命中率 >=90%；nprobe=nlist 与暴力 100% 一致。"""
    print("\n=== 1. 小数据召回对照（2000×64，nlist=64）===")
    X = _gauss_mixture(125, 16, 64, spread=4.0, seed=11)   # 2000×64
    Q = X[:100].copy()

    ivf = IVFIndex(dim=64, nlist=64, nprobe=4)
    ivf.train(X, seed=1)
    ivf.add(X, ids=np.arange(len(X)))
    flat = FeatureIndex(dim=64)
    flat.add(X)

    s_i, ix_i = ivf.search(Q, k=8)
    s_f, ix_f = flat.search(Q, k=8)
    assert s_i.shape == (100, 8) and ix_i.shape == (100, 8)
    assert ix_i.dtype == np.int64 and ix_i.min() >= 0  # 无 -1（库内查询）
    hits = [len(set(ix_i[r]) & set(ix_f[r])) for r in range(len(Q))]
    rate = float(np.mean(hits)) / 8.0
    print("  nprobe=4 : top-k 命中率 = %.4f（min=%d/8, mean hits=%.2f）"
          % (rate, min(hits), float(np.mean(hits))))
    assert rate >= 0.90, "nprobe=4 命中率 %.4f < 0.90" % rate

    # nprobe 单调性（更多桶只增不减召回，仅信息性打印）
    ivf.nprobe = 8
    _, ix_8 = ivf.search(Q, k=8)
    rate8 = float(np.mean([len(set(ix_8[r]) & set(ix_f[r])) for r in range(len(Q))])) / 8.0
    print("  nprobe=8 : top-k 命中率 = %.4f" % rate8)
    assert rate8 >= rate

    # nprobe = nlist → 全库暴力，数学等价（走同一 search_l2）
    ivf.nprobe = 64
    s_full, ix_full = ivf.search(Q, k=8)
    assert np.array_equal(ix_full, ix_f), "nprobe=nlist 索引不一致"
    assert np.array_equal(s_full, s_f), "nprobe=nlist 分数不一致"
    print("  [PASS] nprobe=nlist 与暴力 100% 一致")

    # 单轮 nprobe 参数覆盖也支持
    s_ov, ix_ov = ivf.search(Q[:4], k=8, nprobe=4)
    assert s_ov.shape == (4, 8) and ix_ov.shape == (4, 8)


# ---------------------------------------------------------------------------
# 2. 大数据性能与查询内存
# ---------------------------------------------------------------------------

def check_large_perf(tmp: str) -> None:
    """20 万×64 随机：构建/查询耗时打印；查询只扫桶（远小于全量）。"""
    print("\n=== 2. 大数据性能（200000×64 随机，nlist=256, nprobe=1）===")
    rng = np.random.default_rng(3)
    N, D = 200000, 64
    X = rng.standard_normal((N, D)).astype(np.float32)
    del rng
    print("  数据: %s (%.1f MB f32)" % (X.shape, X.nbytes / 1e6))

    ivf = IVFIndex(dim=D, nlist=256, nprobe=1)
    t0 = time.perf_counter()
    ivf.train(X, seed=7)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    ivf.add(X, ids=np.arange(N))
    t_add = time.perf_counter() - t0
    print("  构建: train=%.2fs add=%.2fs 合计=%.2fs" % (t_train, t_add, t_train + t_add))

    Q = np.asarray(rng := np.random.default_rng(9).standard_normal((64, D)),
                   dtype=np.float32)
    # 预热（触发 BLAS/线程池初始化，避免首个计时含一次性开销）
    _ = search_l2(Q[:4], X, k=8)
    _ = ivf.search(Q[:4], k=8)
    t0 = time.perf_counter()
    s_i, ix_i = ivf.search(Q, k=8)
    dt_ivf = time.perf_counter() - t0
    t0 = time.perf_counter()
    s_f, ix_f = search_l2(Q, X, k=8)
    dt_flat = time.perf_counter() - t0
    print("  单次查询(64 条): ivf=%.4fs 全量暴力=%.4fs 加速≈%.1fx"
          % (dt_ivf, dt_flat, dt_flat / max(dt_ivf, 1e-9)))
    assert np.array_equal(ix_i.shape, ix_f.shape)
    # 随机数据的召回本就不高（无聚类结构），仅验证检索路径与有限性
    assert np.isfinite(s_i).all()

    # 查询只扫桶：每查询候选行数 ≈ nprobe * N/nlist，而非 N
    buckets = ivf.buckets
    mean_bucket = float(np.mean([b.size for b in buckets]))
    cand_per_q = 1 * mean_bucket          # nprobe=1 × 桶均规模
    print("  查询扫描: 桶均 %d 行 × nprobe=1 ≈ %d 行/查询（全量 %d 行，比例 %.4f）"
          % (int(mean_bucket), int(cand_per_q), N, cand_per_q / N))
    # 查询暂存内存：中心打分 [64, nlist] f32 vs 暴力分块 [64, 4096] f32
    ivf_scratch = 64 * ivf.nlist * 4
    flat_scratch = 64 * 4096 * 4
    print("  查询暂存: ivf≈%.2f KB/批 vs 暴力≈%.2f KB/批（向量本体均 %.1f MB 全存）"
          % (ivf_scratch / 1024, flat_scratch / 1024, X.nbytes / 1e6))
    assert cand_per_q < N
    assert ivf_scratch < flat_scratch
    assert dt_ivf < dt_flat, "ivf 查询不应慢于全量暴力（%.4f vs %.4f）" % (dt_ivf, dt_flat)
    print("  [PASS] 构建/查询正常，查询只扫桶（比例 %.4f），暂存内存低于暴力"
          % (cand_per_q / N))


# ---------------------------------------------------------------------------
# 3. pipeline 加权混合对照
# ---------------------------------------------------------------------------

def check_pipeline_blend(tmp: str) -> None:
    """IVFIndex.search+vectors_by_rows 加权混合 vs 暴力索引加权混合（L2 差打印）。"""
    print("\n=== 3. pipeline 加权混合对照（检索 → (1/d)^2 加权平均）===")
    X = _gauss_mixture(200, 16, 64, spread=4.0, seed=21)   # 3200×64, 保持聚簇
    rng = np.random.default_rng(31)
    Q = (rng.standard_normal((32, 64)) * 4.0).astype(np.float32)  # 同分布查询

    ivf = IVFIndex(dim=64, nlist=64, nprobe=4)   # 训练后 3200 条 → nlist 保留 64
    ivf.train(X, seed=2)
    ivf.add(X, ids=np.arange(len(X)))
    flat = FeatureIndex(dim=64)
    flat.add(X)

    # 暴力路径（pipeline 旧语义：search_l2 + index_vectors[ix]）
    s_f, ix_f = flat.search(Q, k=8)
    blend_f = _weighted_blend(s_f, ix_f, np.asarray([X[ix_f[r]] for r in range(len(Q))]))
    # IVF 路径（pipeline 新语义：index.search + index.vectors_by_rows(ix)）
    s_i, ix_i = ivf.search(Q, k=8)
    vecs = ivf.vectors_by_rows(ix_i)
    blend_i = _weighted_blend(s_i, ix_i, vecs)

    # vectors_by_rows 与 index_vectors[ix] 语义对照
    ref = np.zeros_like(vecs)
    valid = ix_f >= 0
    ref[valid] = X[ix_f[valid]]
    assert np.array_equal(ivf.vectors_by_rows(ix_f), ref)
    print("  vectors_by_rows(ix) == flat._vectors[ix]（有效位逐元素一致）")

    d = np.linalg.norm(blend_i - blend_f, axis=1)
    rel = d / np.maximum(np.linalg.norm(blend_f, axis=1), 1e-9)
    print("  加权混合结果: 逐行 L2 距离 mean=%.5f max=%.5f（相对 mean=%.4f）"
          % (float(d.mean()), float(d.max()), float(rel.mean())))
    assert np.isfinite(blend_i).all() and np.isfinite(blend_f).all()
    print("  [PASS] IVF 加权混合路径可用，与暴力差距打印如上（近似检索）")


# ---------------------------------------------------------------------------
# 4. save/load 往返
# ---------------------------------------------------------------------------

def check_save_load(tmp: str) -> None:
    """save → load：键齐全、属性保留、桶重建、检索结果可复现。"""
    print("\n=== 4. save/load 往返 ===")
    X = _gauss_mixture(125, 16, 64, spread=4.0, seed=41)
    Q = X[:16].copy()
    ivf = IVFIndex(dim=64, nlist=64, nprobe=4)
    ivf.train(X, seed=3)
    ivf.add(X, ids=np.arange(len(X)))
    ivf.nprobe = 2  # 验证 nprobe 也持久化

    path = os.path.join(tmp, "roundtrip.ivf.npz")
    ivf.save(path)
    with np.load(path, allow_pickle=False) as data:
        for key in ("centroids", "assignments", "vectors", "ids",
                    "dim", "metric", "nlist", "nprobe"):
            assert key in data, "缺少键 %s" % key
        assert data["assignments"].shape == (len(X),)
        assert data["centroids"].shape == (64, 64)

    loaded = IVFIndex.load(path)
    assert loaded.dim == 64 and loaded.nlist == 64 and loaded.nprobe == 2
    assert loaded.ntotal == len(X)
    assert np.array_equal(loaded._vectors, ivf._vectors)
    assert np.array_equal(loaded._ids, ivf._ids)
    assert np.array_equal(loaded.centroids, ivf.centroids)
    assert np.array_equal(loaded._assignments, ivf._assignments)
    assert len(loaded.buckets) == 64

    s_o, ix_o = ivf.search(Q, k=8)
    s_l, ix_l = loaded.search(Q, k=8)
    assert np.array_equal(s_l, s_o) and np.array_equal(ix_l, ix_o)

    # 向后兼容：FeatureIndex.load 也能把 .ivf.npz 当全量索引读（降级路径）
    fi = FeatureIndex.load(path)
    assert fi.ntotal == len(X)
    s_fi, ix_fi = fi.search(Q, k=8)
    assert np.array_equal(ix_fi, ix_f := search_l2(Q, X, k=8)[1])
    print("  [PASS] save/load 往返一致；FeatureIndex 兼容读取 .ivf.npz")


# ---------------------------------------------------------------------------
# 5. 接口/边界
# ---------------------------------------------------------------------------

def check_edges(tmp: str) -> None:
    """train 前 add、nlist 收缩、空索引、无效行号、to_flat。"""
    print("\n=== 5. 接口/边界 ===")
    rng = np.random.default_rng(51)
    X = rng.standard_normal((50, 8)).astype(np.float32)

    # train 前 add 报清晰错误
    ivf = IVFIndex(dim=8, nlist=16, nprobe=1)
    try:
        ivf.add(X)
        raise AssertionError("未训练即 add 未报错")
    except RuntimeError as e:
        print("  train 前 add 报错 OK: %s" % str(e)[:40])

    # nlist > N 自动收缩到 N
    ivf.train(X, seed=1)          # train 内部 nlist=16 -> min(16,50)=16
    assert ivf.nlist == 16
    ivf_big = IVFIndex(dim=8, nlist=1024, nprobe=1)
    ivf_big.train(X, seed=1)
    assert ivf_big.nlist == 50, "nlist 应收缩到样本数 50，实际 %d" % ivf_big.nlist
    ivf_big.add(X, ids=np.arange(50))
    s, ix = ivf_big.search(X[:6], k=8)
    assert ix.shape == (6, 8) and s.shape == (6, 8)

    # 空索引 search（未 add 任何向量）
    ivf0 = IVFIndex(dim=8, nlist=8, nprobe=1)
    ivf0.set_centroids(np.zeros((8, 8), dtype=np.float32))
    s0, ix0 = ivf0.search(X[:4], k=8)
    assert s0.shape == (4, 0) and ix0.shape == (4, 0)

    # 桶内候选不足 k 时 -1/inf 填充（构造少量数据、k 增大）
    ivf_small = IVFIndex(dim=8, nlist=4, nprobe=1)
    ivf_small.train(X[:10], seed=1)
    ivf_small.add(X[:10], ids=np.arange(10))
    s_s, ix_s = ivf_small.search(X[:2], k=8)
    assert ix_s.shape == (2, 8) and s_s.shape == (2, 8)
    for r in range(2):  # 有限分数数 == 有效行号数（不足位 -1/inf 填充一致）
        n_fin = int(np.isfinite(s_s[r]).sum())
        n_val = int((ix_s[r] >= 0).sum())
        assert n_fin == n_val and n_val <= 8, (n_fin, n_val)
        if n_val:
            assert np.all(np.isfinite(s_s[r, ix_s[r] >= 0]))

    # vectors_by_rows：无效行号 → 零向量，形状保持
    ivf_small.nprobe = 4  # 全桶
    vecs = ivf_small.vectors_by_rows(np.array([[0, -1, 999], [3, 1, 2]]))
    assert vecs.shape == (2, 3, 8)
    assert vecs[0, 0].sum() == 0 or np.allclose(vecs[0, 0], X[0])
    assert float(vecs[0, 1].sum()) == 0.0 and float(vecs[0, 2].sum()) == 0.0
    assert np.allclose(vecs[1, 0], X[3]) and np.allclose(vecs[1, 2], X[2])

    # to_flat：转回时与同数据暴力索引一致
    flat_a = ivf_small.to_flat()
    flat_b = FeatureIndex(dim=8)
    flat_b.add(X[:10])
    s_a, ix_a = flat_a.search(X[:4], k=8)
    s_b, ix_b = flat_b.search(X[:4], k=8)
    assert np.array_equal(ix_a, ix_b) and np.array_equal(s_a, s_b)
    print("  [PASS] 边界行为全部符合预期")


# ---------------------------------------------------------------------------
# 6. train_index 集成 + pipeline 分发
# ---------------------------------------------------------------------------

def check_train_index_and_pipeline(tmp: str) -> None:
    """train_index(mode=ivf/flat/默认) 输出后缀；pipeline 按后缀分派。"""
    print("\n=== 6. train_index 集成 + pipeline 索引分派 ===")
    from runtime.pipeline import Pipeline, _load_index_cached
    from runtime.train.train_index import train_index

    exp = os.path.join(tmp, "exp_ivf")
    _make_feature_dir(exp, version=2, n_files=4, frames=300, dim=8)  # 1200 条
    out_root = os.path.join(tmp, "out_ivf")

    p_ivf = train_index(exp, version=2, n_cpu=1, mode="ivf",
                        outside_root=out_root, seed=42)
    print("  mode=ivf  -> %s" % os.path.basename(p_ivf))
    assert p_ivf.endswith(".ivf.npz"), p_ivf
    ivf = IVFIndex.load(p_ivf)
    assert ivf.ntotal == 1200
    s, ix = ivf.search(_gauss_mixture(2, 1, 8, seed=7), k=8)
    assert ix.shape == (2, 8) and np.isfinite(s).all()

    p_flat = train_index(exp, version=2, n_cpu=1, mode="flat",
                         outside_root=out_root, seed=42)
    print("  mode=flat -> %s" % os.path.basename(p_flat))
    assert p_flat.endswith(".npz") and not p_flat.endswith(".ivf.npz")
    assert FeatureIndex.load(p_flat).ntotal == 1200

    p_def = train_index(exp, version=2, n_cpu=1, outside_root=out_root, seed=42)
    assert p_def.endswith(".ivf.npz"), "默认 mode 应为 ivf: %s" % p_def

    outs = sorted(n for n in os.listdir(out_root) if n.endswith(".npz"))
    assert any(n.endswith(".ivf.npz") for n in outs)
    assert any(n.endswith(".npz") and not n.endswith(".ivf.npz") for n in outs)

    # pipeline._resolve_index：IVF → (index, None)；FeatureIndex → (index, 矩阵)
    index, vecs = Pipeline._resolve_index(p_ivf, 0.75)
    assert isinstance(index, IVFIndex) and vecs is None
    index2, vecs2 = Pipeline._resolve_index(p_flat, 0.75)
    assert isinstance(index2, FeatureIndex) and vecs2 is not None
    assert vecs2.shape == (1200, 8)
    assert Pipeline._resolve_index(p_ivf, 0.0) == (None, None)
    index3, vecs3 = Pipeline._resolve_index(ivf, 0.75)
    assert index3 is ivf and vecs3 is None

    # 懒加载缓存按后缀分派
    assert isinstance(_load_index_cached(p_ivf), IVFIndex)
    assert isinstance(_load_index_cached(p_flat), FeatureIndex)
    print("  [PASS] train_index 集成 + pipeline 分派正常")


def main() -> None:
    print("=== runtime/tests_ivf.py（P2 倒排分桶检索）===")
    tmp = tempfile.mkdtemp(prefix="rvcivf_", dir=_ROOT)
    try:
        check_small_recall(tmp)
        check_large_perf(tmp)
        check_pipeline_blend(tmp)
        check_save_load(tmp)
        check_edges(tmp)
        check_train_index_and_pipeline(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nPASS")


if __name__ == "__main__":
    main()