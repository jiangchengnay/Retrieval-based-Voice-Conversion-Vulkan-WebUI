# -*- coding: utf-8 -*-
"""特征检索层：纯 numpy 实现 faiss(IndexIVFFlat/IndexFlatIP) 的替代。

RVC 原实现（infer/vc/pipeline.py）：
    index = faiss.read_index(file_index)
    index_vectors = index.reconstruct_n(0, index.ntotal)
    score, ix = index.search(npy, k=8)
    w = (1/score)**2; w /= w.sum(axis=1, keepdims=True)
    npy = np.sum(index_vectors[ix] * w[..., None], axis=1)

本模块提供等价行为：
- 自建索引存为 .npz（vectors + ids），零第三方依赖；
- search 用分块矩阵乘法计算 L2 距离，避免一次性 O(N*D) 内存峰值；
- k=8、(1/d)^2 权重与 RVC 完全一致。

用法：
    idx = FeatureIndex(dim=768)
    idx.add(vectors)              # vectors: [N, D]
    idx.save("added_my_v2.npz")
    idx2 = FeatureIndex.load("added_my_v2.npz")
    scores, inds = idx2.search(query, k=8)   # query: [F, D]
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

__all__ = ["FeatureIndex", "search_l2", "search_l2_with_pitch_penalty",
           "search_l2_with_conditional_whiten", "search_l2_residual",
           "search_l2_with_source_limit", "search_l2_combined",
           "weighted_blend", "load_faiss_index", "load_index", "export_faiss"]


def search_l2(query: np.ndarray, db: np.ndarray, k: int = 8,
              chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """暴力 L2 最近邻。

    Args:
        query: [F, D] float32
        db:    [N, D] float32
        k:     返回近邻数
        chunk: 分块大小，控制内存峰值（分块矩阵乘法，每块 O(F*chunk)）

    Returns:
        (scores [F, k] float32, indices [F, k] int64)
        距离从小到大排列；N < k 时不足位用 -1 填充、距离用 inf 填充。
    """
    query = np.asarray(query, dtype=np.float32)
    db = np.asarray(db, dtype=np.float32)
    F, D = query.shape
    N = db.shape[0]
    k = min(k, N)
    # ||q-d||^2 = ||q||^2 + ||d||^2 - 2 q·d
    q2 = np.einsum("fd,fd->f", query, query)          # [F]
    d2 = np.einsum("nd,nd->n", db, db)                # [N]
    scores = np.full((F, k), np.inf, dtype=np.float32)
    inds = np.full((F, k), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        dist = q2[:, None] + d2[None, start:end] - 2.0 * (query @ db[start:end].T)
        np.maximum(dist, 0.0, out=dist)               # 数值修剪
        # 取当前块内 top-k
        blk_k = min(k, end - start)
        blk_idx = np.argpartition(dist, blk_k - 1, axis=1)[:, :blk_k]
        blk_scores = np.take_along_axis(dist, blk_idx, axis=1)
        order = np.argsort(blk_scores, axis=1)
        blk_idx = np.take_along_axis(blk_idx, order, axis=1)
        blk_scores = np.take_along_axis(blk_scores, order, axis=1)
        blk_inds = blk_idx + start
        # 合并进全局 top-k
        merged = np.concatenate([scores, blk_scores], axis=1)
        merged_idx = np.concatenate([inds, blk_inds], axis=1)
        keep = np.argpartition(merged, k - 1, axis=1)[:, :k]
        # 对每行按 merged 值排序
        row = np.arange(F)[:, None]
        vals = merged[row, keep]
        ord2 = np.argsort(vals, axis=1)
        keep = keep[row, ord2]
        scores = merged[row, keep]
        inds = merged_idx[row, keep]
    return scores, inds


def search_l2_with_pitch_penalty(
        query: np.ndarray, db: np.ndarray,
        query_pitch: np.ndarray, db_pitch: np.ndarray,
        k: int = 8, lam: float = 1.0,
        silence_threshold: float = 50.0,
        silence_penalty_semi: float = 12.0,
        chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """暴力 L2 + 音高惩罚最近邻（score = ||q-d||^2 + λ·Δpitch）。

    在 :func:`search_l2` 的 768 维 L2 距离平方之上叠加音高项（单位：
    半音 × λ），用于抑制"八度错配"（L2 近但音高差一个八度）：

    - query 清音（f0 < ``silence_threshold``）→ 音高项 = 0（不约束）；
    - 候选清音、query 有音高 → 固定惩罚 ``lam * silence_penalty_semi``；
    - 双方都有音高 → ``lam * |12 * log2(cand_hz / query_hz)|``。

    性能：按 ``chunk`` 分块算距离 + 惩罚，每块只保留 top-k，内存
    O(F*chunk)，不做全量 [F, N] 矩阵。

    Args:
        query: [F, D] float32 特征。
        db:    [N, D] float32 特征。
        query_pitch: [F] float32 每帧 f0（Hz），清音为 0 或低于阈值。
        db_pitch:    [N] float32 每帧 f0（Hz）。
        k: 返回近邻数。
        lam: 音高项权重 λ（0 = 退化为纯 L2）。
        silence_threshold: 清音判定阈值（Hz）。
        silence_penalty_semi: 候选清音的固定惩罚（半音数），默认 12。
        chunk: 分块大小，控制内存峰值。

    Returns:
        (scores [F, k] float32, indices [F, k] int64)，升序排列；N < k 时
        不足位用 inf / -1 填充。注意分数含音高惩罚，不能再直接当作纯 L2
        距离用于 (1/score)^2 加权（该加权语义仅对纯 L2 成立）。
    """
    query = np.asarray(query, dtype=np.float32)
    db = np.asarray(db, dtype=np.float32)
    qp = np.asarray(query_pitch, dtype=np.float32).reshape(-1)
    dp = np.asarray(db_pitch, dtype=np.float32).reshape(-1)
    F, D = query.shape
    N = db.shape[0]
    if qp.shape[0] != F:
        raise ValueError("query_pitch 长度 %d 与 query 帧数 %d 不一致" % (qp.shape[0], F))
    if dp.shape[0] != N:
        raise ValueError("db_pitch 长度 %d 与 db 行数 %d 不一致" % (dp.shape[0], N))
    k = min(k, N)
    # ||q-d||^2 = ||q||^2 + ||d||^2 - 2 q·d
    q2 = np.einsum("fd,fd->f", query, query)
    d2 = np.einsum("nd,nd->n", db, db)
    # 音高预计算：清音位置不参与 log2（避免 log(0)）
    thr = float(silence_threshold)
    q_voiced = qp >= thr
    d_voiced = dp >= thr
    q_log = np.zeros(F, dtype=np.float32)
    q_log[q_voiced] = np.log2(qp[q_voiced])
    d_log = np.zeros(N, dtype=np.float32)
    d_log[d_voiced] = np.log2(dp[d_voiced])
    pen_sil = np.float32(lam * float(silence_penalty_semi))
    lam_f = np.float32(lam)

    scores = np.full((F, k), np.inf, dtype=np.float32)
    inds = np.full((F, k), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        dist = q2[:, None] + d2[None, start:end] - 2.0 * (query @ db[start:end].T)
        np.maximum(dist, 0.0, out=dist)
        # 音高惩罚：both voiced → λ|Δsemi|；q voiced & d silent → 固定惩罚；
        # q silent → 0。
        both = q_voiced[:, None] & d_voiced[None, start:end]
        delta = 12.0 * (d_log[None, start:end] - q_log[:, None])
        pen = np.where(both, lam_f * np.abs(delta), pen_sil).astype(np.float32, copy=False)
        pen[~q_voiced] = 0.0
        dist += pen
        # 取当前块内 top-k
        blk_k = min(k, end - start)
        blk_idx = np.argpartition(dist, blk_k - 1, axis=1)[:, :blk_k]
        blk_scores = np.take_along_axis(dist, blk_idx, axis=1)
        order = np.argsort(blk_scores, axis=1)
        blk_idx = np.take_along_axis(blk_idx, order, axis=1)
        blk_scores = np.take_along_axis(blk_scores, order, axis=1)
        blk_inds = blk_idx + start
        # 合并进全局 top-k
        merged = np.concatenate([scores, blk_scores], axis=1)
        merged_idx = np.concatenate([inds, blk_inds], axis=1)
        keep = np.argpartition(merged, k - 1, axis=1)[:, :k]
        row = np.arange(F)[:, None]
        vals = merged[row, keep]
        ord2 = np.argsort(vals, axis=1)
        keep = keep[row, ord2]
        scores = merged[row, keep]
        inds = merged_idx[row, keep]
    return scores, inds


def _pitch_to_semitone(pitch: np.ndarray, ref_hz: float = 16.35) -> np.ndarray:
    """f0(Hz) → 半音 12*log2(f0/ref_hz)；非正/非有限值记为 nan（清音）。"""
    p = np.asarray(pitch, dtype=np.float64).reshape(-1)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    v = np.isfinite(p) & (p > 0.0)
    out[v] = 12.0 * np.log2(p[v] / float(ref_hz))
    return out


def _conditional_segment_edges(semi_db: np.ndarray, n_segments: int) -> np.ndarray:
    """等样本量分位边界（内部边界 n_segments-1 条，升序去重）。"""
    valid = semi_db[np.isfinite(semi_db)]
    if valid.size == 0 or int(n_segments) < 2:
        return np.zeros(0, dtype=np.float64)
    qs = np.linspace(0.0, 100.0, int(n_segments) + 1)[1:-1]
    return np.unique(np.quantile(valid, qs / 100.0))


def _segment_stats(db: np.ndarray, idx: np.ndarray, eps: float,
                   chunk: int) -> Tuple[np.ndarray, np.ndarray]:
    """分块累计某段 db 帧的 768 维均值与对角方差（避免 N*D 大临时数组）。"""
    D = db.shape[1]
    n = float(len(idx))
    s = np.zeros(D, dtype=np.float64)
    for st in range(0, len(idx), chunk):
        s += db[idx[st:st + chunk]].astype(np.float64).sum(axis=0)
    mu = s / n
    ss = np.zeros(D, dtype=np.float64)
    for st in range(0, len(idx), chunk):
        diff = db[idx[st:st + chunk]].astype(np.float64) - mu
        ss += np.einsum("nd,nd->d", diff, diff)
    var = np.maximum(ss / n, float(eps))
    return mu.astype(np.float32), var.astype(np.float32)


def search_l2_with_conditional_whiten(
        query: np.ndarray, db: np.ndarray,
        query_pitch: np.ndarray, db_pitch: np.ndarray,
        k: int = 8, n_segments: int = 6, min_samples: int = 1000,
        eps: float = 1e-6, chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """按音高分段的条件（对角）白化 L2 最近邻。

    动机（见 _diag/pitch_feature_nonlinear.md 与 pitch_pca.md）：音高→特征是
    平滑非线性曲线，音高信息弥散在全部 768 维（无"音高主成分"），故不宜在
    少数 PC 上白化；但特征方差随音高整体漂移，因此按音高分段、段内估计
    对角统计量（mu_s / var_s）做条件白化是可行落地点。

    算法：
    1. 按半音 12*log2(f0/16.35) 把 db 用等样本量分位切成 n_segments 段
       （不是等宽半音——样本密度在两端极稀）；
    2. 每段统计 768 维均值 mu_s 与对角方差 var_s（var=max(var,eps)）；
       该段样本数 < min_samples 时参数不可信，退化为全局 mu/var；
    3. 每个 query 帧按自身半音落到某段，用该段 mu_s/var_s 白化，
       全库候选也用同一组参数白化，距离 = sum((q_white-d_white)^2)。

    说明：白化后 (q-mu)/sigma 与 (d-mu)/sigma 相减时 mu 抵消，等价于按
    1/var_s 加权的平方距离；mu_s 仍按条件均值估计，用于对外暴露一致的
    "白化"语义。清音帧（f0<=0）无音高 → 走全局参数。

    Args:
        query: [F, D] float32 特征。
        db:    [N, D] float32 特征。
        query_pitch: [F] float32 每帧 f0（Hz），清音为 0。
        db_pitch:    [N] float32 每帧 f0（Hz）。
        k: 返回近邻数。
        n_segments: 音高分段数（等样本量分位）。
        min_samples: 段内样本数下限，低于则退化全局白化。
        eps: 方差下限，防止除零。
        chunk: 分块大小，控制内存峰值（每块 O(Fg*chunk)）。

    Returns:
        (scores [F, k] float32, indices [F, k] int64)，升序排列；N < k 时
        不足位用 inf / -1 填充。
    """
    query = np.asarray(query, dtype=np.float32)
    db = np.asarray(db, dtype=np.float32)
    qp = np.asarray(query_pitch, dtype=np.float32).reshape(-1)
    dp = np.asarray(db_pitch, dtype=np.float32).reshape(-1)
    if query.ndim != 2 or db.ndim != 2:
        raise ValueError("query 与 db 必须是二维 [N, D] 数组")
    F, D = query.shape
    N = db.shape[0]
    if db.shape[1] != D:
        raise ValueError("query/db 维度不一致: %d vs %d" % (D, db.shape[1]))
    if qp.shape[0] != F:
        raise ValueError("query_pitch 长度 %d 与 query 帧数 %d 不一致" % (qp.shape[0], F))
    if dp.shape[0] != N:
        raise ValueError("db_pitch 长度 %d 与 db 行数 %d 不一致" % (dp.shape[0], N))
    k = min(int(k), N)

    semi_db = _pitch_to_semitone(dp)
    semi_q = _pitch_to_semitone(qp)
    edges = _conditional_segment_edges(semi_db, n_segments)
    n_seg = len(edges) + 1

    seg_db = np.full(N, -1, dtype=np.int64)
    vdb = np.isfinite(semi_db)
    seg_db[vdb] = np.searchsorted(edges, semi_db[vdb], side="right")

    mu_g, var_g = _segment_stats(db, np.arange(N), eps, chunk)
    params = [None] * n_seg
    for s in range(n_seg):
        idx = np.flatnonzero(seg_db == s)
        if len(idx) >= int(min_samples):
            params[s] = _segment_stats(db, idx, eps, chunk)

    seg_q = np.full(F, -1, dtype=np.int64)
    vq = np.isfinite(semi_q)
    seg_q[vq] = np.searchsorted(edges, semi_q[vq], side="right")
    for s in range(n_seg):
        if params[s] is None:
            seg_q[seg_q == s] = -1  # 段样本不足 → 全局白化

    groups = [(-1, mu_g, var_g)]
    groups += [(s, params[s][0], params[s][1]) for s in range(n_seg)
               if params[s] is not None]

    scores = np.full((F, k), np.inf, dtype=np.float32)
    inds = np.full((F, k), -1, dtype=np.int64)
    for s, mu, var in groups:
        qi = np.flatnonzero(seg_q == s)
        if qi.size == 0:
            continue
        inv = (1.0 / np.sqrt(var)).astype(np.float32)
        qw = (query[qi] - mu) * inv
        qw2 = np.einsum("fd,fd->f", qw, qw)
        cur_s = np.full((qi.size, k), np.inf, dtype=np.float32)
        cur_i = np.full((qi.size, k), -1, dtype=np.int64)
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            dw = (db[start:end] - mu) * inv
            dw2 = np.einsum("nd,nd->n", dw, dw)
            dist = qw2[:, None] + dw2[None, :] - 2.0 * (qw @ dw.T)
            np.maximum(dist, 0.0, out=dist)
            blk_k = min(k, end - start)
            blk_idx = np.argpartition(dist, blk_k - 1, axis=1)[:, :blk_k]
            blk_scores = np.take_along_axis(dist, blk_idx, axis=1)
            order = np.argsort(blk_scores, axis=1)
            blk_idx = np.take_along_axis(blk_idx, order, axis=1)
            blk_scores = np.take_along_axis(blk_scores, order, axis=1)
            blk_inds = blk_idx + start
            merged = np.concatenate([cur_s, blk_scores], axis=1)
            merged_idx = np.concatenate([cur_i, blk_inds], axis=1)
            keep = np.argpartition(merged, k - 1, axis=1)[:, :k]
            row = np.arange(qi.size)[:, None]
            vals = merged[row, keep]
            ord2 = np.argsort(vals, axis=1)
            keep = keep[row, ord2]
            cur_s = merged[row, keep]
            cur_i = merged_idx[row, keep]
        scores[qi] = cur_s
        inds[qi] = cur_i
    return scores, inds


def _pitch_to_unit(pitch: np.ndarray, lo: float, hi: float,
                    fill: float) -> np.ndarray:
    """f0(Hz) → 半音 → 线性映射到 [0,1]；清音/无效帧填 fill。"""
    semi = _pitch_to_semitone(pitch)
    out = np.full(semi.shape, float(fill), dtype=np.float64)
    v = np.isfinite(semi)
    if hi > lo:
        out[v] = np.clip((semi[v] - lo) / (hi - lo), 0.0, 1.0)
    return out


def _fit_pitch_ridge(db: np.ndarray, db_pitch: np.ndarray,
                     alpha: float, silence_threshold: float):
    """逐维岭回归 feature_dim ~ pitch_std（音高为自变量）。

    音高先按 db 有声帧的 min/max 线性映射到 [0,1]（标准化），再对 768 维
    每一维拟合 y = slope * p + intercept。岭惩罚 alpha 作用于斜率（单变量
    闭式解：slope = pc·yc / (pc·pc + alpha)）；alpha 很大时 slope→0，退化为
    逐维去均值；alpha=0 即普通最小二乘。

    Returns:
        (slope [D], intercept [D], lo, hi, p_mean)；有声帧 < 2 或音高恒定时
        slope 全 0、intercept 取均值、p_mean=0.5（清音帧残差 = 去均值）。
    """
    D = db.shape[1]
    p_raw = np.asarray(db_pitch, dtype=np.float64).reshape(-1)
    semi = _pitch_to_semitone(p_raw)
    voiced = np.isfinite(semi) & (p_raw >= float(silence_threshold))
    if int(voiced.sum()) < 2:
        mu = db.astype(np.float64).mean(axis=0)
        return np.zeros(D, dtype=np.float64), mu, 0.0, 1.0, 0.5
    lo = float(semi[voiced].min())
    hi = float(semi[voiced].max())
    if hi - lo < 1e-9:
        hi = lo + 1.0
    p = np.clip((semi[voiced] - lo) / (hi - lo), 0.0, 1.0)
    Y = db[voiced].astype(np.float64)
    pm = float(p.mean())
    ym = Y.mean(axis=0)
    pc = p - pm
    yc = Y - ym
    den = float(pc @ pc) + float(alpha)
    slope = (pc @ yc) / den if den > 0.0 else np.zeros(D, dtype=np.float64)
    intercept = ym - slope * pm
    return slope, intercept, lo, hi, pm


def search_l2_residual(
        query: np.ndarray, db: np.ndarray,
        query_pitch: np.ndarray, db_pitch: np.ndarray,
        k: int = 8, alpha: float = 1.0,
        silence_threshold: float = 50.0,
        chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """残差化 L2 最近邻：扣掉音高能解释的特征分量后再做 L2。

    动机（见 _diag/pitch_pca.md §6 方案 B）：音高信息弥散在全部 768 维，
    不存在"音高主成分"，无法在少数 PC 上白化；但音高与 768 维的联合回归
    R²≈0.63，说明 E[feature|pitch] 是一个可估的弱信号。残差化 = 用岭回归
    拟合 feature ~ pitch 得到条件均值，再从特征中减去：

        residual = feature - E[feature|pitch]

    检索时用 residual 做 L2，等价于"去掉音高影响后的主体音色"，不再需要
    额外音高惩罚项。

    算法：
    1. 把 db 有声帧的 f0 转半音，按 min/max 线性映射到 [0,1]（query 复用
       同一 lo/hi，超界裁剪）；
    2. 对 768 维逐维做单变量岭回归 y = a*p + b（只用 db 的有声帧拟合）；
    3. residual_db = db - (a*p_db + b)，residual_query 用同一组 a/b 计算；
    4. 对 residual 直接调用 search_l2（分块 O(F*chunk)）。

    清音帧（f0 < silence_threshold）没有音高：p 取训练集均值（即预测为
    截距 b），残差相当于只去掉全局均值，不做音高补偿。

    Args:
        query: [F, D] float32 特征。
        db:    [N, D] float32 特征。
        query_pitch: [F] float32 每帧 f0（Hz），清音为 0。
        db_pitch:    [N] float32 每帧 f0（Hz）。
        k: 返回近邻数。
        alpha: 岭回归惩罚系数（作用于 [0,1] 标准化后的音高；0=最小二乘，
            越大越接近只去均值）。
        silence_threshold: 清音判定阈值（Hz），与 search_l2_with_pitch_penalty
            保持一致。
        chunk: 分块大小，控制内存峰值。

    Returns:
        (scores [F, k] float32, indices [F, k] int64)，升序排列；N < k 时
        不足位用 inf / -1 填充。注意分数是残差空间的 L2 距离平方，量级
        与原始 L2 不同，不宜直接跨方法比较。
    """
    query = np.asarray(query, dtype=np.float32)
    db = np.asarray(db, dtype=np.float32)
    qp = np.asarray(query_pitch, dtype=np.float32).reshape(-1)
    dp = np.asarray(db_pitch, dtype=np.float32).reshape(-1)
    if query.ndim != 2 or db.ndim != 2:
        raise ValueError("query 与 db 必须是二维 [N, D] 数组")
    if query.shape[1] != db.shape[1]:
        raise ValueError("query/db 维度不一致: %d vs %d"
                         % (query.shape[1], db.shape[1]))
    F = query.shape[0]
    N = db.shape[0]
    if qp.shape[0] != F:
        raise ValueError("query_pitch 长度 %d 与 query 帧数 %d 不一致" % (qp.shape[0], F))
    if dp.shape[0] != N:
        raise ValueError("db_pitch 长度 %d 与 db 行数 %d 不一致" % (dp.shape[0], N))

    slope, intercept, lo, hi, pm = _fit_pitch_ridge(db, dp, alpha, silence_threshold)
    a = slope.astype(np.float32)
    b = intercept.astype(np.float32)
    p_db = _pitch_to_unit(dp, lo, hi, pm).astype(np.float32)
    p_q = _pitch_to_unit(qp, lo, hi, pm).astype(np.float32)

    # 分块做残差化，避免一次分配两份 [N, D] / [F, D] 预测矩阵。
    res_db = np.empty_like(db)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        res_db[start:end] = db[start:end] - (a[None, :] * p_db[start:end, None] + b[None, :])
    res_q = query - (a[None, :] * p_q[:, None] + b[None, :])
    return search_l2(res_q, res_db, k=k, chunk=chunk)


def search_l2_with_source_limit(
        query: np.ndarray, db: np.ndarray, source_ids: np.ndarray,
        k: int = 8, max_per_source: int = 2, coarse_k: int = 64,
        chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """带同源约束的暴力 L2 最近邻：每个源文件最多贡献 max_per_source 帧。

    动机（见 _diag/same_source_analysis.md）：top-8 里平均 2.28 帧来自与
    query 同源/同文件的局部簇（77% 的 query 有重复，28% 重复严重）。这不是
    检索偏差（同源帧在局部确实更近），但会让 (1/d)^2 加权中近一半权重集中
    在单一文件上，退化成"取最近那个文件的局部平均"。硬去冗余（每文件 1 帧）
    代价 +3.3% 距离、distinct 5.72→7.86；折中方案是每文件最多 2 帧，
    兼顾覆盖度与距离。

    算法：
    1. 先取 top-coarse_k 候选（比 k 大，给去冗余留补位空间）；
    2. 逐帧按距离升序遍历候选，按 source_ids 计数，源内已选 < limit 才接受；
       limit 依次尝试 max_per_source → max_per_source + 1 → 无限，直到凑满
       k 帧或候选耗尽；
    3. 返回结果仍按距离升序排列，不足 k 帧用 inf / -1 填充（与 search_l2
       约定一致），调用方可直接沿用 (1/score)^2 加权。

    注意：本函数只做"多样性重排"，不改距离值——返回的 scores 就是原始 L2
    距离平方，语义与 search_l2 一致。

    Args:
        query: [F, D] float32 特征。
        db:    [N, D] float32 特征。
        source_ids: [N] int，每个索引行所属源文件编号（见
            tools/build_source_ids.py）。
        k: 返回近邻数。
        max_per_source: 每个源文件最多保留的帧数（默认 2）。
        coarse_k: 粗排候选数（需 >= k；实际取 min(coarse_k, N)）。
        chunk: 分块大小，控制内存峰值。

    Returns:
        (scores [F, k] float32, indices [F, k] int64)，升序排列；N < k 或
        候选不足以凑满 k 时，不足位用 inf / -1 填充。

    Raises:
        ValueError: source_ids 长度与 db 行数不一致。
    """
    query = np.asarray(query, dtype=np.float32)
    db = np.asarray(db, dtype=np.float32)
    sid = np.asarray(source_ids).reshape(-1)
    if db.ndim != 2:
        raise ValueError("db 必须是二维 [N, D] 数组")
    if sid.shape[0] != db.shape[0]:
        raise ValueError(
            "source_ids 长度 %d 与 db 行数 %d 不一致" % (sid.shape[0], db.shape[0]))
    F = query.shape[0]
    N = db.shape[0]
    k = int(min(k, N))
    coarse = int(min(max(coarse_k, k), N))

    # 1) 粗排 top-coarse_k（复用 search_l2，结果已按距离升序）
    coarse_scores, coarse_inds = search_l2(query, db, k=coarse, chunk=chunk)
    return _source_limit_select(coarse_scores, coarse_inds, sid, k,
                               max_per_source)


def _source_limit_select(coarse_scores: np.ndarray, coarse_inds: np.ndarray,
                        sid: np.ndarray, k: int,
                        max_per_source: int) -> Tuple[np.ndarray, np.ndarray]:
    """同源约束重排：从已按距离升序的粗排候选里挑出 top-k。

    被 search_l2_with_source_limit 与 search_l2_combined 共用。不做距离
    计算，只做"每源最多 N 帧"的选择：limit 依次尝试 max_per_source →
    max_per_source+1 → 无限，直到凑满 k 帧或候选耗尽。

    Args:
        coarse_scores: [F, C] 粗排距离（升序，inf 为无效位）。
        coarse_inds:   [F, C] 粗排索引（-1 为无效位）。
        sid:           [N] 每个索引行的源编号。
        k:             目标帧数（<= C）。
        max_per_source: 每源帧数上限。

    Returns:
        (scores [F, k], indices [F, k])，升序；不足位 inf / -1。
    """
    F = coarse_scores.shape[0]
    k = int(min(k, coarse_scores.shape[1]))
    out_scores = np.full((F, k), np.inf, dtype=np.float32)
    out_inds = np.full((F, k), -1, dtype=np.int64)

    # limit 依次放宽：max_per_source → +1 → 无限（None）
    limits = [int(max_per_source), int(max_per_source) + 1, None]

    for f in range(F):
        cand_i = coarse_inds[f]
        valid = cand_i >= 0
        if not valid.any():
            continue
        cand_s = coarse_scores[f][valid]
        cand_i = cand_i[valid]
        cand_src = sid[cand_i]

        picked_pos = []
        src_count = {}
        taken = np.zeros(cand_i.shape[0], dtype=bool)

        for limit in limits:
            if len(picked_pos) >= k:
                break
            for pos in range(cand_i.shape[0]):
                if len(picked_pos) >= k:
                    break
                if taken[pos]:
                    continue
                s = int(cand_src[pos])
                if limit is not None and src_count.get(s, 0) >= limit:
                    continue
                taken[pos] = True
                src_count[s] = src_count.get(s, 0) + 1
                picked_pos.append(pos)

        n_pick = len(picked_pos)
        if n_pick:
            sel = np.asarray(picked_pos, dtype=np.int64)
            # 候选本身已按距离升序，按接受顺序即为升序
            out_scores[f, :n_pick] = cand_s[sel]
            out_inds[f, :n_pick] = cand_i[sel]
    return out_scores, out_inds


def search_l2_combined(
        query: np.ndarray, db: np.ndarray,
        query_pitch: np.ndarray, db_pitch: np.ndarray,
        source_ids: np.ndarray,
        k: int = 8, mode: str = "residual",
        max_per_source: int = 2, coarse_k: int = 64,
        alpha: float = 1.0, n_segments: int = 6,
        silence_threshold: float = 50.0,
        chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """融合检索：先在 mode 指定的距离空间粗排 top-coarse_k，再做同源约束。

    两个可正交叠加的改进：

    - 距离空间（mode）：
        "residual"           → search_l2_residual（扣掉音高可解释分量）
        "conditional_whiten" → search_l2_with_conditional_whiten
                               （按音高分段条件白化）
        "l2"                 → 纯 search_l2（对照组）
    - 同源约束：从粗排候选里按 source_ids 限制每源最多 max_per_source 帧
      （见 _source_limit_select），抑制 top-8 集中在单一文件的局部簇。

    注意 scores 是所选近邻在 mode 距离空间里的距离平方（残差/白化空间），
    量级与原始 L2 不可直接比较；(1/score)^2 加权在该空间里仍有"越近权重
    越大"的语义，但与纯 L2 基线的数值不可横向对比。

    Args:
        query: [F, D] float32 特征。
        db:    [N, D] float32 特征。
        query_pitch: [F] float32 每帧 f0（Hz），清音为 0。
        db_pitch:    [N] float32 每帧 f0（Hz）。
        source_ids:  [N] int，每个索引行所属源文件编号。
        k: 返回近邻数。
        mode: "residual" | "conditional_whiten" | "l2"。
        max_per_source: 每源最多保留帧数（<=0 表示不做同源约束）。
        coarse_k: 粗排候选数（>= k）。
        alpha: 残差化岭回归惩罚（mode="residual" 时生效）。
        n_segments: 条件白化音高分段数（mode="conditional_whiten" 时生效）。
        silence_threshold: 清音判定阈值（Hz）。
        chunk: 分块大小，控制内存峰值。

    Returns:
        (scores [F, k] float32, indices [F, k] int64)，升序；不足位 inf / -1。

    Raises:
        ValueError: source_ids 长度不符、mode 非法、缺 pitch。
    """
    query = np.asarray(query, dtype=np.float32)
    db = np.asarray(db, dtype=np.float32)
    sid = np.asarray(source_ids).reshape(-1)
    if db.ndim != 2:
        raise ValueError("db 必须是二维 [N, D] 数组")
    if sid.shape[0] != db.shape[0]:
        raise ValueError(
            "source_ids 长度 %d 与 db 行数 %d 不一致" % (sid.shape[0], db.shape[0]))
    N = db.shape[0]
    k = int(min(k, N))
    coarse = int(min(max(coarse_k, k), N))

    m = str(mode or "residual")
    if m == "l2":
        coarse_scores, coarse_inds = search_l2(query, db, k=coarse, chunk=chunk)
    elif m == "residual":
        coarse_scores, coarse_inds = search_l2_residual(
            query, db, query_pitch, db_pitch, k=coarse, alpha=alpha,
            silence_threshold=silence_threshold, chunk=chunk)
    elif m == "conditional_whiten":
        coarse_scores, coarse_inds = search_l2_with_conditional_whiten(
            query, db, query_pitch, db_pitch, k=coarse,
            n_segments=int(n_segments), chunk=chunk)
    else:
        raise ValueError(
            "不支持的 mode=%r（可选 residual / conditional_whiten / l2）" % mode)

    if max_per_source is None or int(max_per_source) <= 0:
        # 不做同源约束：截断到 k（粗排已升序）
        return (coarse_scores[:, :k].copy(), coarse_inds[:, :k].copy())
    return _source_limit_select(coarse_scores, coarse_inds, sid, k,
                                int(max_per_source))


def weighted_blend(query: np.ndarray, db: np.ndarray, k: int = 8) -> np.ndarray:
    """RVC 风格检索加权混合：返回与 query 同形的检索向量。

    score 为 L2 距离（越小越近），权重 w = (1/score)^2，行归一化后
    对 db[indices] 加权平均。等价于原 pipeline 的 npy 计算。
    """
    scores, inds = search_l2(query, db, k=k)
    valid = inds >= 0
    w = np.zeros_like(scores)
    w[valid] = 1.0 / np.maximum(scores[valid], 1e-6) ** 2
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    F, D = query.shape
    out = np.zeros((F, D), dtype=np.float32)
    for f in range(F):
        if not valid[f].any():
            continue
        out[f] = w[f, valid[f]] @ db[inds[f, valid[f]]]
    return out


class FeatureIndex:
    """自建特征索引：numpy .npz 存储，提供与 faiss 兼容的最小接口。"""

    def __init__(self, dim: int = 0, metric: str = "L2",
                 ids: Optional[np.ndarray] = None):
        self.dim = dim
        self.metric = metric.upper()          # L2 或 IP（内积未实现加权差异，先支持 L2）
        self._vectors = np.zeros((0, dim), dtype=np.float32) if dim else np.zeros((0, 0), dtype=np.float32)
        self._ids = np.zeros(0, dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)

    @property
    def ntotal(self) -> int:
        return len(self._ids)

    def add(self, vectors: np.ndarray, ids: Optional[np.ndarray] = None) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("vectors 必须是 [N, D] 二维数组")
        if self.dim == 0:
            self.dim = vectors.shape[1]
            self._vectors = np.zeros((0, self.dim), dtype=np.float32)
        elif vectors.shape[1] != self.dim:
            raise ValueError("维度不匹配: %d vs %d" % (vectors.shape[1], self.dim))
        if ids is None:
            ids = np.arange(self.ntotal, self.ntotal + len(vectors), dtype=np.int64)
        ids = np.asarray(ids, dtype=np.int64)
        if len(ids) != len(vectors):
            raise ValueError("ids 长度必须等于 vectors 行数")
        self._vectors = np.concatenate([self._vectors, vectors], axis=0)
        self._ids = np.concatenate([self._ids, ids], axis=0)

    def reconstruct(self, i: int) -> np.ndarray:
        return self._vectors[i].copy()

    def reconstruct_n(self, start: int, n: int) -> np.ndarray:
        return self._vectors[start:start + n].copy()

    def search(self, query: np.ndarray, k: int = 8):
        # BUG-012：旧实现恒走 search_l2，忽略 self.metric——IP（内积）索引被
        # 当成 L2 检索，返回错误近邻（静默）。RVC 检索链的 (1/score)^2 加权是
        # L2 距离语义，IP 无法正确使用；与 faiss_writer 写侧铁律（拒绝 IP）
        # 对称，读侧也显式拒绝，绝不静默给错。
        if str(getattr(self, "metric", "L2")).upper() == "IP":
            raise NotImplementedError(
                "FeatureIndex 不支持 IP（内积）度量检索：RVC 检索链的 (1/score)^2 "
                "加权为 L2 距离语义（P-RET-001/002）。请改用 L2 索引。")
        return search_l2(np.asarray(query, dtype=np.float32), self._vectors, k=k)

    def save(self, path: str) -> None:
        path = str(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(
            path,
            vectors=self._vectors,
            ids=self._ids,
            dim=np.int64(self.dim),
            metric=np.asarray(self.metric, dtype="S8"),
        )

    @classmethod
    def load(cls, path: str) -> "FeatureIndex":
        # 预检文件头：NPZ 是 ZIP（PK..），npy 是 \x93NUMPY；其余（如 faiss .index
        # 二进制）直接给出清晰错误，而不是 np.load 的 "pickled (object) data"。
        with open(path, "rb") as f:
            head = f.read(6)
        if head.startswith(b"PK\x03\x04"):
            # ZIP 容器：还需确认内含 .npy 成员（npz 特征）；torch .pth 也是
            # ZIP（含 data.pkl）会被 np.load 报 KeyError/allow_pickle，需拦截。
            import zipfile
            try:
                with zipfile.ZipFile(path) as zf:
                    has_npy = any(n.endswith(".npy") for n in zf.namelist())
            except zipfile.BadZipFile:
                has_npy = False
            if not has_npy:
                raise ValueError(
                    "%s 不是 .npz 索引（ZIP 内无 .npy 成员——可能是 torch .pth "
                    "模型文件或其它 ZIP）。索引请用 .npz/.ivf.npz/.index。" % path
                )
        elif not head.startswith(b"\x93NUMPY"):
            raise ValueError(
                "%s 不是 .npz 索引文件（文件头 %r）。若这是 faiss .index，请用 "
                ".index 后缀路径（自动走 faiss_reader 解析），或先转换。" % (path, head[:6])
            )
        try:
            data = np.load(path, allow_pickle=False)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("读取索引 %s 失败（非 .npz 或已损坏）：%s" % (path, exc))
        try:
            dim = int(data["dim"])
            metric = data["metric"].item()
            metric = metric.decode() if isinstance(metric, bytes) else str(metric)
            vectors = data["vectors"].astype(np.float32)
            ids = data["ids"].astype(np.int64)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("索引 %s 缺少预期键（dim/vectors/ids）或已损坏：%s" % (path, exc))
        # P1-011 完整性/版本校验：交叉一致性不满足即报错，禁止静默解析
        # 出"能加载但检索乱序/错位"的索引。
        if vectors.ndim != 2:
            raise ValueError("索引 %s vectors 必须是 [N,D]：实际 %r" % (path, vectors.shape))
        if dim > 0 and vectors.shape[1] != dim:
            raise ValueError(
                "索引 %s dim 不一致：声明 %d，vectors 实际 %d（文件损坏/版本不兼容）"
                % (path, dim, vectors.shape[1]))
        if len(ids) != len(vectors):
            raise ValueError(
                "索引 %s ids 与 vectors 行数不一致：%d vs %d（文件损坏）"
                % (path, len(ids), len(vectors)))
        if metric.upper() not in ("L2", "IP"):
            raise ValueError("索引 %s 不支持的 metric: %r" % (path, metric))
        idx = cls(dim=vectors.shape[1], metric=metric)
        idx._vectors = vectors
        idx._ids = ids
        return idx


def load_faiss_index(path: str) -> FeatureIndex:
    """解析 faiss 二进制 .index 文件并转为 FeatureIndex（.npz 兼容）。

    支持 IndexFlat/FlatL2/FlatIP、IndexIVFFlat（含 legacy 布局）与
    IndexIDMap(IndexFlat*)；量化索引（IVFPQ 等）与 faiss<1.5 旧版
    long-magic 格式抛 NotImplementedError（见 runtime.faiss_reader）。

    转换后的 FeatureIndex 用暴力 L2 检索，检索结果与 faiss 等价
    （向量与 id 完全保留，仅内部顺序按 faiss 倒排表顺序重排）。
    """
    from runtime.faiss_reader import read_faiss_index  # 延迟导入避免循环依赖
    return read_faiss_index(path)


def load_index(path: str):
    """统一索引加载入口：按文件后缀自动路由解析器（R1，双轨共同接口契约 §4.1）。

    路由表：
        ``.npz``      → ``FeatureIndex.load``（暴力检索，完整档默认）
        ``.ivf.npz``  → ``IVFIndex.load``（倒排分桶近似检索）
        ``.index`` / ``.faiss`` → ``faiss_reader.read_faiss_index``（faiss
            二进制，内部转 FeatureIndex / IVFIndex）
        ``.lidx``     → ``NotImplementedError``（轻量原型库格式，构建器与
            loader 由 OpenCL 轨提供，格式设计 v0.2 待双轨评审）

    设计约定（零行为变更）：
        - 本入口是双轨"检索统一接口"（交接文档 §4.1）的统一加载位，供
          后端选择器 / 未来前端无感切换索引格式使用；**不接入现有推理链路**
          （pipeline 内部仍走其私有 ``_load_index_cached``，行为不变）。
        - 返回 ``FeatureIndex`` 或 ``IVFIndex`` 实例（二者接口对齐：
          search / vectors_by_rows / ntotal / save / load，调用方无感）。
        - 路径不存在 → ``FileNotFoundError``；格式损坏 → ``ValueError`` /
          ``NotImplementedError``（由调用方捕获降级）。

    Args:
        path: 索引文件路径（.npz / .ivf.npz / .index / .faiss / .lidx）。

    Returns:
        ``FeatureIndex`` 或 ``IVFIndex``。
    """
    path = str(path)
    low = path.lower()
    if low.endswith(".ivf.npz"):
        from runtime.ivf_index import IVFIndex  # 延迟导入避免循环依赖
        return IVFIndex.load(path)
    if low.endswith(".index") or low.endswith(".faiss"):
        from runtime.faiss_reader import read_faiss_index  # noqa: PLC0415
        return read_faiss_index(path)
    if low.endswith(".lidx"):
        raise NotImplementedError(
            "%s: .lidx（轻量原型库）加载器由 OpenCL 轨提供，格式设计 v0.2 "
            "待双轨评审——当前 Vulkan 轨暂不支持，请改用 .npz/.ivf.npz/.index。" % path
        )
    return FeatureIndex.load(path)


def export_faiss(path: str, out_path: Optional[str] = None,
                 *, metric: object = "L2") -> str:
    """把本仓库索引（.npz/.ivf.npz/.index/.faiss）导出为 faiss .index 文件。

    VK-05 便捷入口（最小接线）：``load_index`` 读入 → ``faiss_writer`` 写回，
    使训练侧产出的自建索引可一键导出到通用 faiss 生态（"其他后端基本可用"的
    导出侧）。不改变任何现有读路径语义。

    Args:
        path: 源索引路径（.npz / .ivf.npz / .index / .faiss，按 load_index 路由）。
        out_path: 输出路径；缺省为同目录同名替换后缀为 .index。
        metric: 写出度量，仅支持 L2（IP/其它抛 NotImplementedError，
            见 faiss_writer 度量铁律 P-RET-001/002）。

    Returns:
        输出路径。
    """
    idx = load_index(path)
    if out_path is None:
        out_path = os.path.splitext(str(path))[0] + ".index"
    from runtime.faiss_writer import write_faiss_index  # noqa: PLC0415 —— 延迟避免循环依赖
    return write_faiss_index(idx, out_path, metric=metric)
