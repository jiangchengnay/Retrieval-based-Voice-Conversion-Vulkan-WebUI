# -*- coding: utf-8 -*-
"""RVC 离线推理管线——纯 numpy 移植（T34，对齐 ``infer/vc/pipeline.py``）。

提供与原版 ``Pipeline`` 完全一致的离线单次推理路径：

    ``pipeline()``（高通滤波/静音-长音切分/分块/后处理）
      → ``vc()``（hubert 特征 → faiss 检索混合 → 2× 上采样 → pitchff 保护掩码
                 → vits 合成）
      → ``get_f0()``（pm 自相关 / rmvpe 基频 + UV 插值/移调/mel 量化）
      + ``change_rms()``（RMS 包络混合，librosa.feature.rms 的 numpy 等价）

零 torch / faiss / librosa / parselmouth / transformers 依赖；
``scipy.signal`` 仅用于 ``butter``/``filtfilt``（高通滤波，与原版一致）。

组件解耦约定（T35 的 VC 类复用本类）：
    - model = hubert 编码器实例（``.encode(x[1,T], version=1|2) -> [1,L,D]``）
    - net_g = vits 合成器实例（``.infer(phone[1,P,D], pitch[1,P]i64,
      nsff0[1,P]f32, sid[1]i64) -> [1,1,480P]``）
    - sid: int 说话人 id
    - version: 1（256d）/ 2（768d），兼容字符串 "v1"/"v2"
    - 索引: file_index 为 None/""（不使用）或 FeatureIndex 实例
      （runtime.retrieval，.npz 索引）或 IVFIndex 实例（runtime.ivf_index，
      .ivf.npz 索引）；index_rate 为混合率。IVFIndex 走倒排分桶近似检索
      （nprobe 个桶内暴力 kNN），FeatureIndex 走全量暴力，加权语义一致。
    - if_f0: 模型是否音高引导（本项目全为 True；nono 模型不支持，会明确报错）

与原版代码的逐行对齐说明见各方法 docstring。
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import time as ttime

import numpy as np
from scipy import signal

from runtime.dsp.f0 import f0_autocorrelation
from runtime.infer_profile import profile_stage
from runtime.infer_profile import record as _prof_add
from runtime.dsp.resample import resample
from runtime.ivf_index import IVFIndex
from runtime.nn import interpolate_linear
from runtime.retrieval import (
    FeatureIndex,
    search_l2,
    search_l2_combined,
    search_l2_residual,
    search_l2_with_conditional_whiten,
    search_l2_with_pitch_penalty,
)

__all__ = ["Pipeline", "change_rms"]

# 与原版一致：5 阶 48Hz 高通 Butterworth（fs=16000），模块级共享
_BH, _AH = signal.butter(N=5, Wn=48, btype="high", fs=16000)

# hubert 帧移（样本数@16k）：10ms
_WINDOW = 160

# 检索近邻数（与原版 faiss index.search(k=8) 一致）
_K_SEARCH = 8

# ---- λ·Δpitch 音高惩罚检索（可选；pitch_penalty_lambda > 0 时启用）----
# 目的：抑制"八度错配"（768 维 L2 很近但音高差一个八度）。索引 .npz 里
# 不存 f0，故 db 侧 f0 由外部 .npy 提供（[N]，单位 Hz，与 pitchf 同；
# 行序必须与索引行序一致）。
_PITCH_DB_CACHE: dict = {}

# ---- 同源约束检索（可选；retrieval_mode_v2 为 combined_* 时启用）----
# 索引 .npz 不存源文件编号，故由外部 .npy 提供（[N] int，行序=索引行序，
# 见 tools/build_source_ids.py）。
_SOURCE_IDS_CACHE: dict = {}


def _load_source_ids(path, n_rows):
    """加载并缓存 db 侧源文件编号（[N] int，行序与索引行一致）。

    长度必须等于索引行数：错位检索是静默错误，此处显式报错。
    """
    path = str(path)
    key = (os.path.abspath(path), int(n_rows))
    hit = _SOURCE_IDS_CACHE.get(key)
    if hit is not None:
        return hit
    if not os.path.exists(path):
        raise FileNotFoundError("source_ids_path 不存在: %s" % path)
    arr = np.asarray(np.load(path, allow_pickle=False)).reshape(-1)
    if arr.shape[0] != int(n_rows):
        raise ValueError(
            "source_ids_path 元素数 %d 与索引行数 %d 不一致（源编号与索引错位）"
            % (arr.shape[0], int(n_rows)))
    _SOURCE_IDS_CACHE[key] = arr
    return arr


def _load_pitch_db(path, n_rows, shift_semitones=0.0):
    """加载并缓存 db 侧 f0（.npy，[N]，Hz，行序与索引行一致）。

    长度必须等于索引行数：错位检索是静默错误，此处显式报错。

    ``shift_semitones``：对 db 侧 f0 整体乘 ``2**(shift/12)``。query 侧
    pitchf 已按 f0_up_key 移调（见 get_f0），若 db 侧训练 f0 不移调，
    Δpitch 会整体偏移 f0_up_key 个半音，λ·Δpitch 惩罚随之失真。缓存键
    包含 shift：不同 shift 不共用缓存。
    """
    path = str(path)
    shift = float(shift_semitones or 0.0)
    key = (os.path.abspath(path), int(n_rows), shift)
    hit = _PITCH_DB_CACHE.get(key)
    if hit is not None:
        return hit
    if not os.path.exists(path):
        raise FileNotFoundError("pitch_db_path 不存在: %s" % path)
    arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32).reshape(-1)
    if arr.shape[0] != int(n_rows):
        raise ValueError(
            "pitch_db_path 元素数 %d 与索引行数 %d 不一致（f0 与索引错位）"
            % (arr.shape[0], int(n_rows)))
    if shift != 0.0:
        arr = arr * np.float32(pow(2.0, shift / 12.0))
    _PITCH_DB_CACHE[key] = arr
    return arr


def _align_pitch_frames(pf, n):
    """f0 帧序列 [m] → 对齐到 n 帧（尾部重复/裁剪，与 769 维 query 同一策略）。"""
    pf = np.asarray(pf, dtype=np.float32).reshape(-1)
    m = pf.shape[0]
    if m == n:
        return pf
    if m == 0:
        return np.zeros(n, dtype=np.float32)
    if m < n:
        return np.concatenate([pf, np.repeat(pf[-1:], n - m)])
    return pf[:n]


def _search_l2_penalized(qry, db, query_pitch, db_pitch, lam, k):
    """λ·Δpitch 惩罚检索 → (纯 L2 距离 [F,kk], indices [F,kk])。

    音高惩罚只用于**挑近邻**；返回 scores 仍是选中行的纯 L2 距离平方，
    使下游 w = (1/score)**2 加权语义与无惩罚路径完全一致。
    """
    _pen_scores, ix = search_l2_with_pitch_penalty(
        qry, db, query_pitch, db_pitch, k=k, lam=float(lam))
    kk = ix.shape[1]
    valid = ix >= 0
    scores = np.full((qry.shape[0], kk), np.inf, dtype=np.float32)
    if not valid.any():
        return scores, ix
    sel = db[np.where(valid, ix, 0)]                      # [F,kk,D]
    q2 = np.einsum("fd,fd->f", qry, qry)[:, None]         # [F,1]
    d2 = np.einsum("fkd,fkd->fk", sel, sel)               # [F,kk]
    dot = np.einsum("fd,fkd->fk", qry, sel)               # [F,kk]
    dist = q2 + d2 - 2.0 * dot
    np.maximum(dist, 0.0, out=dist)
    scores = np.where(valid, dist, np.inf).astype(np.float32, copy=False)
    return scores, ix


def _temporal_expand_query(qry, window):
    """方向4：时序查询扩展——第 t 帧的 query 用 [t-window, t+window] 内
    各帧按与第 t 帧的余弦相似度加权求和（边界帧 clamp 到可用帧）。

    - qry: [L, D] float32（768 或 769 维均可，逐元素加权与维度无关）
    - window: 前后各取多少帧（默认 1 → 三帧 [t-1, t, t+1]）
    - 相似度取 max(cos, 0) 抑制不相关帧，行归一化后加权；全零时
      回退原始单帧 query（保证至少等于旧行为，不引入 NaN）
    - 返回 [L, D] float32

    实现为向量化：idx[t, j] = clip(t + offset_j)，一次 einsum 求全部
    相似度，再按权重 gather-加权，避免逐帧 Python 循环（长音频帧数几千）。
    """
    qry = np.asarray(qry, dtype=np.float32)
    L = qry.shape[0]
    if L == 0 or window <= 0:
        return qry
    window = int(window)
    # 行 L2 归一（余弦相似度分母；零范数防除零）
    norms = np.linalg.norm(qry, axis=1, keepdims=True)
    norms = np.maximum(norms, np.float32(1e-12))
    qn = qry / norms
    # 偏移索引矩阵 [L, 2w+1]（clamp 到 [0, L-1]，边界帧自然复用端点帧）
    offsets = np.arange(-window, window + 1, dtype=np.int64)
    base = np.arange(L, dtype=np.int64)[:, None]
    idx = np.clip(base + offsets[None, :], 0, L - 1)  # [L, 2w+1]
    # 相似度 sim[t,j] = qn[t] · qn[idx[t,j]]
    sims = np.einsum("td,tjd->tj", qn, qn[idx])  # [L, 2w+1]
    sims = np.maximum(sims, 0.0)
    ssum = sims.sum(axis=1, keepdims=True)  # [L, 1]
    valid = ssum > np.float32(1e-12)
    w = np.where(valid, sims / np.maximum(ssum, np.float32(1e-12)), 0.0)
    out = np.einsum("tj,tjd->td", w, qry[idx])  # [L, D]
    # 全零相似度行（理论上仅当所有邻帧正交）回退原 query
    out = np.where(valid, out, qry)
    return out.astype(np.float32, copy=False)

# hubert 输入的整段 LayerNorm eps（runtime/models/hubert 的调用方约定）
_HUBERT_LN_EPS = 1e-5


# T15：桶向量 L2 范数缓存。BUG-003 修复：键为 (id(vecs), shape) 并持引用，
# 避免"同形状不同内容"的索引互相命中（旧键 vecs.shape 会导致检索静默错）。
_IVF_D2_CACHE: dict = {}


def _ivf_strict_search(index, query, k=8, nprobe=None):
    """严格逐行桶检索（与正版 faiss IndexIVFFlat 语义一致，B4 修复核心）。

    faiss 语义：每个 query 行独立找最近 nprobe 个簇中心 → 只在这些簇的
    向量内做暴力 L2 top-k。注意误区：``IVFIndex.search`` 用"块内各行桶
    取并集"（超集、只增召回），会把其他行的近邻混进来，与 faiss 单行
    桶检索不一致（实测 0.62 vs 1.0 命中率）——这里按行严格取桶。

    T15 性能（2026-09-25）：nprobe=1（gan1.index 实测）时走快速路径——
    每行唯一桶，用 ``np.argmin`` 代替 argpartition 并内联 L2 核心，消除
    逐行 ``search_l2`` 的固定调用/分配开销（~1500 帧 × 0.15ms → ~40µs，
    60s 档检索 0.99s → ~0.4s）。快速路径与原始逐行语义严格一致（同桶
    同 k、同公式，仅 BLAS 批处理/内联的累加序差异 ≤1e-7 级浮动）。
    nprobe>1 / 异常时回退原逐行循环（零回归）。

    Returns: (scores [F,k] f32 升序, indices [F,k] int64 全局行号)
    """
    # BUG-012：IP 度量显式拒绝（与 FeatureIndex/IVFIndex.search 一致；RVC
    # 检索链为 L2 语义，IP 索引无法正确加权）。
    if str(getattr(index, "metric", "L2")).upper() == "IP":
        raise NotImplementedError(
            "检索不支持 IP（内积）度量索引：RVC 检索链的 (1/score)^2 加权为 "
            "L2 距离语义（P-RET-001/002）。请改用 L2 索引。")
    if nprobe is None:
        nprobe = getattr(index, "nprobe", 1) or 1
    F = query.shape[0]
    if F == 0:
        return (np.empty((0, k), dtype=np.float32),
                np.empty((0, k), dtype=np.int64))
    centroids = np.asarray(getattr(index, "centroids", None), dtype=np.float32)
    vecs = np.asarray(getattr(index, "_vectors", None), dtype=np.float32)
    if centroids is None or vecs is None or centroids.shape[0] == 0:
        # 无 IVF 结构 → 退化为全量暴力
        return search_l2(query, vecs, k=k)
    # 每行 query 距所有中心（分块防内存峰值）
    q2 = np.einsum("fd,fd->f", query, query)
    c2 = np.einsum("nd,nd->n", centroids, centroids)
    dist = q2[:, None] + c2[None, :] - 2.0 * (query @ centroids.T)
    np.maximum(dist, 0.0, out=dist)
    nprobe = min(nprobe, centroids.shape[0])
    buckets = getattr(index, "buckets", None)
    if buckets is None:
        return search_l2(query, vecs, k=k)

    # ── T15 快速路径：nprobe == 1（每行唯一桶）──
    if nprobe == 1 and os.environ.get("RVC_RETRIEVAL_FAST", "1").strip() != "0":
        top = np.argmin(dist, axis=1)  # [F] 最近中心（等价 argpartition(0)[:,:1]）
        scores = np.full((F, k), np.inf, dtype=np.float32)
        inds = np.full((F, k), -1, dtype=np.int64)
        # 桶 L2 范数缓存（同进程内 vecs 不变；dict[桶行号集 -> d2] 避免
        # 每行重算 search_l2 的 d2 einsum —— 桶重复行频率通常很低，用
        # 全量 d2 一次计算 + 子集索引更省（74606 点 einsum ~1ms/调用）。
        # BUG-003 修复：旧键 vecs.shape 无法区分"同形状不同内容"的向量集，
        # 进程内先后用两个同形索引（不同模型/说话人）会命中错误 d2 →
        # 距离公式 q2+d2-2q·d 的 d2 与 vecs 不匹配 → 近邻错、静默变声错误。
        # 改为按对象身份键 (id(vecs), shape)，并在缓存条目里**持有 vecs 引用**：
        # 既保证 id 不复用（对象活着→id 唯一），又用 `entry[0] is vecs` 二次校验。
        _key = (id(vecs), vecs.shape)
        _entry = _IVF_D2_CACHE.get(_key)
        if _entry is not None and _entry[0] is vecs:
            d2 = _entry[1]
        else:
            d2 = np.einsum("nd,nd->n", vecs, vecs)
            if len(_IVF_D2_CACHE) > 4:  # 防缓存膨胀（不同尺寸索引共存）
                _IVF_D2_CACHE.clear()
            _IVF_D2_CACHE[_key] = (vecs, d2)
        for f in range(F):
            b = top[f]
            cand = buckets[b]
            if cand.size == 0:
                continue
            kk = min(k, cand.size)
            d = q2[f] + d2[cand] - 2.0 * (query[f] @ vecs[cand].T)
            np.maximum(d, 0.0, out=d)  # 数值修剪（同 search_l2）
            if kk >= cand.size:
                order = np.argsort(d)
            else:
                p = np.argpartition(d, kk - 1)[:kk]
                order = p[np.argsort(d[p])]
            inds[f, :kk] = cand[order]
            scores[f, :kk] = d[order]
        return scores, inds

    # ── nprobe > 1：原逐行循环（候选 = nprobe 个桶并集）──
    top = np.argpartition(dist, nprobe - 1, axis=1)[:, :nprobe]  # [F,nprobe]
    scores = np.full((F, k), np.inf, dtype=np.float32)
    inds = np.full((F, k), -1, dtype=np.int64)
    for f in range(F):
        cand = np.concatenate([buckets[li] for li in top[f]
                               if buckets[li].size])
        if cand.size == 0:
            continue
        s, ix = search_l2(query[f:f + 1], vecs[cand], k=min(k, cand.size))
        inds[f, :len(ix[0])] = cand[ix[0]]
        scores[f, :len(s[0])] = s[0]
    return scores, inds


def change_rms(data1, data2, sr1, sr2, rate):
    """RMS 包络混合（模块级函数，兼容原版位置参数语义）。

    参数顺序与任务约定一致：``change_rms(data1, data2, sr1, sr2, rate)``，
    即 1 是输入音频、2 是输出音频、rate 是 2 的占比（原版模块函数顺序为
    ``(data1, sr1, data2, sr2, rate)``，公式完全一致）。

    公式（原版 pipeline.py 19-42 行）：对两路信号各自求半秒帧的 RMS 包络
    （librosa.feature.rms: frame_length = sr//2*2, hop_length = sr//2，
    center pad constant），线性插值到 ``len(data2)``，然后
    ``data2 *= pow(rms1, 1-rate) * pow(rms2, rate-1)``（rms2 取下界 1e-6）。
    """
    n_out = np.asarray(data2).shape[0]
    # BUG-013：空输出（n_out=0）短路返回空数组，避免 _interp_linear_size
    # 内 L_in/n_out 除零 ZeroDivisionError。
    if n_out == 0:
        return np.asarray(data2, dtype=np.float32).copy()
    r1 = _rms_curve(np.asarray(data1, dtype=np.float32), int(sr1))
    r2 = _rms_curve(np.asarray(data2, dtype=np.float32), int(sr2))
    r1 = _interp_linear_size(r1, n_out)
    r2 = _interp_linear_size(r2, n_out)
    r2 = np.maximum(r2, np.float32(1e-6))
    ratio = np.power(r1, 1.0 - rate) * np.power(r2, rate - 1.0)
    # ratio 形如 [1, N]（rms 曲线带帧维），reshape 回 data2 的形状避免广播成 2D
    return np.asarray(data2, dtype=np.float32) * ratio.reshape(-1)


def _rms_curve(x, sr):
    """``librosa.feature.rms`` 的 numpy 等价（center=True, pad constant）。

    原版调用 ``librosa.feature.rms(y=x, frame_length=sr//2*2, hop_length=sr//2)``，
    librosa 默认 ``pad_mode="constant"``（零填充），center=True 时两侧各补
    frame_length//2。逐帧 RMS = sqrt(mean(frame^2))，返回 [1, 1 + len(x)//hop]。
    """
    frame_length = sr // 2 * 2
    hop = sr // 2
    pad = frame_length // 2
    xp = np.pad(x, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(
        xp, frame_length, axis=-1
    )[::hop, ...]
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=-1))
    return rms[None, :].astype(np.float32)  # [1, frames]


def _interp_linear_size(x, n_out, axis=-1):
    """线性插值到**精确**输出长度，对齐 ``F.interpolate(size=n_out, mode='linear',
    align_corners=False)``。

    坐标映射 ``src = (i + 0.5) * L_in / L_out - 0.5``，clamp 到 [0, L_in-1]。
    scale_factor 为浮点时 ``interpolate_linear`` 的 ``int(L_in*scale)`` 可能因
    浮点误差少 1 个样本，这里直接按目标长度生成采样网格。
    """
    x = np.asarray(x, dtype=np.float64)
    L_in = x.shape[axis]
    # BUG-013：n_out<=0 防御（除零 / 空输出），返回空数组而非 ZeroDivisionError。
    if n_out <= 0:
        return np.asarray(x, dtype=np.float32)
    if L_in == n_out:
        return np.asarray(x, dtype=np.float32)
    src = (np.arange(n_out, dtype=np.float64) + 0.5) * (L_in / n_out) - 0.5
    src = np.clip(src, 0.0, L_in - 1)
    lo = np.floor(src).astype(np.int64)
    hi = np.minimum(lo + 1, L_in - 1)
    frac = src - lo
    xm = np.moveaxis(x, axis, -1)
    out = xm[..., lo] * (1.0 - frac) + xm[..., hi] * frac
    out = np.moveaxis(out, -1, axis)
    return out.astype(np.float32)


def _as_batch2(x, dtype):
    """规整为 ``[1, P]`` 2D 数组（1D 输入补 batch 维）。"""
    x = np.asarray(x, dtype=dtype)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError(f"期望 1D/2D 输入，实际 {x.ndim}D")
    return x


def _normalize_for_hubert(x):
    """[已弃用 B5-2026-09-23] hubert 输入整段 LayerNorm——曾误用于 pipeline，
    与官方 RVC 的 raw 输入（do_normalize: false）不一致，导致 hubert 特征偏差
    ~38%（咬字不清根因之一）。pipeline 现直喂 raw 音频；本函数保留定义仅供
    历史引用/对照（diag_b5_layer_cmp.py 复刻），不再被推理路径调用。
    """
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean()
    var = x.var()  # ddof=0，与调用方约定一致
    return ((x - mean) / np.sqrt(var + _HUBERT_LN_EPS)).astype(np.float32)


def _parallel_workers(total_chunks: int) -> int:
    """多块并行推理的 worker 数（P2，**默认关闭**）。

    - 未设置 ``RVC_BATCH_PARALLEL`` 时返回 1：保持与原实现一致的严格串行
      路径（行为/性能完全不变，单块与多块均零线程开销）。
    - 环境变量 ``RVC_BATCH_PARALLEL`` 为 >=1 的整数时启用并行：块循环改
      线程池（worker 数 = 该值，建议 2-4）。实测 150s 长音频并行因 GPU
      批次提交引擎锁争用（BatchRunner 批次生命周期互斥）反而不如串行
      （150s 并行4 ≈537s vs 串行 483s），故默认关闭、作为可选开关。
    - 非法值回退 1（串行）。
    """
    raw = os.environ.get("RVC_BATCH_PARALLEL", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError:
            n = 0
        if n > 0:
            return n
    return 1


def _hubert_batch_n() -> int:
    """P2：多块 hubert 批量 encode 的单批块数上限（``RVC_HUBERT_BATCH_N``）。

    - 0 / 未设置（默认）：**块数>6 时按 6 自动分批**（VkFailed 修复 2026-09-25：
      345s≈10 块全批一次 GPU 驻留显存峰值超 16GB HBM2 → 块 2 即
      ``rvc_mem_upload: VkFailed``。分 2 批后峰值减半，同 kernel 同参数
      数值逐位一致）；块数≤6 全部一批（178s≈5 块、60s≈2 块不回归）。
    - >0：按该值分批（每组独立 batch encode），供显存受限场景调小。
    - 非法值回退 0（上述默认分批逻辑）。
    """
    raw = os.environ.get("RVC_HUBERT_BATCH_N", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError:
            n = 0
        if n > 0:
            return n
    return 0


def _hubert_batch_group_n(total_chunks: int) -> int:
    """实际单批块数：显式环境变量优先；否则块数>6 自动分批（6/批）防 VkFailed。"""
    n = _hubert_batch_n()
    if n > 0:
        return n
    return 6 if total_chunks > 6 else total_chunks


def _hubert_batch_ok() -> bool:
    """P2：多块 hubert 批量 encode 是否启用（仅 vulkan 后端，GPU 路径）。"""
    try:
        from runtime import backend  # noqa: PLC0415
        return backend.get_backend() == "vulkan"
    except Exception:  # noqa: BLE001
        return False


def _dec_batch_n() -> int:
    """P2：多块 dec 批量开关（``RVC_DEC_BATCH_N``）。

    - 未设置 / 0（默认）：**关**（dec 仍逐块，行为与现状完全一致；dec
      批量在数值验证 + 基准通过前的保守默认）。
    - >0：启用多块 dec 批量（各块先准备 dec 输入，再合并 GPU 解码），
      并按该值分批调用 ``decode_batch``（每组 N 块；组内 vits 侧再按引擎
      dispatch 上限分组）。
    - 非法值回退 0（关）。
    """
    raw = os.environ.get("RVC_DEC_BATCH_N", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError:
            n = 0
        if n > 0:
            return n
    return 0


def _dec_batch_ok() -> bool:
    """P2：多块 dec 批量是否可用（仅 vulkan 后端，GPU 路径）。"""
    try:
        from runtime import backend  # noqa: PLC0415
        return backend.get_backend() == "vulkan"
    except Exception:  # noqa: BLE001
        return False


def _persist_feats_gpu(feats):
    """perf(P1)：把 feats[0]（[P, D]）上传为 GPU 常驻 buffer（PersistentBuffer）。

    vulkan 后端返回可跨调用持有的 GPU buffer 句柄，供 vits.infer 的
    ``phone_gpu`` 直接消费（消除了 vits 再次上传 feats 的一次 upload）；
    numpy 后端 / GPU 不可用时返回 None（调用方照旧传 numpy，行为不变）。
    """
    try:
        from runtime import backend  # noqa: PLC0415  # 惰性避免包初始化环

        if backend.get_backend() != "vulkan":
            return None
        from runtime import vulkan_ops  # noqa: PLC0415

        return vulkan_ops.get_context().persistent_upload(
            np.ascontiguousarray(feats[0], dtype=np.float32)
        )
    except Exception:  # noqa: BLE001  # GPU 路径异常 → 回退 numpy 原路径
        return None


class Pipeline(object):
    """离线推理管线（对齐 ``infer/vc/pipeline.py.Pipeline``）。

    用法：
        pipe = Pipeline(tgt_sr=48000, config=Config())
        tgt_sr, audio_int16 = pipe.pipeline(
            hubert_enc, vits_syn, 0, audio16k, [0, 0, 0],
            f0_up_key=0, f0_method="rmvpe", file_index=idx_or_path,
            index_rate=0.75, if_f0=True, version=2, protect=0.33,
            tgt_sr=48000, resample_sr=48000, rms_mix_rate=0.75,
        )
    """

    def __init__(self, tgt_sr, config):
        """tgt_sr：合成器输出采样率（48k）；config = runtime.native_config.Config。"""
        self.x_pad, self.x_query, self.x_center, self.x_max = (
            config.x_pad,
            config.x_query,
            config.x_center,
            config.x_max,
        )
        self.is_half = False  # numpy 统一 float32
        self.sr = 16000  # hubert 输入采样率
        self.window = _WINDOW  # 每帧点数
        self.t_pad = self.sr * self.x_pad  # 每条前后 pad 时间
        self.t_pad_tgt = tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sr * self.x_query  # 查询切点前后查询时间
        self.t_center = self.sr * self.x_center  # 查询切点位置
        self.t_max = self.sr * self.x_max  # 免查询时长阈值
        self.device = config.device

    # ------------------------------------------------------------------
    # get_f0
    # ------------------------------------------------------------------
    def get_f0(self, x, p_len, f0_up_key, f0_method, range_adapt=None):
        """基频提取（原版 pipeline.py 44-139 行）。

        - ``pm``：自相关法（``f0_autocorrelation``，对齐 parselmouth
          ``to_pitch_ac(time_step=0.01, voicing_threshold=0.6, f0_min=50,
          f0_max=1100)``），pad 到 ``p_len``（与原版 89-93 行完全一致）。
        - ``rmvpe``：``load_rmvpe().infer_from_audio(x, thred=0.03)``。
        - ``fcpe``：``load_fcpe().infer(x, sr=16000, decoder_mode='local_argmax',
          threshold=0.006)``（懒加载，权重缺失时抛带下载提示的异常）。

        后处理（与原版一致）：uv=0 帧线性插值 → 移调 ``* 2**(up_key/12)`` →
        f0bak 备份 → mel 刻度量化到 [1,255] 得 ``f0_coarse``。
        返回 ``(f0_coarse[p_len], f0bak[p_len])``。
        """
        if f0_method not in ("pm", "rmvpe", "fcpe"):
            raise ValueError(f"Unsupported F0 method: {f0_method}")
        f0_min = 50
        f0_max = 1100
        f0_mel_min = 1127 * np.log(1 + f0_min / 700)
        f0_mel_max = 1127 * np.log(1 + f0_max / 700)

        if f0_method == "pm":
            f0 = f0_autocorrelation(
                np.asarray(x, dtype=np.float64),
                self.sr,
                voicing_threshold=0.6,
                f0_min=f0_min,
                f0_max=f0_max,
                time_step=0.01,
            )
            f0 = np.asarray(f0, dtype=np.float64)
            pad_size = (p_len - len(f0) + 1) // 2
            right = p_len - len(f0) - pad_size
            if pad_size > 0 or right > 0:
                f0 = np.pad(f0, (pad_size, right), mode="constant")
        elif f0_method == "rmvpe":
            if not hasattr(self, "model_rmvpe"):
                from runtime.models.rmvpe import load_rmvpe

                self.model_rmvpe = load_rmvpe()
            f0 = np.asarray(
                self.model_rmvpe.infer_from_audio(
                    np.asarray(x, dtype=np.float32), thred=0.03
                ),
                dtype=np.float64,
            )
        else:  # fcpe
            if not hasattr(self, "model_fcpe"):
                from runtime.models.fcpe import load_fcpe

                self.model_fcpe = load_fcpe()
            f0 = np.asarray(
                self.model_fcpe.infer(
                    np.asarray(x, dtype=np.float32),
                    sr=16000,
                    decoder_mode="local_argmax",
                    threshold=0.006,
                ),
                dtype=np.float64,
            )

        # UV 帧线性插值（全部为 0 时保持原样，避免 np.interp 空表异常）
        # RVC_INFER_KEEP_UV=1 时保留 uv=0（静音帧 f0 保持 0），用于
        # 验证"训练不插值 + 推理不插值"的一致性（2026-10-24 底噪实验）
        import os as _os_pipe
        _keep_uv = _os_pipe.environ.get("RVC_INFER_KEEP_UV", "0").strip() == "1"
        uv = f0 == 0
        if uv.any() and not _keep_uv:
            voiced_idx = np.where(~uv)[0]
            if voiced_idx.size:
                f0[uv] = np.interp(np.where(uv)[0], voiced_idx, f0[voiced_idx])
        f0 *= pow(2, f0_up_key / 12)
        if isinstance(range_adapt, dict) and (range_adapt.get("mode", "off") or "off").strip().lower() != "off":
            from runtime.range_adapt_runtime import adapt_f0 as _adapt_f0
            f0 = np.asarray(_adapt_f0(f0, **range_adapt), dtype=np.float64)
        f0bak = f0.astype(np.float32).copy()  # [p_len] f32
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
            f0_mel_max - f0_mel_min
        ) + 1
        f0_mel = np.clip(f0_mel, 1, 255)
        f0_coarse = np.rint(f0_mel).astype(np.int32)

        # === F0 后处理（可选，env 控制，默认关）===
        import os as _os_f0
        # RVC_F0_QUANTILE=1 启用：F0 分位数映射，把输入音域拉到甘城分布。
        # 只改 f0 通道，不改波形/共振峰。
        if _os_f0.environ.get("RVC_F0_QUANTILE", "0").strip() == "1":
            _q_path = _os_f0.environ.get("RVC_F0_QUANTILE_PATH", "")
            if _q_path and os.path.isfile(_q_path):
                _gan_q = np.load(_q_path).astype(np.float64)  # [101] 分位点
                f0bak = self._quantile_map_f0(f0bak, _gan_q)
                # 重算 f0_coarse（保持和 f0bak 一致）
                f0_mel2 = 1127 * np.log(1 + f0bak / 700)
                f0_mel2[f0_mel2 > 0] = (f0_mel2[f0_mel2 > 0] - f0_mel_min) * 254 / (
                    f0_mel_max - f0_mel_min
                ) + 1
                f0_mel2 = np.clip(f0_mel2, 1, 255)
                f0_coarse = np.rint(f0_mel2).astype(np.int32)

        # RVC_F0_SMOOTH=1 启用：平滑 f0 曲线，压颤音抖动，保持中位数。
        # 唱歌场景：不跑调（中位数不变），只压抖动和滑音粗糙度。
        if _os_f0.environ.get("RVC_F0_SMOOTH", "0").strip() == "1":
            f0bak = self._smooth_f0(f0bak)

        return f0_coarse, f0bak

    def _quantile_map_f0(self, f0bak, gan_q):
        """F0 分位数映射：把输入 f0 分布拉到甘城分布。

        Args:
            f0bak: [p_len] float32 f0 曲线（Hz）
            gan_q: [101] float64 甘城分位点表
        """
        f0 = np.asarray(f0bak, dtype=np.float64).copy()
        voiced = f0 > 0
        if voiced.sum() < 10:
            return f0bak

        src = f0[voiced]
        # 输入帧的经验分位 rank / n 映射到甘城分位表
        ranks = src.argsort().argsort() / max(1, len(src) - 1)
        idx = np.clip((ranks * (len(gan_q) - 1)).astype(int), 0, len(gan_q) - 1)
        out = gan_q[idx]
        # 限幅 ±12 半音（防过度拉伸）
        out = np.clip(out, src * 2**(-12/12), src * 2**(12/12))
        # 混合系数（env 控制，默认 1.0 全量映射）
        import os as _os_q
        alpha = float(_os_q.environ.get("RVC_F0_QUANTILE_ALPHA", "1.0"))
        out = (1 - alpha) * src + alpha * out
        f0[voiced] = out
        return f0.astype(np.float32)

    def _smooth_f0(self, f0bak, strength=0.7, sigma=6, max_shift_semitones=2.0):
        """F0 平滑：压颤音抖动，保持中位数，限制偏移范围。

        Args:
            f0bak: [p_len] float32 f0 曲线（Hz）
            strength: 0~1，平滑程度。0=不动，1=完全用平滑值
            sigma: 高斯核标准差（帧），越大越平滑
            max_shift_semitones: 最大偏移（半音），超过的部分被裁剪
        """
        import os as _os_f0
        _strength = float(_os_f0.environ.get("RVC_F0_SMOOTH_STRENGTH", str(strength)))
        _sigma = int(_os_f0.environ.get("RVC_F0_SMOOTH_SIGMA", str(sigma)))
        _max_semi = float(_os_f0.environ.get("RVC_F0_SMOOTH_MAX_SEMI", str(max_shift_semitones)))

        f0 = np.asarray(f0bak, dtype=np.float64).copy()
        voiced = f0 > 0
        if voiced.sum() < 10:
            return f0bak

        f0_v = f0[voiced].copy()
        median_v = float(np.median(f0_v))

        # 1. 边界延拓：首尾各复制 sigma*3 帧，避免零填充振铃
        pad_n = _sigma * 3
        f0_padded = np.concatenate([
            np.full(pad_n, f0_v[0]),
            f0_v,
            np.full(pad_n, f0_v[-1]),
        ])

        # 2. 高斯平滑（在延拓后的序列上）
        k = np.exp(-0.5 * (np.arange(-3*_sigma, 3*_sigma+1) / _sigma) ** 2)
        k = k / k.sum()
        f0_smooth_padded = np.convolve(f0_padded, k, mode="same")
        # 裁掉延拓部分
        f0_smooth = f0_smooth_padded[pad_n:pad_n + len(f0_v)]

        # 3. 保持中位数
        offset = median_v - np.median(f0_smooth)
        f0_smooth = f0_smooth + offset

        # 4. 限制偏移范围（半音）
        ratio = f0_smooth / np.maximum(f0_v, 1e-9)
        semitones = 12 * np.log2(np.maximum(ratio, 1e-9))
        semitones = np.clip(semitones, -_max_semi, _max_semi)
        ratio_clipped = 2 ** (semitones / 12)
        f0_smooth_clipped = f0_v * ratio_clipped

        # 5. 连续性约束：相邻帧比值超阈值时强制拉平
        # 唱歌旋律中相邻帧 f0 变化通常 < 1 个半音，超过 2 半音视为跳变
        max_jump_semi = float(_os_f0.environ.get("RVC_F0_SMOOTH_MAX_JUMP", "2.0"))
        if len(f0_smooth_clipped) > 1:
            for i in range(1, len(f0_smooth_clipped)):
                prev = f0_smooth_clipped[i-1]
                cur = f0_smooth_clipped[i]
                if prev > 0 and cur > 0:
                    jump = abs(12 * np.log2(cur / prev))
                    if jump > max_jump_semi:
                        # 限制到 max_jump_semi 内
                        direction = 1 if cur > prev else -1
                        f0_smooth_clipped[i] = prev * (2 ** (direction * max_jump_semi / 12))

        # 6. 混合
        f0_mixed = (1 - _strength) * f0_v + _strength * f0_smooth_clipped

        # 7. 再次对齐中位数
        offset2 = median_v - np.median(f0_mixed)
        f0_mixed = f0_mixed + offset2

        # 8. 安全裁剪
        f0_mixed = np.clip(f0_mixed, median_v * 0.5, median_v * 2.0)

        out = f0.copy()
        out[voiced] = f0_mixed.astype(np.float64)
        return out.astype(np.float32)

    # ------------------------------------------------------------------
    # vc（单块）
    # ------------------------------------------------------------------
    def _vc_prepare(self, model, sid, audio0, pitch, pitchf, times,
                    index, index_vectors, index_rate, version, protect,
                    feats=None, retrieval_mode="ivf", brute_mix=0.0,
                    pitch_aware=False, pitch_weight=0.1,
                    pitch_penalty_lambda=0.0, pitch_db_path=None,
                    pitch_db_shift_semitones=0.0,
                    retrieval_mode_v2="l2", n_segments=6,
                    temporal_expansion=False, temporal_window=1,
                    dynamic_index_rate=False, uv_index_rate=0.3,
                    source_ids_path=None, max_per_source=2, coarse_k=64):
        """P2：单块变声**准备**（feats → 检索混合 → 2× 插值 → pitchff 保护）。

        与 ``vc()`` 完全相同的准备段（数值逐位一致），但不执行
        ``net_g.infer`` —— 供 dec 多块批量路径先收集各块 dec 输入
        （块循环前统一 ``net_g.decode_batch``）。``times[0]`` 计入检索+
        插值耗时（与 vc() 语义一致）。

        返回 dict：
            feats   [1, P, D] float32（protect 后的最终 phone）
            pitch   [1, P] int64（已按 feats 帧数对齐）
            pitchf  [1, P] float32（同上；可能为 None）
            sid_arr [1] int64
        """
        audio0 = np.asarray(audio0, dtype=np.float32)
        if audio0.ndim == 2:  # double channels
            audio0 = audio0.mean(-1)
        assert audio0.ndim == 1, audio0.ndim

        t0 = ttime()
        if feats is None:
            # B5 修复（2026-09-23）：hubert 输入与官方正版 RVC 对齐——
            # 官方 infer/vc/pipeline.py 直接喂 raw 音频（do_normalize: false），
            # 不再做整段 LayerNorm（_normalize_for_hubert 曾导致特征相对偏差
            # 38%+，检索索引也是 raw 特征构建的，norm 特征整体错位）。
            with profile_stage("prepare.hubert_encode"):
                feats = model.encode(
                    audio0[None, :], version=_as_version(version)
                )  # [1, L, D]

        # === 实验 2：推理特征统计量归一化（env 控制，默认关）===
        # RVC_FEAT_NORM=1 时，把输入特征的 per-utterance mean/std 对齐到甘城全局统计量。
        # 目的：验证"一阶二阶统计量对齐"能否改善音色相似度。
        # 用法：python run.py --audio xxx.wav --model xxx --out xxx.wav
        #       env RVC_FEAT_NORM=1 时生效
        import os as _os_fn
        if _os_fn.environ.get("RVC_FEAT_NORM", "0").strip() == "1":
            _fn_mean_path = _os_fn.environ.get(
                "RVC_FEAT_NORM_MEAN",
                str(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_diag", "gan_feat_mean.npy")),
            )
            _fn_std_path = _os_fn.environ.get(
                "RVC_FEAT_NORM_STD",
                str(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_diag", "gan_feat_std.npy")),
            )
            if os.path.isfile(_fn_mean_path) and os.path.isfile(_fn_std_path):
                _gan_mean = np.load(_fn_mean_path).astype(np.float32)  # [D]
                _gan_std = np.load(_fn_std_path).astype(np.float32)    # [D]
                _src_mean = feats[0].mean(axis=0, keepdims=True)       # [1, D]
                _src_std = feats[0].std(axis=0, keepdims=True) + 1e-9  # [1, D]
                feats[0] = (feats[0] - _src_mean) / _src_std * _gan_std + _gan_mean
                feats[0] = feats[0].astype(np.float32)

        # === 前置层：条件 AdaIN（env RVC_PRESTAGE=1 时生效）===
        if _os_fn.environ.get("RVC_PRESTAGE", "0").strip() == "1":
            if not hasattr(self, "_prestage"):
                from runtime.prestage import PreStage
                _ps_dir = _os_fn.environ.get("RVC_PRESTAGE_STAT_DIR", "")
                if _ps_dir and os.path.isdir(_ps_dir):
                    self._prestage = PreStage(_ps_dir)
                else:
                    self._prestage = None
            if self._prestage is not None:
                _pf = np.asarray(pitchf, dtype=np.float32)[0] if pitchf is not None else np.zeros(feats.shape[1])
                feats[0] = self._prestage(feats[0], _pf)

        # === 线A方向1：Whitening-Coloring 协方差对齐（env RVC_WC=1 时生效）===
        if _os_fn.environ.get("RVC_WC", "0").strip() == "1":
            if not hasattr(self, "_wc"):
                from runtime.whitening_coloring import WhiteningColoring
                _wc_dir = _os_fn.environ.get("RVC_WC_STAT_DIR", "")
                if _wc_dir and os.path.isdir(_wc_dir):
                    try:
                        self._wc = WhiteningColoring(_wc_dir)
                    except Exception as _e:
                        print(f"[WC] 初始化失败: {_e}")
                        self._wc = None
                else:
                    self._wc = None
            if self._wc is not None:
                # === 线A F0 修正：WC 后把 F0 敏感维回退到 WC 前（env RVC_WC_F0FIX=1）===
                # 目的：WC 全局协方差对齐会把输出 F0 推高（输入A +33Hz/+1.6 半音），
                # 这里只把"F0 敏感维"（甘城 4 桶均值方差大的维）向原始特征回退，其余保留 WC。
                # 不设 RVC_WC_F0FIX = 完全原版行为。
                _f0fix_pre = None
                if _os_fn.environ.get("RVC_WC_F0FIX", "0").strip() == "1":
                    _f0fix_pre = feats[0].copy()
                # 传入 pitchf 让 WC 能识别静音帧（修复静音段电音跳声）
                _wc_pf = np.asarray(pitchf, dtype=np.float32)[0] if pitchf is not None else None
                feats[0] = self._wc(feats[0], _wc_pf)
                if _f0fix_pre is not None:
                    if not hasattr(self, "_wc_f0fix"):
                        from runtime.wc_f0_correct import WC_F0Correct
                        try:
                            self._wc_f0fix = WC_F0Correct.from_env(_os_fn.environ)
                        except Exception as _e:
                            print(f"[WC_F0FIX] 初始化失败: {_e}")
                            self._wc_f0fix = None
                    if getattr(self, "_wc_f0fix", None) is not None:
                        try:
                            feats[0] = self._wc_f0fix(feats[0], _f0fix_pre, pitchf)
                        except Exception as _e:
                            print(f"[WC_F0FIX] 应用失败: {_e}")

        # === 线A方向2：输入侧风格迁移候选（env RVC_STYLE_MODE 时生效）===
        # mode: codebook / hist / ref，互斥；不设 = 原版行为
        _style_mode = _os_fn.environ.get("RVC_STYLE_MODE", "").strip().lower()
        if _style_mode:
            if not hasattr(self, "_style"):
                from runtime.input_style import build_styler
                try:
                    self._style = build_styler(_style_mode, _os_fn.environ)
                except Exception as _e:
                    print(f"[Style] 初始化失败: {_e}")
                    self._style = None
            if getattr(self, "_style", None) is not None:
                try:
                    feats[0] = self._style(feats[0])
                except Exception as _e:
                    print(f"[Style] 应用失败: {_e}")

        # === 线A方向3：反向思维——最小干预式输入修正（env RVC_REV 时生效）===
        # 三个候选（topdim / pca_res / svd_e），互斥；不设 = 原版行为
        _rev_mode = _os_fn.environ.get("RVC_REV", "").strip().lower()
        if _rev_mode:
            if not hasattr(self, "_rev"):
                from runtime.reverse_intervention import build_reverse
                try:
                    self._rev = build_reverse(_rev_mode, _os_fn.environ)
                except Exception as _e:
                    print(f"[Rev] 初始化失败: {_e}")
                    self._rev = None
            if getattr(self, "_rev", None) is not None:
                try:
                    feats[0] = self._rev(feats[0])
                except Exception as _e:
                    print(f"[Rev] 应用失败: {_e}")

        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = feats.copy()

        _t_ret = ttime()
        if index is not None and index_rate != 0 and index.ntotal > 0:
            npy = np.asarray(feats[0], dtype=np.float32)  # [L, D]
            # ---- P3：769 维（768 hubert + 1 pitch）索引的检索 query ----
            # 索引维度为 769 且 pitch_aware=True 时，query 追加一维 pitch 嵌入
            # log(1 + f0/700) * (sqrt(768)*pitch_weight)（与训练侧归一化一致）；
            # 检索结果只取前 768 维参与加权混合，feats 仍是 768 维。
            qry = npy
            n_feat = npy.shape[1]
            if pitch_aware and pitchf is not None and n_feat == 768:
                idx_dim = None
                if index_vectors is not None:
                    idx_dim = int(index_vectors.shape[1])
                else:
                    _full_chk = getattr(index, "_vectors", None)
                    if _full_chk is not None:
                        idx_dim = int(_full_chk.shape[1])
                if idx_dim == 769:
                    pf_a = np.asarray(pitchf, dtype=np.float32)[0]  # [P]
                    n = npy.shape[0]
                    m = pf_a.shape[0]
                    if m != n:
                        if m == 0:
                            pf_a = np.zeros(n, dtype=np.float32)
                        elif m < n:
                            pf_a = np.concatenate(
                                [pf_a, np.repeat(pf_a[-1:], n - m)]
                            )
                        else:
                            pf_a = pf_a[:n]
                    p_emb = np.log1p(pf_a / 700.0) * (
                        np.sqrt(768.0) * float(pitch_weight)
                    )
                    qry = np.concatenate([npy, p_emb[:, None]], axis=1)  # [L, 769]
            if temporal_expansion and int(temporal_window or 0) > 0:
                qry = _temporal_expand_query(qry, int(temporal_window))
            # ---- 双检索路径（B4）：IVF 近似（对齐 faiss）与全量暴力 ----
            # retrieval_mode: "ivf"（默认，正版语义）| "brute"（暴力为主）
            # brute_mix: 0~1，把另一路检索结果按比例混入主结果
            #  （mode=ivf 时 mix 混入暴力结果；mode=brute 时 mix 混入 IVF 结果）。
            ivf_blend = None   # IVF 近似检索的加权混合特征
            brute_blend = None  # 全量暴力检索的加权混合特征
            # ---- λ·Δpitch 音高惩罚（可选）：索引不存 f0，db 侧 f0 由外部
            # .npy（pitch_db_path，[N] Hz，行序=索引行序）提供。仅对纯 L2
            # 暴力检索生效；769 维索引已含音高维，无需重复；IVF 严格桶
            # 检索无音高惩罚实现 → 显式报错而非静默忽略。
            lam = float(pitch_penalty_lambda or 0.0)
            db_pitch = None
            q_pitch = None
            if lam > 0.0:
                if getattr(index, "vectors_by_rows", None) is not None and index_vectors is None:
                    raise NotImplementedError(
                        "pitch_penalty_lambda 暂只支持全量暴力检索（.npz "
                        "FeatureIndex）；IVF 倒排桶检索尚无音高惩罚实现，"
                        "请改用 .npz 索引或将 pitch_penalty_lambda 设为 0。")
                if qry.shape[1] != 768:
                    raise ValueError(
                        "pitch_penalty_lambda > 0 只适用于 768 维索引"
                        "（当前 query 维度 %d：769 维索引已含音高维，无需重复惩罚）"
                        % qry.shape[1])
                if pitchf is None:
                    raise ValueError("pitch_penalty_lambda > 0 需要 pitchf（f0）")
                if not pitch_db_path:
                    raise ValueError(
                        "pitch_penalty_lambda > 0 时必须提供 pitch_db_path"
                        "（索引不存 f0，需外部 [N] 维 f0 .npy）")
                db_pitch = _load_pitch_db(
                    pitch_db_path, int(index.ntotal),
                    shift_semitones=pitch_db_shift_semitones)
                q_pitch = _align_pitch_frames(
                    np.asarray(pitchf, dtype=np.float32)[0], qry.shape[0])
            if getattr(index, "vectors_by_rows", None) is not None and index_vectors is None:
                # IVFIndex：严格逐行桶检索（对齐 faiss nprobe 语义，B4）
                ivf_score, ivf_ix = _ivf_strict_search(index, qry, k=_K_SEARCH)
                ivf_blk = index.vectors_by_rows(ivf_ix)
                if ivf_blk.shape[-1] != n_feat:
                    ivf_blk = ivf_blk[..., :n_feat]
                w = np.square(1.0 / ivf_score)
                w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
                ivf_blend = np.sum(ivf_blk * w[:, :, None], axis=1)
                # 暴力路径所需全量向量：IVFIndex 内部全量存储
                if retrieval_mode == "brute" or brute_mix > 0:
                    full = getattr(index, "_vectors", None)
                    if full is not None:
                        if db_pitch is not None:
                            sc, ix = _search_l2_penalized(
                                qry, full, q_pitch, db_pitch, lam, _K_SEARCH)
                        else:
                            sc, ix = search_l2(qry, full, k=_K_SEARCH)
                        blk = full[ix]
                        if blk.shape[-1] != n_feat:
                            blk = blk[..., :n_feat]
                        w = np.square(1.0 / sc)
                        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
                        brute_blend = np.sum(blk * w[:, :, None], axis=1)
            elif index_vectors is not None:
                # FeatureIndex：全量暴力（原语义）
                # ---- 新检索模式（retrieval_mode_v2）----
                # "l2": 原 L2 + 可选 λΔpitch（默认，旧行为）
                # "residual": 残差化检索（扣掉音高能解释的特征部分）
                # "conditional_whiten": 条件马氏（按音高分段，段内白化）
                _mode_v2 = str(retrieval_mode_v2 or "l2")
                if _mode_v2 in ("combined_residual",
                                "combined_conditional_whiten"):
                    # 融合检索：距离空间（残差/条件白化）粗排 top-coarse_k，
                    # 再做同源约束（每源最多 max_per_source 帧）。
                    if q_pitch is None or db_pitch is None:
                        if not pitch_db_path:
                            raise ValueError(
                                "retrieval_mode_v2=%r 需要 pitch_db_path" % _mode_v2)
                        db_pitch = _load_pitch_db(
                            pitch_db_path, int(index.ntotal),
                            shift_semitones=pitch_db_shift_semitones)
                        q_pitch = _align_pitch_frames(
                            np.asarray(pitchf, dtype=np.float32)[0],
                            qry.shape[0]) if pitchf is not None else None
                    if q_pitch is None:
                        raise ValueError(
                            "retrieval_mode_v2=%r 需要 pitchf" % _mode_v2)
                    if not source_ids_path:
                        raise ValueError(
                            "retrieval_mode_v2=%r 需要 source_ids_path" % _mode_v2)
                    _sid_db = _load_source_ids(
                        source_ids_path, int(index.ntotal))
                    _cm = ("conditional_whiten"
                           if _mode_v2.endswith("conditional_whiten")
                           else "residual")
                    sc, ix = search_l2_combined(
                        qry, index_vectors, q_pitch, db_pitch, _sid_db,
                        k=_K_SEARCH, mode=_cm,
                        max_per_source=int(max_per_source),
                        coarse_k=int(coarse_k), n_segments=int(n_segments))
                elif _mode_v2 == "residual":
                    if q_pitch is None or db_pitch is None:
                        if not pitch_db_path:
                            raise ValueError(
                                "retrieval_mode_v2='residual' 需要 pitch_db_path")
                        db_pitch = _load_pitch_db(
                            pitch_db_path, int(index.ntotal),
                            shift_semitones=pitch_db_shift_semitones)
                        q_pitch = _align_pitch_frames(
                            np.asarray(pitchf, dtype=np.float32)[0], qry.shape[0]) if pitchf is not None else None
                    if q_pitch is None:
                        raise ValueError("retrieval_mode_v2='residual' 需要 pitchf")
                    sc, ix = search_l2_residual(
                        qry, index_vectors, q_pitch, db_pitch, k=_K_SEARCH)
                elif _mode_v2 == "conditional_whiten":
                    if q_pitch is None or db_pitch is None:
                        if not pitch_db_path:
                            raise ValueError(
                                "retrieval_mode_v2='conditional_whiten' 需要 pitch_db_path")
                        db_pitch = _load_pitch_db(
                            pitch_db_path, int(index.ntotal),
                            shift_semitones=pitch_db_shift_semitones)
                        q_pitch = _align_pitch_frames(
                            np.asarray(pitchf, dtype=np.float32)[0], qry.shape[0]) if pitchf is not None else None
                    if q_pitch is None:
                        raise ValueError("retrieval_mode_v2='conditional_whiten' 需要 pitchf")
                    sc, ix = search_l2_with_conditional_whiten(
                        qry, index_vectors, q_pitch, db_pitch,
                        k=_K_SEARCH, n_segments=int(n_segments))
                elif db_pitch is not None:
                    sc, ix = _search_l2_penalized(
                        qry, index_vectors, q_pitch, db_pitch, lam, _K_SEARCH)
                else:
                    sc, ix = search_l2(qry, index_vectors, k=_K_SEARCH)
                blk = index_vectors[ix]
                if blk.shape[-1] != n_feat:
                    blk = blk[..., :n_feat]
                w = np.square(1.0 / sc)
                w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
                brute_blend = np.sum(blk * w[:, :, None], axis=1)
                if retrieval_mode == "ivf" and brute_mix == 0:
                    ivf_blend = brute_blend  # 无 IVF 结构时等价退化
            if brute_blend is None:
                brute_blend = ivf_blend
            if ivf_blend is None:
                ivf_blend = brute_blend
            blend = None
            if retrieval_mode == "brute":
                blend = (1.0 - brute_mix) * brute_blend + brute_mix * ivf_blend
            else:
                blend = (1.0 - brute_mix) * ivf_blend + brute_mix * brute_blend
            if blend is not None:
                if dynamic_index_rate and pitchf is not None:
                    # 方向1：逐帧动态 index_rate —— 浊音帧（pitchf > 50Hz，
                    # 与 get_f0 的 f0_min 一致）用 index_rate，清音/静音帧用
                    # uv_index_rate（减少检索特征注入，抑制清音处的音色污染）。
                    # pitchf 尾部补齐/裁剪到检索帧数 L（与 769 维 query 同一策略）。
                    pf_a = _align_pitch_frames(
                        np.asarray(pitchf, dtype=np.float32)[0], qry.shape[0]
                    )
                    ir_t = np.where(
                        pf_a > 50.0, float(index_rate), float(uv_index_rate)
                    ).astype(np.float32)  # [L]
                    ir_c = ir_t[None, :, None]  # [1, L, 1]
                    feats = blend[None, :, :] * ir_c + feats * (1.0 - ir_c)
                else:
                    feats = (
                        blend[None, :, :] * index_rate + feats * (1 - index_rate)
                    )

        _prof_add("prepare.retrieval", ttime() - _t_ret)
        _t_up = ttime()
        with profile_stage("prepare.upsample2x"):
            feats = interpolate_linear(feats.transpose(0, 2, 1), scale_factor=2).transpose(
                0, 2, 1
            )
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = interpolate_linear(
                feats0.transpose(0, 2, 1), scale_factor=2
            ).transpose(0, 2, 1)
        t1 = ttime()

        p_len = audio0.shape[0] // self.window
        if feats.shape[1] < p_len:
            p_len = feats.shape[1]
        # 统一帧对齐：pitch/pitchf 与 feats 差 ±1-2 帧时尾部补齐/裁剪
        # （hubert 块音频含 window 重叠，pitch 切片不含——取整差产生的离散）
        if pitch is not None and pitchf is not None:
            n = feats.shape[1]
            m = pitch.shape[1]
            if m != n:
                if m < n:
                    tail_p = np.repeat(pitch[:, -1:], n - m, axis=1)
                    tail_f = np.repeat(pitchf[:, -1:], n - m, axis=1)
                    pitch = np.concatenate([pitch, tail_p], axis=1)
                    pitchf = np.concatenate([pitchf, tail_f], axis=1)
                else:
                    pitch = pitch[:, :n]
                    pitchf = pitchf[:, :n]

        if protect < 0.5 and pitch is not None and pitchf is not None:
            # 帧对齐：hubert feats 帧数（块音频含 window 重叠）与 pitchf 切片
            # 可能差 ±1-2 帧（window 取整）；补齐/裁剪后再广播。
            n_f = feats.shape[1]
            n_p = pitchf.shape[1]
            if n_p != n_f:
                if n_p < n_f:
                    tail = np.repeat(pitchf[:, -1:], n_f - n_p, axis=1)
                    pitchf = np.concatenate([pitchf, tail], axis=1)
                else:
                    pitchf = pitchf[:, :n_f]
            pitchff = pitchf.copy()
            pitchff[pitchf > 0] = 1
            pitchff[pitchf < 1] = protect
            pitchff = pitchff[:, :, None]  # [1, P, 1]
            feats = feats * pitchff + feats0 * (1 - pitchff)

        sid_arr = np.asarray([sid], dtype=np.int64)
        times[0] += t1 - t0
        _prof_add("prepare.tail(protect+align)", t1 - _t_up)
        return {"feats": feats, "pitch": pitch, "pitchf": pitchf, "sid_arr": sid_arr}

    def vc(
        self,
        model,
        net_g,
        sid,
        audio0,
        pitch,
        pitchf,
        times,
        index,
        index_vectors,
        index_rate,
        version,
        protect,
        feats=None,
        retrieval_mode="ivf",
        brute_mix=0.0,
        pitch_aware=False,
        pitch_weight=0.1,
        pitch_penalty_lambda=0.0,
        pitch_db_path=None,
        pitch_db_shift_semitones=0.0,
        temporal_expansion=False,
        temporal_window=1,
        dynamic_index_rate=False,
        uv_index_rate=0.3,
        retrieval_mode_v2="l2",
        n_segments=6,
        source_ids_path=None,
        max_per_source=2,
        coarse_k=64,
        range_adapt=None,
    ):
        """单块变声（原版 pipeline.py 141-253 行）。

        流程：
            1. audio0（16k f32，块音频）→ 整段 LayerNorm → hubert encode
               → [1, L, D]（v1: 256d，v2: 768d）
               —— P2：``feats`` 非 None 时跳过 encode，直接用调用方预取的
               批量特征（块循环前所有块一次 ``model.encode_batch``），
               检索/插值/dec 仍逐块。
            2. ``protect < 0.5`` 且存在 f0：备份纯 hubert 特征 feats0
            3. 检索混合（index/index_vectors 有效且 index_rate != 0）：
               ``search_l2(npy, vectors, k=8)``；w = (1/score)^2 行归一；
               ``npy = sum(vectors[ix] * w[...,None])``；
               ``feats = npy*index_rate + feats*(1-index_rate)``
            4. 2× 线性插值（20ms→10ms 帧），feats0 同样插值
            5. ``p_len = min(audio0_len//window, feats_len)``，pitch/pitchf
               截断对齐
            6. pitchff 保护掩码（原版 211-216 行）：pitchff 由 pitchf 生成，
               ``pitchff[pitchf>0]=1``、``pitchff[pitchf<1]=protect``，
               ``feats = feats*pitchff + feats0*(1-pitchff)``（pitchff [1,P,1]）
            7. ``net_g.infer(phone=feats, pitch, nsff0=pitchf, sid)``
               → 返回 ``[480P]`` f32 波形（未裁剪 t_pad，由调用方裁剪）

        pitch/pitchf 约定 [1, P] numpy（int64 / float32）。
        index 为 FeatureIndex/IVFIndex 或 None；index_vectors 为 [N, D] f32
        （FeatureIndex 由 _resolve_index 物化；IVFIndex 传 None，检索走
        index.search + index.vectors_by_rows，见 _resolve_index）。
        """
        with profile_stage("vc.host_prepare"):
            prep = self._vc_prepare(
                model, sid, audio0, pitch, pitchf, times, index, index_vectors,
                index_rate, version, protect, feats=feats,
                retrieval_mode=retrieval_mode, brute_mix=brute_mix,
                pitch_aware=pitch_aware, pitch_weight=pitch_weight,
                pitch_penalty_lambda=pitch_penalty_lambda,
                pitch_db_path=pitch_db_path,
                pitch_db_shift_semitones=pitch_db_shift_semitones,
                temporal_expansion=temporal_expansion,
                temporal_window=temporal_window,
                dynamic_index_rate=dynamic_index_rate,
                uv_index_rate=uv_index_rate,
                retrieval_mode_v2=retrieval_mode_v2,
                n_segments=n_segments,
                source_ids_path=source_ids_path,
                max_per_source=max_per_source,
                coarse_k=coarse_k,
            )
        if prep["pitch"] is None or prep["pitchf"] is None:
            raise NotImplementedError(
                "本项目仅支持 f0 引导模型（if_f0=True）；"
                "nono 变体（无 f0 输入）不在本移植范围"
            )
        t1 = ttime()
        # perf(P1) 数据流改造：vulkan 后端下把最终 feats 上传为 GPU 常驻
        # buffer，vits 第一层 emb_phone matmul 直接消费该 buffer（不再
        # 重复上传 feats），推理期间中间张量驻留显存；numpy 后端恒为
        # None，行为与原来完全一致。
        feats_pb = None
        try:
            feats_pb = _persist_feats_gpu(prep["feats"])
            with profile_stage("vc.net_g.infer"):
                audio1 = net_g.infer(
                    np.asarray(prep["feats"], dtype=np.float32),
                    prep["pitch"],
                    prep["pitchf"],
                    prep["sid_arr"],
                    phone_gpu=feats_pb,
                )[0, 0]
        finally:
            if feats_pb is not None:
                feats_pb.free()
        t2 = ttime()
        audio1 = np.asarray(audio1, dtype=np.float32).flatten()
        times[2] += t2 - t1
        return audio1

    # ------------------------------------------------------------------
    # pipeline（主流程）
    # ------------------------------------------------------------------
    def pipeline(
        self,
        model,
        net_g,
        sid,
        audio,
        times,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        if_f0,
        tgt_sr,
        resample_sr,
        rms_mix_rate,
        version,
        protect,
        progress_cb=None,
        slice_length=0,
        retrieval_mode="ivf",
        brute_mix=0.0,
        pitch_aware=False,
        pitch_weight=0.1,
        pitch_penalty_lambda=0.0,
        pitch_db_path=None,
        pitch_db_shift_semitones=0.0,
        temporal_expansion=False,
        temporal_window=1,
        dynamic_index_rate=False,
        uv_index_rate=0.3,
        retrieval_mode_v2="l2",
        n_segments=6,
        source_ids_path=None,
        max_per_source=2,
        coarse_k=64,
        range_adapt=None,
    ):
        """离线全流程（原版 pipeline.py 255-410 行）。

        1. 索引解析：file_index 为 FeatureIndex/IVFIndex 实例 → 直接使用；
           为 .npz/.ivf.npz 路径字符串（按后缀分派）→ 懒加载缓存；None/"" →
           无索引。
        2. 高通滤波 butter(5, 48Hz) + filtfilt（原版 286 行）。
        3. 静音/长音切分（原版 287-301 行，细节一致）：
           - window//2=80 点 reflect pad；
           - 总长（pad 后）> t_max 才切分（t_max 可被 ``slice_length`` 秒数
             覆盖，用于"切分长度"滑块）；
           - 滑动 160 点绝对能量和 ``audio_sum[j] = sum_i |pad[j+i]|``；
           - 每 ``t_center`` 取 ``audio_sum[t-t_query : t+t_query]`` 最小
             能量位置为切点（含越界截断，与原版 numpy 行为一致）。
        4. 分块（原版 302-394 行）：整段 audio reflect pad t_pad 后整体
           get_f0；每块 ``audio_pad[s : t+t_pad2+window]``，pitch/pitchf
           切片 ``[s//window : (t+t_pad2)//window]``，vc 输出裁剪
           ``[t_pad_tgt : -t_pad_tgt]`` 后拼接。P2：可选多块并行——默认
           严格串行（行为/性能与原来完全一致）；设 ``RVC_BATCH_PARALLEL``
           为 >=1 的整数时块循环走线程池（块间独立：f0 全局一次，各块
           只读共享 pitch 切片；并行 = 同一代码路径多线程，输出与串行
           逐位一致）。150s 实测并行因 GPU 批次提交引擎锁争用不如串行，
           故默认关闭、供 CPU 侧较重的场景按需开启。
           P2（多块批量 encode）：块循环前把所有块音频一次性
           ``model.encode_batch``（hubert 多块批量、GPU 一次 encode，数值
           与逐块逐位一致），各块 vc() 用预取特征继续检索/插值/dec（dec
           仍逐块）。开关 ``RVC_HUBERT_BATCH_N``：0（默认）全部块一批，
           >0 按该值分批；单块 / numpy 后端 / 异常自动回退逐块 encode。
           每完成一块调用 ``progress_cb(done, total, msg)``（并行时按完成
           顺序推进，回调在主线程串行执行）。
        5. 后处理（原版 395-406 行）：rms_mix_rate != 1 时
           ``change_rms(audio, audio_opt, 16000, tgt_sr, rate)``；
           ``tgt_sr != resample_sr >= 16000`` 时重采样；峰值归一 0.99 → int16。
        返回 ``(tgt_sr, audio_int16)``。
        """
        _t_pipe = ttime()
        index, index_vectors = self._resolve_index(file_index, index_rate)
        if slice_length is None:
            slice_length = 0
        t_max = self.t_max
        try:
            slice_length = float(slice_length)
        except (TypeError, ValueError):
            slice_length = 0
        if slice_length > 0:
            t_max = int(slice_length * self.sr)

        with profile_stage("preprocess(hp+split)"):
            audio = np.asarray(audio, dtype=np.float32)
            audio = signal.filtfilt(_BH, _AH, audio)

        # --- 静音/长音切分 ---
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")
        opt_ts = []
        if audio_pad.shape[0] > t_max:
            # 切割步进 = min(t_center, t_max)：slice_length 传小时（如 10s）
            # 切割间隔随之变小 → 每块 hubert attention（O(T²)）大幅加速。
            step = min(self.t_center, t_max)
            # 滑动窗口绝对能量和 = Σ_i |audio_pad[i+j]|：abs 对每个切片
            # 逐元素独立，先对整个 pad 求一次绝对值（结果与逐切片相同，
            # 逐位一致），再逐窗累加 —— 省 160 次重复 abs 计算。
            ap_abs = np.abs(audio_pad)
            audio_sum = np.zeros_like(audio)
            for i in range(self.window):
                audio_sum += ap_abs[i : i - self.window]
            for t in range(step, audio.shape[0], step):
                lo = max(0, t - self.t_query)
                hi = min(audio_sum.shape[0], t + self.t_query)
                seg = audio_sum[lo:hi]
                if seg.size == 0:
                    continue  # 窗口越界（短音频/小 slice_length）时跳过
                opt_ts.append(
                    lo
                    + int(np.where(seg == seg.min())[0][0])
                )

        # --- 分块 f0（与 dec 块边界一致；每块 T 小 → rmvpe BiGRU 逐帧快 ~15 倍）---
        # 对齐原版语义：pitch 对应 **audio_pad**（含 t_pad 两侧 pad）的帧序列，
        # dec 块切片 [s//win:(t+t_pad2)//win] 直接按 audio_pad 索引取用。
        s = 0
        t1 = ttime()
        pitch, pitchf = None, None
        if if_f0:
            audio_pad_f0 = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
            seg_pts = [0] + [o + self.t_pad for o in opt_ts] + [audio_pad_f0.shape[0]]
            pitch_parts, pitchf_parts = [], []
            for si in range(len(seg_pts) - 1):
                ap = seg_pts[si]
                bp = seg_pts[si + 1]
                b = min(bp + self.t_pad2 + self.window, audio_pad_f0.shape[0])
                seg_pad = audio_pad_f0[ap:b]
                p_len_seg = seg_pad.shape[0] // self.window
                with profile_stage("f0.rmvpe/pool"):
                    pi, pfi = self.get_f0(seg_pad, p_len_seg, f0_up_key, f0_method, range_adapt=range_adapt)
                core_n = max(1, (bp - ap) // self.window)
                pitch_parts.append(pi[:core_n])
                pitchf_parts.append(pfi[:core_n])
            pitch = np.concatenate(pitch_parts)
            pitchf = np.concatenate(pitchf_parts)
            pitchf = pitchf.astype(np.float32)
            pitch = pitch[None, :]  # [1, P] int32
            pitchf = pitchf[None, :]  # [1, P] f32
        t2 = ttime()
        times[1] += t2 - t1
        _prof_add("f0(get_f0)", t2 - t1)
        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")

        # --- 分块合成（P2：多块并行）---
        # 块间完全独立：f0 已在块循环前全局一次提取（pitch/pitchf 为整段
        # audio_pad 的帧序列，各块只读共享切片）；hubert encode / 检索混合 /
        # interpolate / dec 各块互不依赖。用线程池并行执行各块 vc()，结果按
        # 块序收集拼接——并行 = 同一代码路径多线程，输出与串行**逐位一致**。
        # 线程安全：模型对象（hubert/vits）推理只读；vulkan_ops 单算子经
        # ctx._lock、BatchRunner 批次生命周期经引擎级锁串行化（GPU 提交
        # 串行），CPU 侧（检索/interpolate/numpy）跨线程并行。
        # 默认严格串行（RVC_BATCH_PARALLEL 未设/<=0 → 1 worker：单块与多块
        # 均零线程开销、与原实现逐位一致）；显式设 >=1 才启用线程池并行。
        total_chunks = len(opt_ts) + 1
        done_chunks = 0
        if progress_cb is not None:
            progress_cb(done_chunks, total_chunks, "切分完成，共 %d 块" % total_chunks)

        # 预计算块边界（与原串行循环逐位一致：切点先 floor 到 window 对齐）
        bounds = []  # (s, e)；e=None 表示最后一块（audio_pad[s:]）
        s = 0
        for t in opt_ts:
            t = t // self.window * self.window
            bounds.append((s, t))
            s = t
        bounds.append((s, None))

        # --- P2：块循环前一次性批量 hubert encode（多块一次 GPU batch）---
        # 所有块音频先全部 encode（hubert 多块批量，块间独立、长度可不等，
        # 引擎 dispatch 上限内单组 GPU 驻留），每块再取自己的特征行继续
        # 检索/插值/dec（dec 仍逐块 —— dec 的 batch 化是另一阶段）。
        # 开关：RVC_HUBERT_BATCH_N=0（默认）全部块一批；>0 按该值分批。
        # 单块 / numpy 后端 / 异常 → 不预取，vc() 内逐块 encode（行为与
        # 原来完全一致，数值逐位一致：batch 路径与逐块同 kernel 同参数）。
        blk_feats = None
        if len(bounds) > 1 and _hubert_batch_ok():
            blk_audios, blk_idx = [], []
            for idx, (s0, e0) in enumerate(bounds):
                audio_blk = (
                    audio_pad[s0:]
                    if e0 is None
                    else audio_pad[s0 : e0 + self.t_pad2 + self.window]
                )
                if audio_blk.shape[0] < self.window * 10:
                    continue  # 空/过短块（与 run_block 同一跳过条件）
                blk_audios.append(audio_blk[None, :])  # B5：raw 输入对齐官方
                blk_idx.append(idx)
            if blk_audios:
                try:
                    # VkFailed 修复：块数>6 自动分批（_hubert_batch_group_n），
                    # 345s≈10 块分 2 批减半 GPU 驻留；显式 RVC_HUBERT_BATCH_N 优先。
                    N = _hubert_batch_group_n(len(blk_audios))
                    feats_all = []
                    for g in range(0, len(blk_audios), N):
                        feats_all.extend(
                            model.encode_batch(
                                blk_audios[g : g + N],
                                version=_as_version(version),
                            )
                        )
                    blk_feats = dict(zip(blk_idx, feats_all))
                except Exception:  # noqa: BLE001  # 异常 → 回退逐块 encode
                    blk_feats = None

        # --- P2：块循环前一次性 dec 批量（所有片段一起送入声码器）---
        # 各块先"准备 dec 输入"（enc_p+flow+相位预推进，逐块——轻量 numpy/
        # 单算子），再统一 ``net_g.decode_batch`` 合并 GPU 批量（GeneratorNSF
        # 多块无 padding 按块展开，见 runtime/models/vits.py _dec_batch_forward；
        # 数值与逐块 infer 逐位一致：dec 输入逐位相同 + 同 kernel 同参数）。
        # 开关 RVC_DEC_BATCH_N：未设置/0（默认）关（dec 仍逐块，行为与现状
        # 完全一致）；>0 启用并按该值分批 decode。任一异常 → 整体回退逐块。
        blk_waves = None
        dec_batch_on = (
            len(bounds) > 1
            and _dec_batch_ok()
            and hasattr(net_g, "decode_batch")
            and hasattr(net_g, "prep_dec")
            and _dec_batch_n() > 0
        )
        if dec_batch_on:
            blk_waves = {}
            try:
                preps = []  # (idx, prep_dict)
                for idx, (s0, e0) in enumerate(bounds):
                    if e0 is None:
                        audio_blk = audio_pad[s0:]
                        p = pitch[:, s0 // self.window :] if if_f0 else None
                        pf = pitchf[:, s0 // self.window :] if if_f0 else None
                    else:
                        audio_blk = audio_pad[s0 : e0 + self.t_pad2 + self.window]
                        p = (
                            pitch[:, s0 // self.window : (e0 + self.t_pad2) // self.window]
                            if if_f0
                            else None
                        )
                        pf = (
                            pitchf[:, s0 // self.window : (e0 + self.t_pad2) // self.window]
                            if if_f0
                            else None
                        )
                    if audio_blk.shape[0] < self.window * 10:
                        continue  # 空/过短块（与 run_block 同一跳过条件）
                    if p is None or pf is None:
                        continue  # 非 f0（不在本移植范围）→ 该块走逐块 vc()
                    prep0 = self._vc_prepare(
                        model, sid, audio_blk, p, pf, times,
                        index, index_vectors, index_rate, version, protect,
                        feats=(blk_feats.get(idx) if blk_feats is not None else None),
                        retrieval_mode=retrieval_mode, brute_mix=brute_mix,
                        pitch_aware=pitch_aware, pitch_weight=pitch_weight,
                        pitch_penalty_lambda=pitch_penalty_lambda,
                        pitch_db_path=pitch_db_path,
                        pitch_db_shift_semitones=pitch_db_shift_semitones,
                        temporal_expansion=temporal_expansion,
                        temporal_window=temporal_window,
                        dynamic_index_rate=dynamic_index_rate,
                        uv_index_rate=uv_index_rate,
                        retrieval_mode_v2=retrieval_mode_v2,
                        n_segments=n_segments,
                        source_ids_path=source_ids_path,
                        max_per_source=max_per_source,
                        coarse_k=coarse_k,
                    )
                    # 全量 dec 语义（skip_head=None）：与逐块 vc() 的 infer 输入
                    # 完全一致（z 全段 + 全量 cumsum 相位）→ 批量与逐块逐位一致。
                    # （partial skip_head 语义的目标段与全量裁剪存在 T52 既有
                    # 近似差异，不用于批量路径。）
                    feats_pb = None
                    try:
                        feats_pb = _persist_feats_gpu(prep0["feats"])
                        prep = net_g.prep_dec(
                            prep0["feats"], prep0["pitch"], prep0["pitchf"],
                            prep0["sid_arr"], phone_gpu=feats_pb,
                        )
                    finally:
                        if feats_pb is not None:
                            feats_pb.free()
                    preps.append((idx, prep))
                N = _dec_batch_n()
                for g in range(0, len(preps), N):
                    grp = preps[g : g + N]
                    waves = net_g.decode_batch([pp for _, pp in grp])
                    for (idx, _pp), wv in zip(grp, waves):
                        # decode_batch 输出整块波形 [1,1,480P]（s0=0,n_out=P*480）
                        blk_waves[idx] = np.asarray(wv, dtype=np.float32).flatten()
            except Exception:  # noqa: BLE001  # 批量路径异常 → 回退逐块 vc()
                blk_waves = None

        def run_block(idx, s0, e0, blk_times):
            """单块 vc()：与串行路径完全相同的切片与调用（blk_times 线程局部）。"""
            if e0 is None:
                audio_blk = audio_pad[s0:]
                p = pitch[:, s0 // self.window :] if if_f0 else None
                pf = pitchf[:, s0 // self.window :] if if_f0 else None
            else:
                audio_blk = audio_pad[s0 : e0 + self.t_pad2 + self.window]
                p = (
                    pitch[:, s0 // self.window : (e0 + self.t_pad2) // self.window]
                    if if_f0
                    else None
                )
                pf = (
                    pitchf[:, s0 // self.window : (e0 + self.t_pad2) // self.window]
                    if if_f0
                    else None
                )
            if audio_blk.shape[0] < self.window * 10:
                # 空/过短块（切割点与末尾对齐的 0 长度段，或极短段导致
                # hubert conv 下采样后 oL=0）：跳过，避免崩溃（小块场景实测）。
                return None
            if blk_waves is not None and idx in blk_waves:
                # P2：dec 批量路径 —— 波形已在块循环前合并解码（整块
                # [480P]），与逐块 vc() 输出逐位一致，此处同逐块裁剪 t_pad。
                return blk_waves[idx][self.t_pad_tgt : -self.t_pad_tgt]
            out = self.vc(
                model,
                net_g,
                sid,
                audio_blk,
                p,
                pf,
                blk_times,
                index,
                index_vectors,
                index_rate,
                version,
                protect,
                feats=(blk_feats.get(idx) if blk_feats is not None else None),
                retrieval_mode=retrieval_mode,
                brute_mix=brute_mix,
                pitch_aware=pitch_aware,
                pitch_weight=pitch_weight,
                pitch_penalty_lambda=pitch_penalty_lambda,
                pitch_db_path=pitch_db_path,
                pitch_db_shift_semitones=pitch_db_shift_semitones,
                temporal_expansion=temporal_expansion,
                temporal_window=temporal_window,
                dynamic_index_rate=dynamic_index_rate,
                uv_index_rate=uv_index_rate,
                retrieval_mode_v2=retrieval_mode_v2,
                n_segments=n_segments,
                source_ids_path=source_ids_path,
                max_per_source=max_per_source,
                coarse_k=coarse_k,
            )[self.t_pad_tgt : -self.t_pad_tgt]
            return out

        results = [None] * len(bounds)  # 与 bounds 同序 → 拼接顺序不变
        _t_blocks = ttime()

        # ────────────────────────────────────────────────────────────
        # T3.2：块间 CPU/GPU 软件流水（dec 下载延迟，**零新线程**）
        # ────────────────────────────────────────────────────────────
        # 核心：dec 的 GPU 执行（async commit 后的 fence wait）期间，CPU
        # 同步做**下一块**的 _vc_prepare（检索/插值/protect 纯 numpy）——
        # GPU 与 CPU 天然重叠，无需任何多线程（引擎批次生命周期锁由
        # _DecCollector 持有，所有 GPU 调用仍在单线程按锁串行化）。
        #
        # 启用前置条件（缺一不可，否则回退原严格串行路径，零回归）：
        #   1. 多块（单块无重叠对象）；
        #   2. hubert 批量预取成功（blk_feats 非 None）→ _vc_prepare 全程纯
        #      numpy，绝不创建 BatchRunner。若 feats=None 会走 hubert GPU
        #      encode（创建 BatchRunner → 阻塞在引擎批次生命周期锁）；而该
        #      锁正被在途 dec 的 _DecCollector 持有、须等下一轮 collect 才
        #      释放——单线程下即成死锁，故必须排除；
        #   3. dec 批量路径未启用（blk_waves 非 None 时波形已预生成、块循环
        #      内无 GPU dec 可重叠）；
        #   4. 未显式启用 RVC_BATCH_PARALLEL（线程池块并行与软件流水互斥）；
        #   5. net_g 为 GPU dec 驻留路径（支持 _defer 延迟下载）。
        _overlap_ok = (
            len(bounds) > 1
            and blk_feats is not None
            and blk_waves is None
            and _parallel_workers(len(bounds)) <= 1
            and hasattr(net_g, "infer")
            and getattr(getattr(net_g, "dec", None), "_dec_resident", False)
        )
        if _overlap_ok:

            def _prep(idx, s0, e0, blk_t):
                """切片 + _vc_prepare（纯 numpy，不触碰引擎批次锁）。"""
                if e0 is None:
                    audio_blk = audio_pad[s0:]
                    p = pitch[:, s0 // self.window :] if if_f0 else None
                    pf = pitchf[:, s0 // self.window :] if if_f0 else None
                else:
                    audio_blk = audio_pad[s0 : e0 + self.t_pad2 + self.window]
                    p = (
                        pitch[:, s0 // self.window : (e0 + self.t_pad2) // self.window]
                        if if_f0
                        else None
                    )
                    pf = (
                        pitchf[:, s0 // self.window : (e0 + self.t_pad2) // self.window]
                        if if_f0
                        else None
                    )
                if audio_blk.shape[0] < self.window * 10:
                    return None  # 空/过短块（与 run_block 同一跳过条件）
                return self._vc_prepare(
                    model, sid, audio_blk, p, pf, blk_t,
                    index, index_vectors, index_rate, version, protect,
                    feats=blk_feats.get(idx),
                    retrieval_mode=retrieval_mode, brute_mix=brute_mix,
                    pitch_aware=pitch_aware, pitch_weight=pitch_weight,
                    pitch_penalty_lambda=pitch_penalty_lambda,
                    pitch_db_path=pitch_db_path,
                    pitch_db_shift_semitones=pitch_db_shift_semitones,
                    temporal_expansion=temporal_expansion,
                    temporal_window=temporal_window,
                    dynamic_index_rate=dynamic_index_rate,
                    uv_index_rate=uv_index_rate,
                    retrieval_mode_v2=retrieval_mode_v2,
                    n_segments=n_segments,
                    source_ids_path=source_ids_path,
                    max_per_source=max_per_source,
                    coarse_k=coarse_k,
                )

            def _submit(idx, prep, blk_t):
                """persist feats + infer(_defer=True) → (collector, feats_pb)。

                只做 GPU 提交（enc/flow/dec commit），不等待 dec 下载；
                dec 的 fence wait 与传输留给 _collect（与下一块 prep 重叠）。
                """
                t1 = ttime()
                feats_pb = _persist_feats_gpu(prep["feats"])
                try:
                    holder = net_g.infer(
                        np.asarray(prep["feats"], dtype=np.float32),
                        prep["pitch"],
                        prep["pitchf"],
                        prep["sid_arr"],
                        phone_gpu=feats_pb,
                        _defer=True,
                    )
                except BaseException:
                    if feats_pb is not None:
                        feats_pb.free()
                    raise
                blk_t[2] += ttime() - t1  # 提交段墙钟（不含 dec GPU 等待/下载）
                return holder, feats_pb

            def _collect(idx, holder, feats_pb, blk_t):
                """collector.collect()（wait fence → 下载 → tanh）+ 裁剪 t_pad。"""
                t1 = ttime()
                try:
                    audio1 = holder.collect()[0, 0]
                finally:
                    if feats_pb is not None:
                        feats_pb.free()
                blk_t[2] += ttime() - t1  # 等待+下载段墙钟
                return np.asarray(audio1, dtype=np.float32).flatten()[
                    self.t_pad_tgt : -self.t_pad_tgt
                ]

            block_times = [[0.0, 0.0, 0.0] for _ in bounds]
            hold = None  # (idx, holder, feats_pb)：在途 dec（GPU 执行中）
            try:
                for idx, (s0, e0) in enumerate(bounds):
                    blk_t = block_times[idx]
                    # CPU 段（下一块准备）：与上一块 dec 的 GPU 执行重叠
                    prep = _prep(idx, s0, e0, blk_t)
                    if hold is not None:
                        # 收前一块 dec（等 fence + 下载，释放引擎批次锁）——
                        # 必须先于本块 _submit（其创建 BatchRunner 需要该锁）。
                        h_idx, holder, pb = hold
                        hold = None
                        results[h_idx] = _collect(h_idx, holder, pb,
                                                  block_times[h_idx])
                        times[0] += block_times[h_idx][0]
                        times[2] += block_times[h_idx][2]
                        done_chunks += 1
                        if progress_cb is not None:
                            progress_cb(done_chunks, total_chunks,
                                        "块 %d/%d" % (done_chunks, total_chunks))
                    if prep is None:
                        # 空/过短块：无 dec 可提交，进度独立推进
                        done_chunks += 1
                        if progress_cb is not None:
                            progress_cb(done_chunks, total_chunks,
                                        "块 %d/%d" % (done_chunks, total_chunks))
                        continue
                    holder, feats_pb = _submit(idx, prep, blk_t)
                    hold = (idx, holder, feats_pb)
                # 尾块 drain
                if hold is not None:
                    h_idx, holder, pb = hold
                    hold = None
                    results[h_idx] = _collect(h_idx, holder, pb,
                                              block_times[h_idx])
                    times[0] += block_times[h_idx][0]
                    times[2] += block_times[h_idx][2]
                    done_chunks += 1
                    if progress_cb is not None:
                        progress_cb(done_chunks, total_chunks,
                                    "块 %d/%d" % (done_chunks, total_chunks))
            finally:
                # 异常兜底：放弃在途 dec（等提交完成 + 释放 runner/锁），
                # 防引擎批次生命周期锁泄漏导致后续调用死锁。
                if hold is not None:
                    _h_idx, holder, _pb = hold
                    try:
                        holder.abort()
                    except Exception:  # noqa: BLE001
                        pass
                    if _pb is not None:
                        try:
                            _pb.free()
                        except Exception:  # noqa: BLE001
                            pass
        elif len(bounds) == 1 or _parallel_workers(len(bounds)) <= 1:
            # 单块 / RVC_BATCH_PARALLEL=1：严格串行路径（行为与原来完全一致）
            for idx, (s0, e0) in enumerate(bounds):
                blk_times = times if len(bounds) == 1 else [0.0, 0.0, 0.0]
                results[idx] = run_block(idx, s0, e0, blk_times)
                if len(bounds) > 1:
                    times[0] += blk_times[0]
                    times[2] += blk_times[2]
                done_chunks += 1
                if progress_cb is not None:
                    progress_cb(done_chunks, total_chunks,
                                "块 %d/%d" % (done_chunks, total_chunks))
        else:
            workers = _parallel_workers(len(bounds))
            _done_lock = threading.Lock()
            block_times = [[0.0, 0.0, 0.0] for _ in bounds]
            # BUG-007：clarity_mix 现为 thread-local（每请求隔离），并行
            # worker 子线程默认读不到父线程的值 → 用 initializer 把父线程
            # 当前 clarity 继承进每个 worker，保持批量并行与串行语义一致。
            _parent_clarity = None
            try:
                from runtime.models import vits as _vits_mod  # noqa: PLC0415
                _parent_clarity = _vits_mod.get_clarity_mix()
            except Exception:  # noqa: BLE001
                pass

            def _init_blk_worker():
                if _parent_clarity is not None:
                    try:
                        from runtime.models import vits as _vits_mod  # noqa: PLC0415
                        _vits_mod.set_clarity_mix(_parent_clarity)
                    except Exception:  # noqa: BLE001
                        pass

            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="rvc-blk",
                                    initializer=_init_blk_worker) as ex:
                futures = {
                    ex.submit(run_block, idx, s0, e0, block_times[idx]): idx
                    for idx, (s0, e0) in enumerate(bounds)
                }
                for fut in as_completed(futures):
                    idx = futures[fut]
                    results[idx] = fut.result()  # 块异常在此重抛，退出时等待其余块
                    lt = block_times[idx]
                    times[0] += lt[0]  # 主线程串行合并各块耗时（无竞争）
                    times[2] += lt[2]
                    with _done_lock:
                        done_chunks += 1
                    if progress_cb is not None:
                        progress_cb(done_chunks, total_chunks,
                                    "块 %d/%d" % (done_chunks, total_chunks))
        # 按块序拼接（results 为 list，索引即块序）；空块（None）跳过
        audio_opt = np.concatenate([r for r in results if r is not None])
        _prof_add("blocks_total", ttime() - _t_blocks)

        # --- 后处理 ---
        _t_post = ttime()
        if rms_mix_rate != 1:
            audio_opt = change_rms(audio, audio_opt, 16000, tgt_sr, rms_mix_rate)
        if tgt_sr != resample_sr >= 16000:
            audio_opt = resample(audio_opt, tgt_sr, resample_sr, method="fft")
        # === 后置层：推理音色校正（env RVC_TIMBRE_CORRECT=1 时生效）===
        import os as _os_tc
        if _os_tc.environ.get("RVC_TIMBRE_CORRECT", "0").strip() == "1":
            _tc_stat_path = _os_tc.environ.get("RVC_TIMBRE_STAT", "")
            if _tc_stat_path and os.path.isfile(_tc_stat_path):
                try:
                    import librosa as _lr_tc
                    import soundfile as _sf_tc
                    _y_tc, _sr_tc = _sf_tc.read(_tc_stat_path, dtype="float32", always_2d=False)
                    if _y_tc.ndim > 1:
                        _y_tc = _y_tc.mean(axis=-1)
                    if _sr_tc != tgt_sr:
                        _g_tc = math.gcd(int(_sr_tc), int(tgt_sr))
                        _y_tc = _lr_tc.resample(_y_tc, orig_sr=int(_sr_tc), target_sr=int(tgt_sr))
                    _n_fft = 1024
                    _hop = 256
                    _tgt_mag = np.abs(_lr_tc.stft(_y_tc, n_fft=_n_fft, hop_length=_hop))
                    _tgt_log = np.log(_tgt_mag + 1e-7)
                    _tgt_mean = _tgt_log.mean(axis=-1, keepdims=True)
                    _tgt_std = _tgt_log.std(axis=-1, keepdims=True) + 1e-9
                    _out_stft = _lr_tc.stft(audio_opt, n_fft=_n_fft, hop_length=_hop)
                    _out_mag = np.abs(_out_stft)
                    _out_log = np.log(_out_mag + 1e-7)
                    _out_mean = _out_log.mean(axis=-1, keepdims=True)
                    _out_std = _out_log.std(axis=-1, keepdims=True) + 1e-9
                    _out_log_corr = (_out_log - _out_mean) / _out_std * _tgt_std + _tgt_mean
                    _out_mag_corr = np.exp(_out_log_corr)
                    _out_phase = np.angle(_out_stft)
                    _stft_corr = _out_mag_corr * np.exp(1j * _out_phase)
                    _audio_corr = _lr_tc.istft(_stft_corr, hop_length=_hop, length=len(audio_opt))
                    _tc_alpha = float(_os_tc.environ.get("RVC_TIMBRE_ALPHA", "0.3"))
                    audio_opt = ((1 - _tc_alpha) * audio_opt + _tc_alpha * _audio_corr).astype(np.float32)
                except Exception:
                    pass
        audio_opt = np.asarray(audio_opt, dtype=np.float32)
        audio_max = np.abs(audio_opt).max() / 0.99
        max_int16 = 32768.0
        if audio_max > 1:
            max_int16 /= audio_max
        audio_opt = (audio_opt * max_int16).astype(np.int16)
        _prof_add("postprocess(rms+norm)", ttime() - _t_post)
        _prof_add("pipeline", ttime() - _t_pipe)
        return tgt_sr, audio_opt

    # ------------------------------------------------------------------
    # change_rms（实例方法，任务接口约定）
    # ------------------------------------------------------------------
    def change_rms(self, data1, data2, sr1, sr2, rate):
        """实例方法版 RMS 混合（见模块级 ``change_rms``，语义一致）。"""
        return change_rms(data1, data2, sr1, sr2, rate)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_index(file_index, index_rate):
        """解析索引：FeatureIndex/IVFIndex 实例 / .npz / .ivf.npz 路径 / None/""。

        - index_rate == 0 或 file_index 为空 → (None, None)。
        - FeatureIndex（.npz）→ 返回 (index, 全量 [N, D] 矩阵)（暴力检索）。
        - IVFIndex（.ivf.npz）→ 返回 (index, None)：检索走 index.search
          + vectors_by_rows（倒排分桶近似，不物化全量矩阵）。
        - .ivf.npz 路径由 _load_index_cached 按后缀分派。
        """
        if index_rate == 0 or file_index is None or file_index == "":
            return None, None
        index = None
        if isinstance(file_index, (FeatureIndex, IVFIndex)):
            index = file_index
        elif isinstance(file_index, str):
            p = file_index.strip()
            if not p or not os.path.exists(p):
                return None, None
            index = _load_index_cached(p)
        else:
            return None, None
        if index is None or index.ntotal <= 0:
            return None, None
        if isinstance(index, IVFIndex):
            return index, None  # 倒排检索：不物化全量矩阵
        index_vectors = index.reconstruct_n(0, index.ntotal)
        return index, index_vectors


_index_cache = {}


def _load_index_cached(path):
    """.npz / .ivf.npz / faiss .index 索引懒加载缓存（按后缀分派类型）。

    - ``.ivf.npz`` → IVFIndex（倒排分桶近似检索）
    - ``.npz``    → FeatureIndex（暴力检索）
    - ``.index``  → faiss_reader.read_faiss_index → FeatureIndex（兼容原版 faiss
      索引，IndexFlat/IVFFlat/IDMap 等；避免被误当 .npz 用 np.load 读二进制
      而报 "pickled (object) data" 错误——已实测定位的根因）
    """
    key = os.path.abspath(path)
    if key not in _index_cache:
        low = key.lower()
        if low.endswith(".ivf.npz"):
            _index_cache[key] = IVFIndex.load(key)
        elif low.endswith(".index") or low.endswith(".faiss"):
            from runtime import faiss_reader
            _index_cache[key] = faiss_reader.read_faiss_index(key)
        else:
            _index_cache[key] = FeatureIndex.load(key)
    return _index_cache[key]


def _as_version(version):
    """归一化 version 到 int（1/2），兼容字符串 'v1'/'v2'。"""
    if version in ("v1", "v2"):
        return 1 if version == "v1" else 2
    v = int(version)
    if v not in (1, 2):
        raise ValueError(f"version 仅支持 1/2，收到 {version!r}")
    return v


def _self_test():
    """pipeline 模块级自测：配置/长度数学冒烟。"""
    from runtime.native_config import Config

    cfg = Config()
    assert cfg.x_pad == 1 and cfg.x_max == 41
    pipe = Pipeline(48000, cfg)
    assert pipe.t_pad == 16000 and pipe.t_pad_tgt == 48000
    assert pipe.t_query == 96000 and pipe.t_center == 608000 and pipe.t_max == 656000
    assert pipe.window == 160 and not pipe.is_half
    print("pipeline.Pipeline self_test PASS")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if _self_test() else 1)