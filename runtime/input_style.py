# -*- coding: utf-8 -*-
"""线A方向2：输入侧风格迁移候选（非 WC 变体）。

三个候选：
  codebook  —— 甘城码本软分配（帧级非线性映射）
  hist      —— 逐维直方图匹配（边际形状完整匹配）
  ref       —— 甘城参考检索（top-k 检索 + 加权平均）

全部 env 门控，不设 RVC_STYLE_MODE = 原版行为。
三个方法互斥（同一 mode 只跑一种）。

用法：
  env RVC_STYLE_MODE=codebook RVC_STYLE_CB_DIR=_diag/style_stats ...
  env RVC_STYLE_MODE=hist RVC_STYLE_HIST_DIR=_diag/style_stats ...
  env RVC_STYLE_MODE=ref RVC_STYLE_REF_VEC=_diag/style_stats/gan_ref_vectors.npy ...
"""
import os

import numpy as np


class CodebookStyle:
    """甘城码本软分配。

    对每帧 x[L, D]，计算到 K 个甘城聚类中心的距离，softmax 得权重，
    加权重组为 blend，再按 beta 与输入混合。
    与 WC 的区别：WC 是全局线性变换（保留维度间相关），这个是帧级非线性
    映射（用聚类中心的多模态结构）。
    """

    def __init__(self, stat_dir, beta=0.5, temp=0.1):
        self.codebook = np.load(os.path.join(stat_dir, "codebook.npy")).astype(np.float64)
        self.beta = float(beta)
        self.temp = max(float(temp), 1e-6)
        self.dim = self.codebook.shape[1]
        # 预计算 codebook^2，节省推理时一次矩阵乘
        self._cb_sq = (self.codebook * self.codebook).sum(-1)[None, :]  # [1, K]

    def __call__(self, feats):
        x = feats.astype(np.float64)
        if x.shape[1] != self.dim or x.shape[0] < 10:
            return feats
        # 距离 [L, K]（用 ||x||^2 + ||c||^2 - 2·x·c^T 展开，避免 L·K·D 三维广播）
        x_sq = (x * x).sum(-1, keepdims=True)  # [L, 1]
        dist = x_sq + self._cb_sq - 2.0 * (x @ self.codebook.T)  # [L, K]
        # softmax 权重
        logits = -dist / self.temp
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        # 加权重组
        blend = w @ self.codebook  # [L, D]
        out = (1.0 - self.beta) * x + self.beta * blend
        return out.astype(np.float32)


class HistogramMatch:
    """逐维直方图匹配。

    对每维 d，把输入 x[:, d] 的 rank 映射到甘城该维的 1024 分位点，
    完整保留边际分布形状（而 per-dim mean/std 只对齐前两阶矩）。
    与 C-26 形成清晰对照：如果有效，说明 per-dim 失败是因为形状；
    如果无效，说明 per-dim 路线整体报废（必须用维度间相关）。
    """

    def __init__(self, stat_dir, alpha=0.5):
        # q_gan: [D, nq]，每行是该维的分位点（从 0 到 1 等间距采样）
        self.q_gan = np.load(os.path.join(stat_dir, "gan_quantiles.npy")).astype(np.float64)
        self.alpha = float(alpha)
        self.dim = self.q_gan.shape[0]
        self.nq = self.q_gan.shape[1]
        # 展平索引加速（见 __call__）
        self._q_flat = self.q_gan.T.ravel()  # [nq*D]，按 [nq, D] 展平（即 q.T）
        self._arange_d = np.arange(self.dim) * self.nq  # [D]，用于 lo/hi 展平索引

    def __call__(self, feats):
        x = feats.astype(np.float64)
        if x.shape[1] != self.dim or x.shape[0] < 10:
            return feats
        L = x.shape[0]
        # 双 argsort 得 rank [L, D]，值域 [0, L-1]
        rank = np.argsort(np.argsort(x, axis=0), axis=0).astype(np.float64)
        # rank 归一化到 [0, nq-1]
        pos = rank / max(L - 1, 1) * (self.nq - 1)  # [L, D]
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, self.nq - 1)
        w = pos - lo  # [L, D]
        # 展平索引导出：q_flat[lo + d*nq] = q_gan[d, lo]
        lo_idx = lo + self._arange_d[None, :]  # [L, D]
        hi_idx = hi + self._arange_d[None, :]  # [L, D]
        lo_val = self._q_flat[lo_idx]  # [L, D]
        hi_val = self._q_flat[hi_idx]  # [L, D]
        matched = lo_val * (1.0 - w) + hi_val * w
        out = (1.0 - self.alpha) * x + self.alpha * matched
        return out.astype(np.float32)


class GanRefRetrieval:
    """甘城参考检索（top-k 加权平均）。

    与现有 index_rate 的区别：
      - 索引固定为甘城的参考库，不混入其他数据
      - 用 top-k 距离倒数加权（不是 RVC 现有的 1/d^2 混合）
      - 独立 env 开关，可与 index_rate 对照

    优先级最低：和 index_rate 概念重叠，只在候选1/2 都失败时用来排他。
    """

    def __init__(self, vec_path, rate=0.5, k=4):
        self.vectors = np.load(vec_path).astype(np.float32)  # [N, D]
        self.rate = float(rate)
        self.k = int(k)
        self.dim = self.vectors.shape[1]

    def __call__(self, feats):
        x = feats.astype(np.float32)
        if x.shape[1] != self.dim or x.shape[0] < 10:
            return feats
        from runtime.retrieval import search_l2
        kk = max(1, min(self.k, self.vectors.shape[0]))
        sc, ix = search_l2(x, self.vectors, k=kk)  # sc[L, kk], ix[L, kk]
        retrieved = self.vectors[ix]  # [L, kk, D]
        w = 1.0 / np.maximum(sc, 1e-9)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        blend = (retrieved * w[:, :, None]).sum(axis=1)  # [L, D]
        out = (1.0 - self.rate) * x + self.rate * blend
        return out


def build_styler(mode, env):
    """工厂函数：按 mode 构造对应 styler。

    mode:
      "codebook" → CodebookStyle
      "hist"     → HistogramMatch
      "ref"      → GanRefRetrieval
      "" 或其他  → 抛 ValueError（由调用方 try/except 回退原版）
    """
    m = (mode or "").strip().lower()
    if m == "codebook":
        d = env.get("RVC_STYLE_CB_DIR", "")
        if not d or not os.path.isdir(d):
            raise ValueError("RVC_STYLE_CB_DIR 未设置或不存在: %r" % (d,))
        return CodebookStyle(
            d,
            beta=float(env.get("RVC_STYLE_CB_BETA", "0.5")),
            temp=float(env.get("RVC_STYLE_CB_TEMP", "0.1")),
        )
    if m == "hist":
        d = env.get("RVC_STYLE_HIST_DIR", "")
        if not d or not os.path.isdir(d):
            raise ValueError("RVC_STYLE_HIST_DIR 未设置或不存在: %r" % (d,))
        return HistogramMatch(
            d,
            alpha=float(env.get("RVC_STYLE_HIST_ALPHA", "0.5")),
        )
    if m == "ref":
        v = env.get("RVC_STYLE_REF_VEC", "")
        if not v or not os.path.isfile(v):
            raise ValueError("RVC_STYLE_REF_VEC 未设置或不存在: %r" % (v,))
        return GanRefRetrieval(
            v,
            rate=float(env.get("RVC_STYLE_REF_RATE", "0.5")),
            k=int(env.get("RVC_STYLE_REF_K", "4")),
        )
    raise ValueError("未知 RVC_STYLE_MODE: %r" % (mode,))
