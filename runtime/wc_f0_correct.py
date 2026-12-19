# -*- coding: utf-8 -*-
"""线A：WC 之后修正被推高的 F0（F0 敏感维回退混合）。

问题：
    方向1 Whitening-Coloring（WC）把特征协方差对齐到甘城，带来明显 HNR 收益
    （输入A：1.19 → 4.46），但输出 F0 中位从 347.8Hz 被推到 381.0Hz
    （+33Hz，+1.6 半音），对"远离甘城"的输入而言方向是错的。

机制假设：
    F0 信息集中在少数"F0 敏感维"（甘城按 F0 分 4 桶后，各桶均值随 F0 变化大的
    维度）。WC 是全局协方差对齐（非对角能量 78%），把这些维从输入自己的 F0
    位置拉到甘城全局均值附近，导致 dec 解码出甘城平均 F0。
    → 这些维回退到 WC 前，其余维保留 WC，即可保留谐波改善、消除 F0 推力。

算法：
    f0_var[d] = var(mu_bins[0..3, d])        # 4 桶均值方差 = F0 敏感度
    f0_dims   = top_N(f0_var)
    out[:, f0_dims] = (1-gamma)*wc[:, f0_dims] + gamma*orig[:, f0_dims]

    gamma 可固定，也可按输入 F0 中位与甘城的距离自适应（半音）：
      dist <= 1 半音 → gamma_min
      dist >= 5 半音 → gamma_max
      中间线性

环境变量：
    RVC_WC_F0FIX=1                 启用（须同时开 RVC_WC=1）
    RVC_WC_F0FIX_TOP_N=64          F0 敏感维数量
    RVC_WC_F0FIX_GAMMA=0.8         固定回退强度（自适应关闭时用）
    RVC_WC_F0FIX_ADAPTIVE=0        1=按输入 F0 距离自适应
    RVC_WC_F0FIX_GAMMA_MIN=0.3     自适应下限
    RVC_WC_F0FIX_GAMMA_MAX=1.0     自适应上限
    RVC_WC_F0FIX_STAT_DIR          prestage 统计目录（含 gan_feat_mu.npy）
    RVC_WC_F0FIX_F0Q               甘城 F0 分位表（gan_f0_quantiles.npy）

注意：
    - 初始化失败 / 应用失败均不抛异常，由 pipeline 捕获后回退原版
    - 不改 pitchf（C-37 已证改 pitchf 的音高破坏极严重）
    - 不设任何变量 = 原版行为
"""
import os

import numpy as np


_DEFAULT_STAT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "_diag", "prestage_stats"
)
_DEFAULT_F0Q = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "_diag", "gan_f0_quantiles.npy"
)


class WC_F0Correct:
    """WC 后的 F0 敏感维回退混合。

    使用方法（pipeline 内）：
        feats_orig = feats[0].copy()      # WC 之前
        feats[0] = self._wc(feats[0])     # WC
        feats[0] = self._f0fix(feats[0], feats_orig, pitchf)
    """

    def __init__(self, stat_dir, f0q_path, top_n=64, gamma=0.8,
                 adaptive=False, gamma_min=0.3, gamma_max=1.0):
        mu_path = os.path.join(stat_dir, "gan_feat_mu.npy")
        if not os.path.isfile(mu_path):
            raise FileNotFoundError("缺 %s（先跑 build_prestage_stats.py）" % mu_path)
        mu_bins = np.load(mu_path).astype(np.float64)  # [4, 768]
        if mu_bins.ndim != 2 or mu_bins.shape[0] < 2:
            raise ValueError("gan_feat_mu.npy 形状非法: %r" % (mu_bins.shape,))

        # 4 桶均值方差 → F0 敏感度
        f0_var = mu_bins.var(axis=0)  # [D]
        self.dim = f0_var.shape[0]
        n = min(int(top_n), self.dim)
        self.top_n = n
        # 稳定排序（同分按索引升序），只取 top-N
        self.top_idx = np.argsort(f0_var, kind="stable")[-n:]

        # 记录诊断信息：f0_var 集中度
        total = float(f0_var.sum()) + 1e-12
        self.f0_var_concentration = float(f0_var[self.top_idx].sum() / total)

        self.gamma = float(gamma)
        self.adaptive = bool(adaptive)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)

        self.gan_f0_median = None
        if adaptive and f0q_path and os.path.isfile(f0q_path):
            try:
                q = np.load(f0q_path).astype(np.float64)
                if q.shape[0] >= 51:
                    self.gan_f0_median = float(q[50])
            except Exception:
                self.gan_f0_median = None

    @classmethod
    def from_env(cls, env):
        stat_dir = env.get("RVC_WC_F0FIX_STAT_DIR", _DEFAULT_STAT_DIR)
        f0q_path = env.get("RVC_WC_F0FIX_F0Q", _DEFAULT_F0Q)
        return cls(
            stat_dir=stat_dir,
            f0q_path=f0q_path,
            top_n=int(env.get("RVC_WC_F0FIX_TOP_N", "64")),
            gamma=float(env.get("RVC_WC_F0FIX_GAMMA", "0.8")),
            adaptive=env.get("RVC_WC_F0FIX_ADAPTIVE", "0").strip() == "1",
            gamma_min=float(env.get("RVC_WC_F0FIX_GAMMA_MIN", "0.3")),
            gamma_max=float(env.get("RVC_WC_F0FIX_GAMMA_MAX", "1.0")),
        )

    def _effective_gamma(self, pitchf):
        """按输入 F0 中位与甘城的距离（半音）自适应 gamma。"""
        if not self.adaptive or self.gan_f0_median is None or pitchf is None:
            return self.gamma
        pf = np.asarray(pitchf, dtype=np.float64).ravel()
        voiced = pf[pf > 50.0]
        if voiced.size < 10:
            return self.gamma
        src_med = float(np.median(voiced))
        if src_med <= 0:
            return self.gamma
        dist = abs(12.0 * np.log2(src_med / self.gan_f0_median))
        if dist <= 1.0:
            return self.gamma_min
        if dist >= 5.0:
            return self.gamma_max
        return self.gamma_min + (dist - 1.0) / 4.0 * (self.gamma_max - self.gamma_min)

    def __call__(self, feats_wc, feats_orig, pitchf):
        """feats_wc / feats_orig: [L, D] 同形状。返回 [L, D] float32。

        形状不一致 / 帧数太少时回退原样（返回 feats_wc）。
        """
        if feats_orig is None:
            return feats_wc
        xw = np.asarray(feats_wc)
        xo = np.asarray(feats_orig)
        if xw.shape != xo.shape or xw.ndim != 2 or xw.shape[1] != self.dim:
            return feats_wc
        if xw.shape[0] < 2:
            return feats_wc
        gamma = self._effective_gamma(pitchf)
        if gamma <= 0.0:
            return feats_wc
        if gamma >= 1.0:
            out = xw.astype(np.float32, copy=True)
            out[:, self.top_idx] = xo[:, self.top_idx].astype(np.float32)
            return out
        # 中间值：只在 F0 敏感维混合，其余保留 WC
        out = xw.astype(np.float32, copy=True)
        wc_sel = xw[:, self.top_idx].astype(np.float32)
        or_sel = xo[:, self.top_idx].astype(np.float32)
        out[:, self.top_idx] = (1.0 - gamma) * wc_sel + gamma * or_sel
        return out
