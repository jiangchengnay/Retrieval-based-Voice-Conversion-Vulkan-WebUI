# -*- coding: utf-8 -*-
"""前置层：条件 AdaIN + L2 范数恢复。

在 pipeline._vc_prepare 里，model.encode() 之后、检索之前插入。

环境变量：
    RVC_PRESTAGE=1          启用
    RVC_PRESTAGE_ALPHA=0.4  混合系数
    RVC_PRESTAGE_STAT_DIR   统计量目录
"""
import os
import numpy as np


class PreStage:
    def __init__(self, stat_dir):
        self.mu = np.load(os.path.join(stat_dir, "gan_feat_mu.npy")).astype(np.float32)
        self.sd = np.load(os.path.join(stat_dir, "gan_feat_sd.npy")).astype(np.float32) + 1e-5
        q_path = os.path.join(os.path.dirname(stat_dir), "gan_f0_quantiles.npy")
        self.f0q = np.load(q_path).astype(np.float64) if os.path.isfile(q_path) else None
        self.alpha = float(os.environ.get("RVC_PRESTAGE_ALPHA", "0.4"))
        self.adaptive = os.environ.get("RVC_PRESTAGE_ADAPTIVE", "0").strip() == "1"
        self.no_index = os.environ.get("RVC_PRESTAGE_NO_INDEX", "0").strip() == "1"

    def _bin(self, f0):
        if f0 < 50 or self.f0q is None:
            return 0
        pct = np.searchsorted(self.f0q, f0) / len(self.f0q)
        return 1 if pct < 1/3 else (2 if pct < 2/3 else 3)

    def _adaptive_alpha(self, pitchf):
        """根据输入 F0 中位数离甘城的距离动态调整 alpha。

        离甘城越近（比如赤见），alpha 越小（少动）；离甘城越远（比如大肥鱼），alpha 越大（多拉）。
        """
        if not self.adaptive or self.f0q is None:
            return self.alpha
        voiced = pitchf > 0
        if voiced.sum() < 10:
            return self.alpha
        src_median = np.median(pitchf[voiced])
        gan_median = float(self.f0q[50])
        # 距离（半音）
        dist = abs(12 * np.log2(src_median / gan_median))
        # 距离 < 1 半音：alpha=0.1；距离 > 5 半音：alpha=0.6；中间线性
        if dist <= 1.0:
            a = 0.1
        elif dist >= 5.0:
            a = 0.6
        else:
            a = 0.1 + (dist - 1.0) / 4.0 * 0.5
        return a

    def __call__(self, feats, pitchf):
        n_feat = feats.shape[0]
        n_p = len(pitchf)
        if n_p != n_feat:
            if n_p < n_feat:
                pitchf = np.concatenate([pitchf, np.repeat(pitchf[-1:], n_feat - n_p)])
            else:
                pitchf = pitchf[:n_feat]
        alpha = self._adaptive_alpha(pitchf)
        bins = np.array([self._bin(v) for v in pitchf])
        out = feats.copy()
        for b in range(4):
            m = bins == b
            if m.sum() < 2:
                continue
            x = feats[m]
            mu_s = x.mean(0, keepdims=True)
            sd_s = x.std(0, keepdims=True) + 1e-5
            x_new = (x - mu_s) / sd_s * self.sd[b] + self.mu[b]
            out[m] = (1 - alpha) * x + alpha * x_new
        n0 = np.linalg.norm(feats, axis=1, keepdims=True)
        n1 = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        out = out * n0 / n1
        return out.astype(np.float32)
