# -*- coding: utf-8 -*-
"""线A方向1：Whitening-Coloring 协方差对齐（输入侧风格迁移）。

修复版 v2（2026-11-03 12:25）：
  v1 用 pitchf 判断静音帧，实测失败：
  - feats 是 50fps（788帧），pitchf 是 100fps（1578帧），长度 2:1 不匹配
  - pitchf 最小值 216Hz，静音段也被 f0 提取器给了非零值，没有 0

  v2 改用 feats 自身的 L2 范数判断静音帧：
  - HuBERT 对静音输入的输出接近零向量
  - 用范数的分位数（如 10%）作为阈值
  - 静音帧不做 WC，保留原始特征

环境变量：
  RVC_WC=1                    启用
  RVC_WC_STAT_DIR             统计量目录
  RVC_WC_ALPHA                混合系数，默认 0.5
  RVC_WC_REG                  白化正则化，默认 0.1
  RVC_WC_VOICED_ONLY          1=只对有声帧做 WC（默认 1）
  RVC_WC_ENERGY_PCT           静音判据分位数，默认 15（范数低于 15% 分位视为静音）
  RVC_WC_SOFT_GATE            软门控宽度（帧数），默认 2
  RVC_WC_EIG_CLIP             cov_sqrt 特征值上限倍数，默认 10，0=不限制
"""
import os
import numpy as np


class WhiteningColoring:
    def __init__(self, stat_dir):
        self.mu_gan = np.load(os.path.join(stat_dir, "gan_mu.npy")).astype(np.float64)
        self.cov_sqrt = np.load(os.path.join(stat_dir, "gan_cov_sqrt.npy")).astype(np.float64)
        self.cov_inv_sqrt = np.load(os.path.join(stat_dir, "gan_cov_inv_sqrt.npy")).astype(np.float64)
        self.alpha = float(os.environ.get("RVC_WC_ALPHA", "0.5"))
        self.reg = float(os.environ.get("RVC_WC_REG", "0.1"))
        self.voiced_only = os.environ.get("RVC_WC_VOICED_ONLY", "1").strip() == "1"
        self.energy_pct = float(os.environ.get("RVC_WC_ENERGY_PCT", "15"))
        self.soft_gate = int(os.environ.get("RVC_WC_SOFT_GATE", "2"))
        self.eig_clip = float(os.environ.get("RVC_WC_EIG_CLIP", "10"))
        self.dim = self.mu_gan.shape[0]

        if self.eig_clip > 0:
            eigvals, eigvecs = np.linalg.eigh(self.cov_sqrt)
            med = np.median(np.abs(eigvals))
            if med > 1e-8:
                cap = med * np.sqrt(self.eig_clip)
                eigvals = np.clip(eigvals, -cap, cap)
                self.cov_sqrt = (eigvecs * eigvals) @ eigvecs.T

    def _src_stats(self, x):
        mu = x.mean(axis=0)
        xc = x - mu
        n = x.shape[0]
        cov = (xc.T @ xc) / max(n - 1, 1)
        eps = self.reg * np.trace(cov) / self.dim + 1e-6
        cov = cov + eps * np.eye(self.dim)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
        return mu, inv_sqrt

    def _energy_mask(self, x):
        """用 feats 的 L2 范数判断有声/静音帧，返回 [L] 的 mask（0~1）。

        静音帧的 HuBERT 特征范数接近 0，有声帧远大于 0。
        用分位数自适应阈值，避免绝对阈值的输入依赖。
        """
        norms = np.linalg.norm(x, axis=1)  # [L]
        if len(norms) < 10:
            return np.ones(len(norms), dtype=np.float64)

        # 分位数阈值：低于 energy_pct 分位视为静音
        threshold = np.percentile(norms, self.energy_pct)
        # 硬 mask
        voiced = (norms > threshold).astype(np.float64)

        # 软门控：边界平滑过渡
        if self.soft_gate > 0:
            kernel_size = self.soft_gate * 2 + 1
            kernel = np.ones(kernel_size) / kernel_size
            padded = np.pad(voiced, (self.soft_gate, self.soft_gate), mode="edge")
            voiced = np.convolve(padded, kernel, mode="same")[self.soft_gate:-self.soft_gate]

        return np.clip(voiced, 0.0, 1.0)

    def __call__(self, feats, pitchf=None):
        """feats: [L, D] 返回 [L, D]

        pitchf 参数保留以兼容旧接口，但 v2 不再用它判断静音。
        """
        x = feats.astype(np.float64)
        if x.shape[1] != self.dim:
            return feats
        if x.shape[0] < 10:
            return feats

        # 1. 白化
        mu_src, inv_sqrt_src = self._src_stats(x)
        x_white = (x - mu_src) @ inv_sqrt_src.T

        # 2. 着色
        x_colored = x_white @ self.cov_sqrt.T + self.mu_gan

        # 3. 混合
        out = (1 - self.alpha) * x + self.alpha * x_colored

        # 4. 静音保护
        if self.voiced_only:
            mask = self._energy_mask(x)
            out = mask[:, None] * out + (1 - mask[:, None]) * x

        return out.astype(np.float32)
