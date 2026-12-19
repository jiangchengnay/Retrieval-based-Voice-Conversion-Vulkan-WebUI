# -*- coding: utf-8 -*-
"""线A方向3：反向思维——最小干预式输入修正。

核心问题：模型在什么输入条件下最愿意输出甘城声音？
反向思路：不是全局对齐（方向1 WC 会推高 F0），而是**只修正关键维度**。

三个候选（互斥，env RVC_REV 控制）：
    topdim  —— 只对齐与甘城差异最大的 N 个维度（保留其余）
    pca_res —— 只在甘城 PCA 子空间做对齐，残差原样保留
    svd_e   —— 只修正 SVD 能量谱，保留 U/V（时序内容 + 特征方向）

环境变量：
    RVC_REV            mode（topdim / pca_res / svd_e）；不设 = 原版行为
    RVC_REV_STAT_DIR   统计量目录（默认 _diag/reverse_stats）

    RVC_REV_ALPHA      混合系数（默认 0.7；0=不动，1=完全用修正版）
    RVC_REV_TOP_N      topdim 修正的维度数（默认 64）
    RVC_REV_PCA_RANK   pca_res 子空间维度（默认 64；不超过离线 basis 行数）
    RVC_REV_SVD_K      svd_e 修正的奇异值数（默认 32；不超过 min(L, R)）

注意：
- 所有候选都按"只改一部分、其余保留"的方式工作，是方向1 的"局部化"版本
- 初始化失败 / 应用失败均不抛异常，由调用方（pipeline）捕获后回退原版
- 每次推理独立计算源统计量（per-utterance），不跨调用缓存
"""
import os

import numpy as np


# =============================================================================
# 候选A：Top-N 维度定向对齐
# =============================================================================
class TopDimAlign:
    """只对齐与甘城均值差异最大的 N 个维度，其余保留。

    与 C-26（per-dim mean/std 全对齐，已证无效）的区别：
    - 只动 N 个差异最大的维度，不动其余
    - 用输入 sd 归一化差异程度 → 优先动"输入自己没把握"的维度
    - 保留其余维度的原始信息（假设 F0 信息在那里）
    """

    def __init__(self, stat_dir, top_n=64, alpha=0.7):
        self.mu_gan = np.load(os.path.join(stat_dir, "gan_global_mu.npy")).astype(np.float32)
        self.sd_gan = np.load(os.path.join(stat_dir, "gan_global_sd.npy")).astype(np.float32)
        self.top_n = int(top_n)
        self.alpha = float(alpha)
        self.dim = self.mu_gan.shape[0]

    def __call__(self, feats):
        x = feats.astype(np.float64)
        if x.shape[1] != self.dim or x.shape[0] < 10:
            return feats
        L = x.shape[0]
        mu_src = x.mean(axis=0)
        sd_src = x.std(axis=0) + 1e-9

        # 差异分数：|输入均值 - 甘城均值| / 输入自身 sd
        score = np.abs(mu_src - self.mu_gan.astype(np.float64)) / sd_src
        n = min(self.top_n, self.dim)
        top_idx = np.argsort(score)[-n:]

        # 只在这 N 维上做 mean/std 对齐
        x_new = x.copy()
        x_new[:, top_idx] = (
            (x[:, top_idx] - mu_src[top_idx]) / sd_src[top_idx]
            * self.sd_gan[top_idx].astype(np.float64)
            + self.mu_gan[top_idx].astype(np.float64)
        )
        out = (1.0 - self.alpha) * x + self.alpha * x_new
        return out.astype(np.float32)


# =============================================================================
# 候选B：甘城 PCA 子空间残差注入
# =============================================================================
class PCASubspaceResidual:
    """只在甘城 PCA 子空间做分布对齐，残差（子空间外分量）原样保留。

    物理：
    - Xc = X - mu_src 是输入的去均值特征
    - c = Xc @ V_gan^T 是输入在甘城主成分基下的坐标 [L, R]
    - X_proj = c @ V_gan 是"能被子空间解释的部分"（模型熟悉的成分）
    - X_res = Xc - X_proj 是残差（模型不熟悉的成分，假设含 F0 信息）
    - 只把 c 对齐到甘城子空间分布，重投影后再加回残差 → 期望避开 F0 副作用

    与方向1 WC 的关系：
    - WC 在全 768 维空间做协方差对齐（含 F0 信息）
    - pca_res 只在 R 维子空间做分布对齐（R < 768），残差保留
    - 如果 R 选择"不含 F0"的子空间 → 方向1 的收益 + 无 F0 副作用
    """

    def __init__(self, stat_dir, rank=64, alpha=0.7):
        self.mu_gan = np.load(os.path.join(stat_dir, "gan_pca_mean.npy")).astype(np.float32)
        self.basis = np.load(os.path.join(stat_dir, "gan_pca_basis.npy")).astype(np.float32)
        self.coef_mean = np.load(os.path.join(stat_dir, "gan_pca_coef_mean.npy")).astype(np.float32)
        self.coef_std = np.load(os.path.join(stat_dir, "gan_pca_coef_std.npy")).astype(np.float32)
        max_rank = self.basis.shape[0]
        self.rank = min(int(rank), max_rank)
        self.basis = self.basis[: self.rank]  # [R, 768]
        self.coef_mean = self.coef_mean[: self.rank]
        self.coef_std = self.coef_std[: self.rank]
        self.alpha = float(alpha)
        self.dim = self.basis.shape[1]

    def __call__(self, feats):
        x = feats.astype(np.float64)
        if x.shape[1] != self.dim or x.shape[0] < 10:
            return feats
        basis = self.basis.astype(np.float64)  # [R, D]
        mu_gan = self.mu_gan.astype(np.float64)
        c_mean = self.coef_mean.astype(np.float64)
        c_std = self.coef_std.astype(np.float64)

        mu_src = x.mean(axis=0)
        xc = x - mu_src
        c = xc @ basis.T  # [L, R]
        c_cur_mean = c.mean(axis=0)
        c_cur_std = c.std(axis=0) + 1e-9
        # 对齐到甘城子空间分布
        c_aligned = (c - c_cur_mean) / c_cur_std * c_std + c_mean
        x_proj_aligned = c_aligned @ basis  # [L, D]
        x_res = xc - c @ basis  # [L, D] 残差保留
        x_new = mu_gan + x_proj_aligned + x_res
        out = (1.0 - self.alpha) * x + self.alpha * x_new
        return out.astype(np.float32)


# =============================================================================
# 候选C：SVD 能量谱修正
# =============================================================================
class SVDEnergyAlign:
    """只修正 SVD 能量谱，保留 U/V（时序内容 + 特征方向）。

    物理：
    - Xc = U diag(S) V^T
    - U（[L, r]）决定"什么时刻激活"（时序内容）
    - V（[r, D]）决定"激活哪些特征方向"（音素/共振峰）
    - S（[r]）决定"各方向能量分布"（音色）
    - 只把 S 的前 k 个奇异值向甘城谱靠，U/V 不动

    实现：
    - scale[i] = gan_sv_median[i] / (S_norm[i] + eps)，其中 S_norm 是归一化谱
    - S_new[i] = S[i] * scale[i] ** alpha
    - alpha=0 不动，alpha=1 完全按甘城能量谱缩放
    - 注意：奇异值顺序不同段的"物理方向"不一定对应，这是一个近似方法
    """

    def __init__(self, stat_dir, sv_k=32, alpha=0.7):
        self.sv_gan = np.load(os.path.join(stat_dir, "gan_sv_median.npy")).astype(np.float32)
        self.max_k = self.sv_gan.shape[0]
        self.sv_k = min(int(sv_k), self.max_k)
        self.alpha = float(alpha)

    def __call__(self, feats):
        x = feats.astype(np.float64)
        if x.shape[0] < 10:
            return feats
        L = x.shape[0]
        k = min(self.sv_k, L)
        if k < 2:
            return feats

        mu_src = x.mean(axis=0)
        xc = x - mu_src
        # economy SVD
        try:
            U, S, Vt = np.linalg.svd(xc, full_matrices=False)
        except np.linalg.LinAlgError:
            return feats
        # 注意：S 长度 = min(L, D)，我们只修正前 k 个（k <= R <= L）
        S0 = S[0] + 1e-9
        s_norm = S[:k] / S0  # 输入归一化谱
        s_gan = self.sv_gan[:k].astype(np.float64)  # 甘城归一化谱
        # 相对缩放（clip 防爆）
        ratio = np.clip(s_gan / (s_norm + 1e-9), 0.25, 4.0)
        scale = ratio ** self.alpha
        S_new = S.copy()
        S_new[:k] = S[:k] * scale
        x_new = mu_src + (U * S_new[None, :]) @ Vt
        # 不需要再按 alpha 混合（已在 scale 里体现）
        return x_new.astype(np.float32)


# =============================================================================
# 工厂
# =============================================================================
def build_reverse(mode, env):
    """按 mode 构造对应修正器。

    mode:
      "topdim"  → TopDimAlign
      "pca_res" → PCASubspaceResidual
      "svd_e"   → SVDEnergyAlign
      其他      → 抛 ValueError（由调用方 try/except 回退原版）

    env 参数：
      RVC_REV_STAT_DIR  统计量目录（必填）
      RVC_REV_ALPHA     混合系数
      RVC_REV_TOP_N     topdim 的 N
      RVC_REV_PCA_RANK  pca_res 的子空间维度
      RVC_REV_SVD_K     svd_e 的 k
    """
    m = (mode or "").strip().lower()
    if not m:
        raise ValueError("RVC_REV 模式为空")
    stat_dir = env.get("RVC_REV_STAT_DIR", "")
    if not stat_dir or not os.path.isdir(stat_dir):
        raise ValueError("RVC_REV_STAT_DIR 未设置或不存在: %r" % (stat_dir,))
    alpha = float(env.get("RVC_REV_ALPHA", "0.7"))

    if m == "topdim":
        return TopDimAlign(
            stat_dir,
            top_n=int(env.get("RVC_REV_TOP_N", "64")),
            alpha=alpha,
        )
    if m == "pca_res":
        return PCASubspaceResidual(
            stat_dir,
            rank=int(env.get("RVC_REV_PCA_RANK", "64")),
            alpha=alpha,
        )
    if m == "svd_e":
        return SVDEnergyAlign(
            stat_dir,
            sv_k=int(env.get("RVC_REV_SVD_K", "32")),
            alpha=alpha,
        )
    raise ValueError("未知 RVC_REV 模式: %r" % (mode,))
