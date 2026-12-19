# -*- coding: utf-8 -*-
"""Speaker Space Augmentation（numpy 版）——训练时给 HuBERT 特征加说话人方向扰动。

背景：RVC 训练时输入特征和目标音频来自同一段，模型只学恒等映射。
推理时输入是外部说话人，特征分布完全不同，模型不会转换。

方案：训练时给 phone 特征加"说话人方向扰动"：
    phone_aug = phone + lambda * (mu_other - mu_target) + epsilon

其中：
- mu_target：目标说话人的 HuBERT 特征均值
- mu_other：外部说话人的 HuBERT 特征均值（从外部说话人池随机抽取）
- lambda：扰动强度，随训练步数从 lam_min 升到 lam_max
- epsilon：小噪声，防止过拟合

本文件是 E:/valkyr-api-python/projects/_refs/RVC-official-aug/train/speaker_aug.py
的 numpy 移植版，接口保持一致（to/from_config 保留，device 参数仅为兼容而忽略）。
训练走 Vulkan 后端，禁止 import torch。

用法：
    from runtime.train.speaker_aug import SpeakerAug
    aug = SpeakerAug.from_config(hps.aug, spk_dirs_path)
    phone_aug, aug_mask = aug(phone, global_step)   # phone: np.float32 (B, T, 768)
"""

import os
import json
import logging

import numpy as np

logger = logging.getLogger(__name__)


def _rand_int(rng, low, high, size):
    """兼容 np.random.Generator（integers）与 RandomState（randint）。"""
    if hasattr(rng, "integers"):
        return rng.integers(low, high, size=size)
    return rng.randint(low, high, size=size)


class SpeakerAug:
    """说话人方向扰动。可选开关，enable=False 时零回归（原样返回输入）。"""

    def __init__(self, spk_dirs, enable=False, p=0.5, lam_min=0.0, lam_max=1.0,
                 lam_schedule="linear", lam_warmup_steps=2000,
                 lam_total_steps=10000, noise=0.0, keep_clean_ratio=0.3,
                 rng=None):
        self.enable = enable
        self.p = p
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.lam_schedule = lam_schedule
        self.lam_warmup_steps = lam_warmup_steps
        self.lam_total_steps = lam_total_steps
        self.noise = noise
        self.keep_clean_ratio = keep_clean_ratio

        if spk_dirs is not None:
            self.spk_dirs = np.asarray(spk_dirs, dtype=np.float32)
            if self.spk_dirs.ndim != 2:
                raise ValueError(f"spk_dirs must be 2D, got {self.spk_dirs.shape}")
        else:
            self.spk_dirs = None

        # 随机源：可注入（测试可复现），默认自建 Generator
        self.rng = rng if rng is not None else np.random.default_rng()

        self._current_lam = lam_min
        if enable and self.spk_dirs is not None:
            logger.info("[SpeakerAug] enabled, K=%d, p=%.2f, lam=%.2f->%.2f, warmup=%d, noise=%.4f",
                        self.spk_dirs.shape[0], p, lam_min, lam_max,
                        lam_warmup_steps, noise)

    def to(self, device):
        """接口兼容 torch 版：numpy 无设备概念，空操作。"""
        return self

    @classmethod
    def from_config(cls, aug_cfg, spk_dirs_path, device="cpu", rng=None):
        if aug_cfg is None or not getattr(aug_cfg, "enable", False):
            return cls(None, enable=False, rng=rng)
        if not os.path.isfile(spk_dirs_path):
            logger.warning("[SpeakerAug] enable=True but spk_dirs not found: %s, disabling",
                           spk_dirs_path)
            return cls(None, enable=False, rng=rng)
        spk_dirs = np.load(spk_dirs_path).astype(np.float32)
        if spk_dirs.ndim != 2:
            raise ValueError(f"spk_dirs must be 2D, got {spk_dirs.shape}")
        logger.info("[SpeakerAug] loaded spk_dirs: %s", spk_dirs.shape)
        return cls(
            spk_dirs,
            enable=True,
            p=float(getattr(aug_cfg, "p", 0.5)),
            lam_min=float(getattr(aug_cfg, "lam_min", 0.0)),
            lam_max=float(getattr(aug_cfg, "lam_max", 1.0)),
            lam_schedule=str(getattr(aug_cfg, "lam_schedule", "linear")),
            lam_warmup_steps=int(getattr(aug_cfg, "lam_warmup_steps", 2000)),
            lam_total_steps=int(getattr(aug_cfg, "lam_total_steps", 10000)),
            noise=float(getattr(aug_cfg, "noise", 0.0)),
            keep_clean_ratio=float(getattr(aug_cfg, "keep_clean_ratio", 0.3)),
            rng=rng,
        ).to(device)

    def current_lambda(self, global_step):
        """按 schedule 计算当前扰动强度。linear 用 lam_warmup_steps，cosine 用 lam_total_steps。"""
        if not self.enable:
            return 0.0
        if self.lam_schedule == "constant":
            return self.lam_max
        if self.lam_schedule == "cosine":
            t = min(global_step / max(self.lam_total_steps, 1), 1.0)
            ratio = 0.5 * (1.0 - np.cos(np.pi * t))
            return self.lam_min + (self.lam_max - self.lam_min) * ratio
        t = min(global_step / max(self.lam_warmup_steps, 1), 1.0)
        return self.lam_min + (self.lam_max - self.lam_min) * t

    def update_lambda(self, global_step):
        self._current_lam = self.current_lambda(global_step)
        return self._current_lam

    def __call__(self, phone, global_step=None, rng=None):
        """对 phone 施加说话人方向扰动。

        Args:
            phone: np.float32 数组 (B, T, D)。D 必须等于 spk_dirs 的维度（768）。
            global_step: 若给出则先更新 lambda；否则沿用 _current_lam。
            rng: 可选，覆盖实例随机源（便于测试复现）。

        Returns:
            (augmented_phone, aug_mask)：
            - augmented_phone: 同 shape 新数组（不改动输入 phone）；
            - aug_mask: bool (B,)，标记哪些 batch 元素被扰动。
        """
        phone = np.asarray(phone, dtype=np.float32)
        if not self.enable or self.spk_dirs is None or phone.size == 0:
            return phone, np.zeros(phone.shape[0], dtype=bool)

        if phone.ndim != 3:
            raise ValueError(f"phone must be (B, T, D), got {phone.shape}")
        B, T, D = phone.shape
        if D != self.spk_dirs.shape[1]:
            raise ValueError(f"phone dim {D} != spk_dirs dim {self.spk_dirs.shape[1]}")

        if global_step is not None:
            self.update_lambda(global_step)
        lam = self._current_lam
        if lam <= 1e-8:
            return phone, np.zeros(B, dtype=bool)

        rng = rng if rng is not None else self.rng
        rand_p = rng.random(B)
        clean_mask = rng.random(B) < self.keep_clean_ratio
        aug_mask = (rand_p < self.p) & (~clean_mask)

        if not aug_mask.any():
            return phone, aug_mask

        n_aug = int(aug_mask.sum())
        dir_idx = _rand_int(rng, 0, self.spk_dirs.shape[0], n_aug)
        dirs = self.spk_dirs[dir_idx]

        phone_aug = phone.copy()
        phone_aug[aug_mask] = phone[aug_mask] + lam * dirs[:, None, :]
        if self.noise > 0:
            phone_aug[aug_mask] = phone_aug[aug_mask] + (
                rng.standard_normal(phone_aug[aug_mask].shape).astype(np.float32)
                * np.float32(self.noise))

        return phone_aug, aug_mask


def build_spk_dirs(target_feat_dir, other_feat_dirs, max_frames_per_file=500):
    """离线工具：从特征目录算说话人方向向量。

    对每个 other 目录：d = mu_other - mu_target，再归一化为单位方向。
    返回 np.float32 (K, 768)。
    """
    def _mean_feat(feat_dir):
        if not os.path.isdir(feat_dir):
            raise FileNotFoundError(feat_dir)
        names = sorted(f for f in os.listdir(feat_dir) if f.endswith(".npy"))
        if not names:
            raise ValueError(f"no .npy files in {feat_dir}")
        feats = []
        rng = np.random.default_rng(0)
        for name in names:
            a = np.load(os.path.join(feat_dir, name)).astype(np.float32)
            if a.ndim != 2 or a.shape[1] != 768:
                continue
            if a.shape[0] > max_frames_per_file:
                idx = rng.choice(a.shape[0], max_frames_per_file, replace=False)
                a = a[idx]
            feats.append(a)
        if not feats:
            raise ValueError(f"no valid feature in {feat_dir}")
        all_feats = np.concatenate(feats, axis=0)
        return all_feats.mean(axis=0)

    logger.info("computing target mean from %s", target_feat_dir)
    mu_target = _mean_feat(target_feat_dir)

    dirs = []
    for other_dir in other_feat_dirs:
        logger.info("computing other mean from %s", other_dir)
        mu_other = _mean_feat(other_dir)
        d = mu_other - mu_target
        n = np.linalg.norm(d) + 1e-9
        dirs.append(d / n)
    spk_dirs = np.stack(dirs, axis=0).astype(np.float32)
    logger.info("spk_dirs shape: %s", spk_dirs.shape)
    return spk_dirs


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True)
    p.add_argument("--others", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-frames", type=int, default=500)
    args = p.parse_args()
    spk_dirs = build_spk_dirs(args.target, args.others, args.max_frames)
    np.save(args.out, spk_dirs)
    print(f"saved {spk_dirs.shape} to {args.out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
