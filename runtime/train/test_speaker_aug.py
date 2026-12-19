# -*- coding: utf-8 -*-
"""runtime/train/speaker_aug.py 单元测试（unittest，无需 pytest）。

运行：
    python -m unittest runtime.train.test_speaker_aug -v
"""

import os
import tempfile
import unittest

import numpy as np

from runtime.train.speaker_aug import SpeakerAug, build_spk_dirs

D = 768


def _rng(seed=0):
    return np.random.default_rng(seed)


class TestSpeakerAug(unittest.TestCase):
    # ---- 用例 1：enable=False 零回归，返回输入且 mask 全 False ----------
    def test_disabled_is_identity(self):
        phone = _rng(1).standard_normal((4, 10, D)).astype(np.float32)
        aug = SpeakerAug(None, enable=False, rng=_rng(2))
        out, mask = aug(phone, global_step=99999)
        self.assertIs(out, phone)
        self.assertEqual(mask.shape, (4,))
        self.assertFalse(mask.any())
        # current_lambda 关闭时恒为 0
        self.assertEqual(aug.current_lambda(99999), 0.0)

    # ---- 用例 2：current_lambda 三种 schedule 的边界与曲线 ----------------
    def test_current_lambda_schedules(self):
        dirs = np.eye(1, D, dtype=np.float32)  # (1, 768)

        # linear：warmup 内线性升到 lam_max，之后饱和
        aug = SpeakerAug(dirs, enable=True, lam_schedule="linear",
                         lam_min=0.0, lam_max=1.0, lam_warmup_steps=1000,
                         lam_total_steps=9999, rng=_rng(0))
        self.assertAlmostEqual(aug.current_lambda(0), 0.0, places=6)
        self.assertAlmostEqual(aug.current_lambda(500), 0.5, places=6)
        self.assertAlmostEqual(aug.current_lambda(1000), 1.0, places=6)
        self.assertAlmostEqual(aug.current_lambda(5000), 1.0, places=6)

        # cosine：t 按 lam_total_steps 归一，t=1 处到 lam_max，t=0.5 处为 0.5
        aug = SpeakerAug(dirs, enable=True, lam_schedule="cosine",
                         lam_min=0.0, lam_max=1.0, lam_warmup_steps=1,
                         lam_total_steps=1000, rng=_rng(0))
        self.assertAlmostEqual(aug.current_lambda(0), 0.0, places=6)
        self.assertAlmostEqual(aug.current_lambda(500), 0.5, places=6)
        self.assertAlmostEqual(aug.current_lambda(1000), 1.0, places=6)

        # constant：始终 lam_max
        aug = SpeakerAug(dirs, enable=True, lam_schedule="constant",
                         lam_min=0.0, lam_max=0.7, rng=_rng(0))
        self.assertAlmostEqual(aug.current_lambda(0), 0.7, places=6)
        self.assertAlmostEqual(aug.current_lambda(10 ** 9), 0.7, places=6)

    # ---- 用例 3：lambda≈0 时零扰动 ---------------------------------------
    def test_zero_lambda_no_change(self):
        phone = _rng(3).standard_normal((3, 8, D)).astype(np.float32)
        dirs = np.ones((2, D), dtype=np.float32) / np.sqrt(D)
        aug = SpeakerAug(dirs, enable=True, p=1.0, keep_clean_ratio=0.0,
                         lam_min=0.0, lam_max=1.0, lam_warmup_steps=1000,
                         rng=_rng(4))
        out, mask = aug(phone, global_step=0)  # linear 起点 lambda=0
        self.assertIs(out, phone)
        self.assertFalse(mask.any())

    # ---- 用例 4：扰动方向/幅度正确，且不原地修改输入 ----------------------
    def test_augmentation_direction_and_no_inplace(self):
        phone = _rng(5).standard_normal((2, 6, D)).astype(np.float32)
        phone_orig = phone.copy()
        d0 = np.zeros(D, dtype=np.float32)
        d0[0] = 1.0
        d1 = np.zeros(D, dtype=np.float32)
        d1[1] = 1.0
        dirs = np.stack([d0, d1], axis=0)  # (2, 768)

        aug = SpeakerAug(dirs, enable=True, p=1.0, keep_clean_ratio=0.0,
                         lam_min=1.0, lam_max=1.0, noise=0.0, rng=_rng(6))
        out, mask = aug(phone, global_step=100)

        self.assertEqual(mask.tolist(), [True, True])
        self.assertEqual(out.shape, phone.shape)
        self.assertEqual(out.dtype, np.float32)
        # 输入未被改写
        np.testing.assert_array_equal(phone, phone_orig)
        # 每个被扰动样本的增量 = lambda * 某个单位方向（lam=1，逐帧相同）
        delta = out - phone
        np.testing.assert_allclose(delta[0, 0], delta[0, 1])  # 帧间一致
        np.testing.assert_allclose(delta[1, 0], delta[1, 1])
        for b in range(2):
            got = delta[b, 0]
            nz = np.flatnonzero(np.abs(got) > 1e-6)
            self.assertEqual(nz.size, 1)              # 只有一个非零维
            self.assertIn(int(nz[0]), (0, 1))         # 落在 d0/d1 之一
            self.assertAlmostEqual(float(got[nz[0]]), 1.0, places=5)

    # ---- 用例 5：keep_clean_ratio / p 的比例控制 --------------------------
    def test_p_and_keep_clean_ratio(self):
        B = 2000
        phone = np.zeros((B, 4, D), dtype=np.float32)
        dirs = np.eye(1, D, dtype=np.float32)

        # keep_clean_ratio=1：全部保持干净
        aug = SpeakerAug(dirs, enable=True, p=1.0, keep_clean_ratio=1.0,
                         lam_min=1.0, lam_max=1.0, rng=_rng(7))
        _, mask = aug(phone, global_step=100)
        self.assertEqual(int(mask.sum()), 0)

        # keep_clean_ratio=0, p=0.3：比例约 0.3
        aug = SpeakerAug(dirs, enable=True, p=0.3, keep_clean_ratio=0.0,
                         lam_min=1.0, lam_max=1.0, rng=_rng(8))
        out, mask = aug(phone, global_step=100)
        ratio = mask.mean()
        self.assertAlmostEqual(float(ratio), 0.3, delta=0.05)
        # 干净样本保持原值（全零）
        clean = ~mask
        np.testing.assert_array_equal(out[clean], phone[clean])

    # ---- 用例 6：build_spk_dirs 正确性 + 维度校验 + noise 生效 ------------
    def test_build_spk_dirs_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            tgt = os.path.join(td, "target")
            oth = os.path.join(td, "other")
            os.makedirs(tgt)
            os.makedirs(oth)

            # target 均值 = 全 0；other 均值 = 沿第 0 维为 3 的常量
            t = _rng(9).standard_normal((300, D)).astype(np.float32)
            t -= t.mean(axis=0, keepdims=True)          # 目标均值归零
            np.save(os.path.join(tgt, "a.npy"), t)
            o = np.zeros((200, D), dtype=np.float32)
            o[:, 0] = 3.0
            np.save(os.path.join(oth, "b.npy"), o)

            # max_frames_per_file 取大于两目录帧数，避免随机抽样破坏均值归零
            dirs = build_spk_dirs(tgt, [oth], max_frames_per_file=500)
            self.assertEqual(dirs.shape, (1, D))
            self.assertEqual(dirs.dtype, np.float32)
            # 方向 = +e0 且单位范数
            self.assertAlmostEqual(float(np.linalg.norm(dirs[0])), 1.0, places=5)
            self.assertAlmostEqual(float(dirs[0, 0]), 1.0, places=5)

            # 维度不匹配时 __call__ 抛 ValueError
            aug = SpeakerAug(dirs, enable=True, p=1.0, keep_clean_ratio=0.0,
                             lam_min=1.0, lam_max=1.0, rng=_rng(10))
            with self.assertRaises(ValueError):
                aug(np.zeros((2, 3, 512), dtype=np.float32), global_step=100)

            # 构造非二维 spk_dirs 抛 ValueError
            with self.assertRaises(ValueError):
                SpeakerAug(np.zeros((3,), dtype=np.float32), enable=True)

        # noise>0 时扰动含随机项（多次调用结果不同）
        phone = np.zeros((8, 4, D), dtype=np.float32)
        d = np.eye(1, D, dtype=np.float32)
        # lambda 必须非零：模块（同 torch 版）在 lam<=1e-8 时提前返回，噪声不生效
        aug = SpeakerAug(d, enable=True, p=1.0, keep_clean_ratio=0.0,
                         lam_min=0.5, lam_max=0.5, noise=0.1, rng=_rng(11))
        out1, mask1 = aug(phone, global_step=100)
        out2, mask2 = aug(phone, global_step=100)
        self.assertTrue(mask1.any())
        self.assertGreater(float(np.abs(out1 - out2).max()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
