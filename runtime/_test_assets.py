# -*- coding: utf-8 -*-
"""测试资产 fixture（BUG-006 修复）：按需生成测试用音频，自包含。

背景：多个测试套件（tests_vc / tests_pipeline / tests_e2e /
tests_vits_train / tests_vits_train_r4 / models/tests_weightnorm_train）
依赖项目根的 `_tmp_test_speech16k.wav` / `_tmp_test_sine16k.wav`，但仓库
未提供、也无生成逻辑 → 干净 checkout 上这些套件崩溃或永久 SKIP（覆盖为零）。
本模块提供 `ensure_speech16k()` / `ensure_sine16k()`，缺失时即时合成，
使测试自包含。

用法：
    from runtime._test_assets import ensure_speech16k, ensure_sine16k
    p = ensure_speech16k()   # 返回 Path，存在即可用
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # projects/rvc-vulkan
SPEECH16K = ROOT / "_tmp_test_speech16k.wav"
SINE16K = ROOT / "_tmp_test_sine16k.wav"


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    from runtime.dsp.audio_io import write_audio
    write_audio(str(path), np.asarray(x, dtype=np.float32), sr)


def ensure_speech16k(force: bool = False) -> Path:
    """确保 3s@16k speech-like 合成音频存在（f0 sweep + 谐波 + AM）。"""
    if SPEECH16K.exists() and not force:
        return SPEECH16K
    sr = 16000
    t = np.arange(int(sr * 3.0)) / sr
    f0 = 120 + 40 * np.sin(2 * np.pi * 1.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = (0.3 * np.sin(phase) + 0.15 * np.sin(2 * phase)
         + 0.08 * np.sin(3 * phase))
    x = (x * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    _write_wav(SPEECH16K, x, sr)
    return SPEECH16K


def ensure_sine16k(force: bool = False) -> Path:
    """确保 4s@16k 220Hz 正弦音频存在（训练冒烟用，有稳定音高）。"""
    if SINE16K.exists() and not force:
        return SINE16K
    sr = 16000
    t = np.arange(int(sr * 4.0)) / sr
    x = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    _write_wav(SINE16K, x, sr)
    return SINE16K


if __name__ == "__main__":
    print("speech16k:", ensure_speech16k(force=True))
    print("sine16k:  ", ensure_sine16k(force=True))
