# -*- coding: utf-8 -*-
"""端到端变声管线冒烟测试（T39 前置框架）。

全链路：wav → 16k → hubert 特征(v2) → rmvpe f0 → (检索混合可选) → vits 合成 → wav。
运行：python runtime/tests_e2e.py [--audio path] [--model path] [--index-rate 0]
依赖 runtime/models/{hubert,rmvpe,vits}.py（三大模型实现完成后生效）。
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "assets")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_audio16k(path: str) -> np.ndarray:
    from runtime.audio import load_audio
    return load_audio(path, 16000, force_mono=True)


def extract_features(audio16k: np.ndarray, hubert, version=2):
    """对齐 RVC infer/vc/pipeline 的特征提取（hubert 帧 20ms）。"""
    t0 = time.time()
    feats = hubert.encode(audio16k[None, :], version=version)  # [1, L, D]
    print("  hubert: %s  %.2fs" % (feats.shape, time.time() - t0))
    return feats


def extract_f0(audio16k: np.ndarray, rmvpe, f0_up_key=0):
    from runtime.dsp.f0 import interp_f0
    p_len = audio16k.shape[0] // 160
    t0 = time.time()
    f0 = rmvpe.infer_from_audio(audio16k, thred=0.03)  # [F]
    print("  rmvpe f0: %s  %.2fs" % (f0.shape, time.time() - t0))
    # 对齐 pipeline.get_f0 后处理
    uv = f0 == 0
    if uv.any() and (~uv).any():
        f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
    f0 = f0 * (2 ** (f0_up_key / 12))
    f0bak = f0.copy()
    f0_mel_min = 1127 * np.log(1 + 50 / 700)
    f0_mel_max = 1127 * np.log(1 + 1100 / 700)
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
    f0_mel = np.clip(f0_mel, 1, 255)
    f0_coarse = np.rint(f0_mel).astype(np.int32)
    # pad 到 p_len
    if len(f0_coarse) < p_len:
        pad = p_len - len(f0_coarse)
        f0_coarse = np.pad(f0_coarse, (0, pad))
        f0bak = np.pad(f0bak, (0, pad))
    elif len(f0_coarse) > p_len:
        f0_coarse = f0_coarse[:p_len]
        f0bak = f0bak[:p_len]
    return f0_coarse.astype(np.int64)[None, :], f0bak.astype(np.float32)[None, :]


def synthesize(feats, f0_coarse, f0bak, vits, sid=0, seed=42):
    """feats [1,L,D] → vits infer（对齐 pipeline：2x 上采样到 10ms 帧）。"""
    from runtime.nn import interpolate_linear
    D = feats.shape[-1]
    L = feats.shape[1]
    phone = interpolate_linear(feats.transpose(0, 2, 1), scale_factor=2).transpose(0, 2, 1)  # [1,2L,D]
    P = phone.shape[1]
    # f0 截断/补齐到 P
    if f0_coarse.shape[1] > P:
        pitch = f0_coarse[:, :P]
        nsff0 = f0bak[:, :P]
    elif f0_coarse.shape[1] < P:
        pitch = np.pad(f0_coarse, ((0, 0), (0, P - f0_coarse.shape[1])))
        nsff0 = np.pad(f0bak, ((0, 0), (0, P - f0bak.shape[1])))
    else:
        pitch, nsff0 = f0_coarse, f0bak
    t0 = time.time()
    wave = vits.infer(
        phone.astype(np.float32),
        pitch,
        nsff0,
        np.array([sid], dtype=np.int64),
        seed=seed,
    )  # [1,1,480P]
    print("  vits: %s  %.2fs" % (wave.shape, time.time() - t0))
    return wave[0, 0]


def main():
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
    else:
        # BUG-006：默认测试音频缺失则即时合成（自包含）
        from runtime._test_assets import ensure_speech16k  # noqa: PLC0415
        audio_path = str(ensure_speech16k())
    model_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ASSETS, "pretrained_v2", "f0G48k.pth")
    index_rate = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

    print("== e2e: %s" % audio_path)
    audio = load_audio16k(audio_path)
    print("audio:", audio.shape, "%.2fs" % (len(audio) / 16000))

    from runtime.models.hubert import HubertEncoder
    from runtime.models.rmvpe import RMVPE
    from runtime.models.vits import SynthesizerTrn

    hubert = HubertEncoder(os.path.join(ASSETS, "hubert_base"))
    rmvpe = RMVPE(os.path.join(ASSETS, "rmvpe", "rmvpe.pt"))
    vits = SynthesizerTrn(model_path)

    feats = extract_features(audio, hubert, version=2)
    f0_coarse, f0bak = extract_f0(audio, rmvpe)
    wave = synthesize(feats, f0_coarse, f0bak, vits, sid=0)

    assert wave.ndim == 1 and wave.size > 0
    assert np.isfinite(wave).all()
    assert np.abs(wave).max() <= 1.5
    print("wave: %d samples (%.2fs @48k), peak=%.3f" % (wave.size, wave.size / 48000, np.abs(wave).max()))

    out = os.path.join(ROOT, "_tmp_e2e_out.wav")
    from runtime.dsp.audio_io import write_audio
    write_audio(out, wave, 48000)
    print("saved:", out)
    print("E2E PASS")


if __name__ == "__main__":
    main()
