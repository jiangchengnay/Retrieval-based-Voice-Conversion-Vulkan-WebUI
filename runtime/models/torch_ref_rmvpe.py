# -*- coding: utf-8 -*-
"""RMVPE torch 参考推理（对照用，须在 .tmp_torch_venv 中运行）。

用法：``<venv>/python.exe runtime/models/torch_ref_rmvpe.py <model.pt> <out.npz>``

功能：
    用原版 ``infer/rmvpe.py`` 的 torch 网络（E2E/DeepUnet/BiGRU）对同一段
    440Hz 正弦做完整推理（mel 由 torch.stft 计算；mel_basis 用本仓库
    runtime/dsp/mel 的 HTK 实现构造——与 librosa.filters.mel 数值等价，
    venv 未安装 librosa/scipy，故以 sys.modules 伪造其 import 面），
    把输入音频与 f0 结果保存到 npz，供 tests_rmvpe.py 对照。

    librosa.util / scipy.signal 的函数在 CPU torch.stft 路径不会被调用，
    仅需模块存在以满足顶层 import；librosa.filters.mel 用等价矩阵替换。
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # projects/rvc-vulkan
sys.path.insert(0, str(ROOT))

# ---- 伪造 librosa / scipy.signal 的 import 面（venv 未安装，CPU 路径用不到真实现）----
librosa = types.ModuleType("librosa")
librosa.util = types.ModuleType("librosa.util")
librosa.util.normalize = lambda x, axis=None: x
librosa.util.pad_center = lambda x, size, axis=-1: x
librosa.util.tiny = lambda x: 1e-5
librosa.filters = types.ModuleType("librosa.filters")


def _librosa_mel(sr, n_fft, n_mels, fmin, fmax, htk=False, norm="slaney", dtype=np.float32):
    from runtime.dsp.mel import mel_filter_bank

    W = mel_filter_bank(sr, n_fft, n_mels, fmin, fmax)
    return np.asarray(W, dtype=dtype)


librosa.filters.mel = _librosa_mel

scipy = types.ModuleType("scipy")
scipy.signal = types.ModuleType("scipy.signal")
scipy.signal.get_window = lambda *a, **k: np.hanning(a[0])

for _name, _mod in (
    ("librosa", librosa), ("librosa.util", librosa.util),
    ("librosa.filters", librosa.filters), ("scipy", scipy),
    ("scipy.signal", scipy.signal),
):
    sys.modules[_name] = _mod

import torch  # noqa: E402

from infer.rmvpe import RMVPE  # noqa: E402


def main():
    model_path, out_npz = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3 and sys.argv[3] != "-":
        in_npz = sys.argv[3]
        x = np.load(in_npz, allow_pickle=True)["x"].astype(np.float32)
        x = np.ascontiguousarray(x)
    else:
        sr = 16000
        t = np.arange(sr) / sr
        x = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    torch.set_num_threads(max(1, os.cpu_count() or 4))
    rmvpe = RMVPE(model_path, is_half=False, device="cpu")
    with torch.no_grad():
        f0 = rmvpe.infer_from_audio(x, thred=0.03)
    f0 = np.asarray(f0, dtype=np.float32)
    np.savez(out_npz, x=x, f0=f0)
    print(f"torch_ref: len={len(x)}, f0 shape {f0.shape}, voiced {int((f0 > 0).sum())} frames, "
          f"mean voiced f0 {float(f0[f0 > 0].mean()) if (f0 > 0).any() else 0:.3f}")
    print("TORCH_REF_OK")


if __name__ == "__main__":
    main()