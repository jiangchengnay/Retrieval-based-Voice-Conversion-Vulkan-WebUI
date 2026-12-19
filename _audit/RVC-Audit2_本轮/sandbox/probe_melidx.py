# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
# mel_spectrogram_torch vs dsp.mel.mel_spectrogram (HTK path) — check consistency of two mel impls
from runtime.train.mel_processing import spectrogram_torch, mel_spectrogram_torch
from runtime.dsp.mel import mel_spectrogram

rng=np.random.default_rng(0)
y = rng.standard_normal((1, 16000)).astype(np.float32)*0.3
m1 = mel_spectrogram_torch(y, 2048, 128, 48000, 480, 2048, 0.0, None, center=False)
print("train mel:", m1.shape, m1.dtype)
# inference-side dsp mel (uses stft center)
m2 = mel_spectrogram(y[0], 48000, 2048, 480, 2048, 128, 0.0, None, center=True)
print("dsp mel:", m2.shape, m2.dtype)

# check train mel reflect pad requires len>pad
try:
    m3 = mel_spectrogram_torch(rng.standard_normal((1, 100)).astype(np.float32), 2048, 128, 48000, 480, 2048, 0.0, None, center=False)
    print("short train mel OK", m3.shape)
except Exception as e:
    print("short train mel EXC:", type(e).__name__, e)
print("DONE")
