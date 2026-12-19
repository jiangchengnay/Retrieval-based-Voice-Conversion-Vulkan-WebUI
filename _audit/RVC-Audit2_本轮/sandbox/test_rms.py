# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.pipeline import _rms_curve, change_rms

rng = np.random.default_rng(0)
sr = 16000
# rms_curve frame count vs librosa formula 1 + len//hop
for n in [16000, 100, 16000*3]:
    x = rng.standard_normal(n).astype(np.float32)*0.1
    r = _rms_curve(x, sr)
    hop = sr//2
    fl = sr//2*2
    exp = 1 + (n + fl - fl)//hop  # librosa: 1 + len//hop (center pad)
    print(f"n={n}: rms frames={r.shape[1]} expect_librosa~{1 + n//hop}")
print("DONE")
