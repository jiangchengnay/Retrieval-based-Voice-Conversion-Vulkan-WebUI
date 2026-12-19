# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.pipeline import change_rms, _rms_curve, _interp_linear_size

# change_rms with rate=0 and rate=1
rng = np.random.default_rng(0)
d1 = rng.standard_normal(16000).astype(np.float32)
d2 = rng.standard_normal(16000).astype(np.float32)
for rate in [0.0, 0.5, 1.0]:
    try:
        o = change_rms(d1, d2, 16000, 16000, rate)
        print(f"change_rms rate={rate}: shape {o.shape} finite {np.isfinite(o).all()}")
    except Exception as e:
        print(f"change_rms rate={rate} EXC: {type(e).__name__}: {e}")

# change_rms with very different lengths
o = change_rms(rng.standard_normal(1600).astype(np.float32),
               rng.standard_normal(48000).astype(np.float32), 16000, 48000, 0.5)
print("change_rms diff sr/len:", o.shape)

# _interp_linear_size to 0
try:
    o = _interp_linear_size(np.zeros((1,10),np.float32), 0)
    print("interp to 0:", o.shape)
except Exception as e:
    print("interp to 0 EXC:", type(e).__name__, e)
print("DONE")
