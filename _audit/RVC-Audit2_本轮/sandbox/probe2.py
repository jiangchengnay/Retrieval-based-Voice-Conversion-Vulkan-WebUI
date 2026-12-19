# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np

# 1) resample 2D vs 1D per-channel consistency
from runtime.dsp.resample import resample
rng=np.random.default_rng(0)
x2 = rng.standard_normal((3, 1000)).astype(np.float64)
y2 = resample(x2, 16000, 48000, method="fft")
y_ch = np.stack([resample(x2[c], 16000, 48000, method="fft") for c in range(3)])
print("resample 2D vs per-ch maxdiff:", float(np.max(np.abs(y2 - y_ch))))

# 2) slicer basic
from runtime.dsp.slicer import Slicer
sr=16000
t=np.arange(sr*3)/sr
x=np.concatenate([0.3*np.sin(2*np.pi*220*t[:sr]), np.zeros(sr), 0.3*np.sin(2*np.pi*220*t[:sr])])
sl=Slicer(sr=sr)
chunks=sl.slice(x)
print("slicer chunks:", len(chunks), "lens:", [len(c) for c in chunks])

# 3) interpolate_linear scale_factor非2
from runtime.nn import interpolate_linear
a = rng.standard_normal((1,4,10)).astype(np.float32)
for sf in [1.5, 2.0, 3.0, 2.5]:
    try:
        o = interpolate_linear(a, scale_factor=sf)
        print(f"interp sf={sf}: shape {o.shape} (expect {int(10*sf)})")
    except Exception as e:
        print(f"interp sf={sf} EXC:", type(e).__name__, e)

# 4) pad_reflect with pad >= len
from runtime.nn import pad_reflect
try:
    o = pad_reflect(np.arange(3).astype(np.float32), 5, 5)
    print("pad_reflect pad=5 len=3:", o)
except Exception as e:
    print("pad_reflect EXC:", type(e).__name__, e)
print("DONE")
