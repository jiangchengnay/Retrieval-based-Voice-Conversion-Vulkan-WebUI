# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
fails=0

# 1) resample very short / 1-sample
from runtime.dsp.resample import resample
for n in [1, 2, 8]:
    x = np.arange(n, dtype=np.float32)
    try:
        y = resample(x, 16000, 48000)
        print(f"resample n={n}: -> {y.shape}")
    except Exception as e:
        print(f"resample n={n} EXC: {type(e).__name__}: {e}")

# 2) write_audio empty
from runtime.dsp.audio_io import write_audio, load_audio
d = tempfile.mkdtemp()
try:
    p = os.path.join(d, "empty.wav")
    write_audio(p, np.zeros(0, np.float32), 16000)
    print("write_audio empty: OK", os.path.getsize(p))
except Exception as e:
    print("write_audio empty EXC:", type(e).__name__, e)

# 3) faiss_writer empty FeatureIndex
from runtime.retrieval import FeatureIndex
from runtime.faiss_writer import write_faiss_index
idx = FeatureIndex(dim=8)
try:
    p2 = os.path.join(d, "empty.index")
    write_faiss_index(idx, p2)
    print("faiss write empty: OK")
except Exception as e:
    print("faiss write empty EXC:", type(e).__name__, str(e)[:80])

# 4) interpolate_linear L_in=1
from runtime.nn import interpolate_linear
try:
    o = interpolate_linear(np.ones((1,1,1),np.float32), scale_factor=2)
    print("interp L=1:", o.shape)
except Exception as e:
    print("interp L=1 EXC:", type(e).__name__, e)

# 5) generate_mask length>total
from runtime.nn import generate_mask
m = generate_mask(10, 5)
print("generate_mask(10,5) sum:", m.sum(), "(expect 5)")

# 6) pad_reflect 0/0
from runtime.nn import pad_reflect
print("pad_reflect(0,0):", pad_reflect(np.arange(3).astype(np.float32),0,0).tolist())
print("DONE")
