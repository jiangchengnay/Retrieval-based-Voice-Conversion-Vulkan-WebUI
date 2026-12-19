# -*- coding: utf-8 -*-
import os, sys, tempfile
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np

# 1) write_audio float32 / int16
from runtime.dsp.audio_io import write_audio, load_audio
d = tempfile.mkdtemp()
for dt in [np.float32, np.float64]:
    p = os.path.join(d, f"t_{dt.__name__}.wav")
    try:
        write_audio(p, np.zeros(1000, dtype=dt), 16000)
        r = load_audio(p)
        print(f"write_audio {dt.__name__}: OK readback {r.dtype} {r.shape}")
    except Exception as e:
        print(f"write_audio {dt.__name__}: EXC {type(e).__name__}: {e}")

# 2) pipeline very short audio
from runtime.pipeline import Pipeline
from runtime.native_config import Config
pipe = Pipeline(48000, Config())
for n in [10, 100, 1000]:
    try:
        # directly test change_rms / interp on tiny
        from runtime.pipeline import change_rms
        a = np.zeros(n, np.float32); b = np.zeros(n+10, np.float32)
        c = change_rms(a, b, 16000, 16000, 0.5)
        print(f"change_rms n={n}: ok {c.shape}")
    except Exception as e:
        print(f"change_rms n={n}: EXC {type(e).__name__}: {e}")

# 3) rmvpe avg_pool2d
from runtime.models.rmvpe import avg_pool2d_2x
x = np.arange(16).reshape(1,1,4,4).astype(np.float32)
print("avg_pool2d_2x:", avg_pool2d_2x(x).ravel())
# odd dims
x2 = np.arange(15).reshape(1,1,3,5).astype(np.float32)
try:
    print("avg_pool2d odd:", avg_pool2d_2x(x2).shape)
except Exception as e:
    print("avg_pool2d odd EXC:", type(e).__name__, e)
print("DONE")
