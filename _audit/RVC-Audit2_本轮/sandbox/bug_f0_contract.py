# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.pipeline import Pipeline
from runtime.native_config import Config
from runtime.dsp.f0 import f0_autocorrelation

pipe = Pipeline(48000, Config())
rng = np.random.default_rng(0)

# 真实场景：seg 长度使得 f0 帧数 > p_len（floor vs ceil 差）
# p_len = len//160；f0 帧 = ceil(len/160)。len=16001 -> p_len=100, f0=101
for length in [16000, 16001, 16040, 16160]:
    x = (0.3*np.sin(2*np.pi*220*np.arange(length)/16000)).astype(np.float64)
    p_len = length // 160
    f0 = f0_autocorrelation(x, 16000, time_step=0.01)
    fc, fb = pipe.get_f0(x, p_len, 0, "pm")
    print(f"len={length} p_len={p_len} raw_f0={len(f0)} -> get_f0 returned {fc.shape[0]} (expect {p_len})")
print("DONE")
