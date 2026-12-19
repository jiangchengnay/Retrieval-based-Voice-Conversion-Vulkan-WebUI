# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.pipeline import Pipeline
from runtime.native_config import Config

pipe = Pipeline(48000, Config())
# 构造 p_len 远小于 f0 帧数的情况
# f0 帧数 = ceil(len/160)；p_len 由调用方给
x = np.random.randn(16000*2).astype(np.float64)  # 2s -> 200 f0 帧
try:
    fc, fb = pipe.get_f0(x, p_len=50, f0_up_key=0, f0_method="pm")
    print("p_len=50 (f0=200): OK shapes", fc.shape, fb.shape)
except Exception as e:
    print("p_len=50 EXC:", type(e).__name__, e)
try:
    fc, fb = pipe.get_f0(x, p_len=300, f0_up_key=0, f0_method="pm")
    print("p_len=300 (f0=200): OK shapes", fc.shape, fb.shape)
except Exception as e:
    print("p_len=300 EXC:", type(e).__name__, e)
print("DONE")
