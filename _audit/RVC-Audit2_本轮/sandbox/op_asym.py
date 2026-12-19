# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn
rng = np.random.default_rng(2)
x = rng.standard_normal((2, 8, 100)).astype(np.float32)
w = rng.standard_normal((16, 8, 5)).astype(np.float32)
bb = rng.standard_normal((16,)).astype(np.float32)

# asymmetric padding tuple
for pad in [(0,2),(2,0),(1,3),(3,1)]:
    try:
        g = vk.conv1d(x, w, bb, 1, pad, 1)
    except Exception as e:
        print(f"pad={pad} GPU EXC {type(e).__name__}: {e}")
        g = None
    n = nn._conv1d_numpy(x, w, bb, 1, pad, 1)
    if g is None:
        continue
    if g.shape != n.shape:
        print(f"pad={pad} SHAPE MISMATCH gpu={g.shape} np={n.shape}")
        continue
    d = float(np.max(np.abs(g.astype(np.float64)-n.astype(np.float64))))
    print(f"pad={pad} gpu_shape={g.shape} np_shape={n.shape} maxdiff={d:.3e}")
print("DONE")
