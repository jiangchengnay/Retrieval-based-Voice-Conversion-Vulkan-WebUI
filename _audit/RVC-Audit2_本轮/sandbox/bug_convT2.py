# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn

rng = np.random.default_rng(7)
x2 = rng.standard_normal((2, 8, 200)).astype(np.float32)
w2 = rng.standard_normal((8, 16, 4)).astype(np.float32)
bb = rng.standard_normal((16,)).astype(np.float32)

vk._GRID_POINTS_MAX = 4000
s, p, op, d = 1, 0, 1, 1
B, C_in, L = x2.shape
C_out = w2.shape[1]; K = w2.shape[2]
oL = (L-1)*s - 2*p + d*(K-1) + op + 1
limit = vk._GRID_POINTS_MAX * 9 // 10
per_block = max(1, limit // max(1, B*C_out))
chunk = min(oL, max(1, per_block))
print(f"oL={oL} chunk={chunk} n_blocks={(oL+chunk-1)//chunk}")

gpu = vk.conv_transpose1d(x2, w2, bb, s, p, op, d)
ref = nn._conv_transpose1d_numpy(x2, w2, bb, s, p, op, d)
diff = np.abs(gpu.astype(np.float64)-ref.astype(np.float64))
# per global output col
percol = diff.max(axis=(0,1))
bad = np.where(percol > 1e-3)[0]
print("bad cols:", bad[:50], "count", len(bad))
# block boundaries
for k in range((oL+chunk-1)//chunk):
    ow0=k*chunk; ow1=min(oL,ow0+chunk)
    print(f"block {k}: ow0={ow0} ow1={ow1}")
print("DONE")
