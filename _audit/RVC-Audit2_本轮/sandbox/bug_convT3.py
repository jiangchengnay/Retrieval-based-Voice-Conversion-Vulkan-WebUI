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
gpu = vk.conv_transpose1d(x2, w2, bb, s, p, op, d)
ref = nn._conv_transpose1d_numpy(x2, w2, bb, s, p, op, d)

for i in [108,109,110,111,112,113]:
    print(f"col {i}: gpu={gpu[0,0,i]:.5f} ref={ref[0,0,i]:.5f} diff={abs(gpu[0,0,i]-ref[0,0,i]):.3e}")

# Now what SHOULD col 111 be? compute manually for block0.
# block0: ow0=0, ow1=112, il_lo=0, il_hi=(111+0-1)//1=110
# local conv on x[:, :, 0:111]
xk = x2[:, :, 0:111]
loc = nn._conv_transpose1d_numpy(xk, w2, bb, s, p, op, d)
print("local out len", loc.shape[2])
for i in [110,111,112,113]:
    print(f"  local col {i}: loc={loc[0,0,i]:.5f} ref={ref[0,0,i]:.5f}")

# The raw (no output_padding) conv_transpose gives mapping; compare with op=0 slice
loc0 = nn._conv_transpose1d_numpy(xk, w2, bb, s, p, 0, d)
print("local(op=0) out len", loc0.shape[2])
for i in [110,111,112]:
    print(f"  loc0 col {i}: {loc0[0,0,i]:.5f}   ref={ref[0,0,i]:.5f}")
print("DONE")
