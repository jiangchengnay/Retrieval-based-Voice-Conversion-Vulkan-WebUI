# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import nn

rng=np.random.default_rng(0)
# group_norm C not divisible
x = rng.standard_normal((2,6,4)).astype(np.float32)
g = rng.standard_normal((6,)).astype(np.float32)
b = rng.standard_normal((6,)).astype(np.float32)
# ref
def ref_gn(x,g,b,G,eps=1e-5):
    B,C = x.shape[0], x.shape[1]
    sp = x.shape[2:]
    xr = x.reshape(B,G,C//G,*sp)
    axes = tuple(range(2, xr.ndim))
    m = xr.mean(axis=axes, keepdims=True); v = xr.var(axis=axes, keepdims=True)
    xn = (xr-m)/np.sqrt(v+eps)
    gg = g.reshape(1,G,C//G,*([1]*len(sp))); bb = b.reshape(1,G,C//G,*([1]*len(sp)))
    return (xn*gg+bb).reshape(x.shape)
for G in [1,2,3,6]:
    out = nn.group_norm(x,g,b,G)
    ref = ref_gn(x,g,b,G)
    print(f"group_norm G={G}: maxdiff {float(np.max(np.abs(out-ref))):.3e}")
# non-divisible
try:
    nn.group_norm(x,g,b,4)
    print("G=4 (non-div): NOT rejected (BAD)")
except ValueError as e:
    print("G=4 non-div rejected OK")
print("DONE")
