# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk

ctx = vk.get_context()
fails = 0
# BatchRunner conv1d vs numpy
rng = np.random.default_rng(3)
def chk(name, g, n, tol=1e-4):
    global fails
    if hasattr(g,'numpy'): g = g.numpy()
    if g.shape != n.shape:
        print(f"{name}: SHAPE {g.shape} vs {n.shape}"); fails+=1; return
    d = float(np.max(np.abs(g.astype(np.float64)-n.astype(np.float64))))
    print(f"{'OK' if d<tol else 'DIFF'} {name} maxdiff={d:.3e}")
    if d>=tol: fails+=1

# BatchRunner conv1d groups?
from runtime import nn
x = rng.standard_normal((1,8,64)).astype(np.float32)
w = rng.standard_normal((16,8,3)).astype(np.float32)
b = rng.standard_normal((16,)).astype(np.float32)
br = vk.BatchRunner(ctx)
o = br.conv1d(x, w, b, padding=1)
br.commit()
chk("BatchRunner conv1d", o.numpy(), nn._conv1d_numpy(x,w,b,1,1,1))
br.release()

# BatchRunner conv2d
x2 = rng.standard_normal((1,4,16,16)).astype(np.float32)
w2 = rng.standard_normal((8,4,3,3)).astype(np.float32)
br = vk.BatchRunner(ctx)
o = br.conv2d(x2, w2, None, padding=1)
br.commit()
chk("BatchRunner conv2d", o.numpy(), nn._conv2d_numpy(x2,w2,None,1,1,1))
br.release()
print("fails=", fails, "DONE")
