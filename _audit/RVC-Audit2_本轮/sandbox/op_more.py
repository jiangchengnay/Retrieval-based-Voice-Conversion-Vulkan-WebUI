# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk, nn
rng=np.random.default_rng(11)
fails=0
def chk(name,g,n,tol=1e-4):
    global fails
    if g.shape!=n.shape:
        print(f"{name}: SHAPE gpu={g.shape} np={n.shape}"); fails+=1; return
    d=float(np.max(np.abs(g.astype(np.float64)-n.astype(np.float64))))
    if d>tol:
        print(f"{name}: DIFF {d:.3e}"); fails+=1
    else:
        print(f"OK {name} maxdiff={d:.3e}")

# add/mul/add_inplace/mul_inplace
a=rng.standard_normal((1000,)).astype(np.float32); b=rng.standard_normal((1000,)).astype(np.float32)
chk("add", vk.add(a,b), a+b)
chk("mul", vk.mul(a,b), a*b)
chk("add_inplace", vk.add_inplace(a.copy(),b), a+b)
chk("mul_inplace", vk.mul_inplace(a.copy(),b), a*b)
chk("relu", vk.relu(a), np.maximum(a,0))

# embedding
tbl=rng.standard_normal((20,8)).astype(np.float32)
ids=rng.integers(0,20,(5,7)).astype(np.int64)
chk("embedding", vk.embedding(ids,tbl), tbl[ids])

# conv1d_groups (via BatchRunner? or context) — check existence
print("has conv1d_groups:", hasattr(vk.VulkanContext,"conv1d_groups"))
print("DONE fails=",fails)
