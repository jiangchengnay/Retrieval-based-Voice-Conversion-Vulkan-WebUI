# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import pipeline
from runtime.ivf_index import IVFIndex
from runtime.retrieval import search_l2

rng = np.random.default_rng(0)
N,D = 400, 16
v = rng.standard_normal((N,D)).astype(np.float32)
idx = IVFIndex(dim=D, nlist=8, nprobe=4)
idx.train(v); idx.add(v, np.arange(N))
q = rng.standard_normal((20,D)).astype(np.float32)
k = 8

# nprobe>1 path (slow loop)
pipeline._IVF_D2_CACHE.clear()
s, ix = pipeline._ivf_strict_search(idx, q, k=k, nprobe=4)

# brute force reference
bs, bix = search_l2(q, v, k=k)
# compare distances (allow ties)
ok = np.allclose(np.sort(s,axis=1), np.sort(bs,axis=1), atol=1e-3)
print("nprobe=4 strict vs brute dist_match:", ok)
if not ok:
    print("  got[0]:", s[0]); print("  ref[0]:", bs[0])
# also verify indices distances correct
for r in range(3):
    ds = np.linalg.norm(q[r][None,:]-v[ix[r]], axis=1)
    print(f"  row{r}: returned_dist={np.round(s[r],3)} actual={np.round(ds,3)}")
print("DONE")
