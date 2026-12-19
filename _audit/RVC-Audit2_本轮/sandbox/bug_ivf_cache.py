# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import pipeline
from runtime.ivf_index import IVFIndex

pipeline._IVF_D2_CACHE.clear()
rng = np.random.default_rng(0)
N, D, k = 200, 16, 8

va = rng.standard_normal((N,D)).astype(np.float32)
idxA = IVFIndex(dim=D, nlist=8, nprobe=1); idxA.train(va); idxA.add(va, np.arange(N))
q = rng.standard_normal((30,D)).astype(np.float32)
sa, ia = pipeline._ivf_strict_search(idxA, q, k=k)

vb = (rng.standard_normal((N,D)).astype(np.float32) + 50.0)
idxB = IVFIndex(dim=D, nlist=8, nprobe=1); idxB.train(vb); idxB.add(vb, np.arange(N))
sb, ib = pipeline._ivf_strict_search(idxB, q, k=k)

pipeline._IVF_D2_CACHE.clear()
sb_ref, ib_ref = pipeline._ivf_strict_search(idxB, q, k=k)

print("B stale-cache vs fresh maxdiff scores =", float(np.max(np.abs(sb - sb_ref))))
print("B idx equal:", np.array_equal(ib, ib_ref))
print("cache keys:", list(pipeline._IVF_D2_CACHE.keys()))
print("DONE")
