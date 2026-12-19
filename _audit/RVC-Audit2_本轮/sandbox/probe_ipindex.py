# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.retrieval import FeatureIndex, search_l2

# FeatureIndex accepts metric="IP" but search() always uses search_l2 (L2)
d = tempfile.mkdtemp()
rng = np.random.default_rng(0)
v = rng.standard_normal((20, 8)).astype(np.float32)
idx = FeatureIndex(dim=8, metric="IP")
idx.add(v)
p = os.path.join(d, "ip.npz")
idx.save(p)
idx2 = FeatureIndex.load(p)
print("loaded metric:", idx2.metric)
q = rng.standard_normal((3, 8)).astype(np.float32)
s, ix = idx2.search(q, k=4)
# For IP, nearest should be max inner product; for L2, min distance
# compute both
ip = q @ v.T
ip_top = np.argsort(-ip, axis=1)[:, :4]
l2_top = ix
print("search returns (L2 order):", l2_top[0])
print("IP order would be       :", ip_top[0])
print("MISMATCH (IP index searched as L2):", not np.array_equal(l2_top, ip_top))
print("DONE")
