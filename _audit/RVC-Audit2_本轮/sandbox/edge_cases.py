# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.retrieval import search_l2, FeatureIndex
from runtime.ivf_index import IVFIndex

fails=0
# k=0
db = np.random.randn(20,4).astype(np.float32)
q = np.random.randn(3,4).astype(np.float32)
for k in [0, -1]:
    try:
        s, ix = search_l2(q, db, k=k)
        print(f"search_l2 k={k}: OK shapes {s.shape} {ix.shape}")
    except Exception as e:
        print(f"search_l2 k={k}: EXC {type(e).__name__}: {e}")

# empty db
try:
    s, ix = search_l2(q, np.zeros((0,4),np.float32), k=8)
    print("empty db: OK", s.shape, ix.shape)
except Exception as e:
    print("empty db EXC:", type(e).__name__, e)

# FeatureIndex with dim=0
idx = FeatureIndex(dim=0)
try:
    r = idx.search(q, k=8)
    print("FeatureIndex dim0 search:", r[0].shape)
except Exception as e:
    print("FeatureIndex dim0 EXC:", type(e).__name__, e)

# IVF empty search
iv = IVFIndex(dim=4, nlist=4)
try:
    r = iv.search(q, k=8)
    print("IVF untrained search:", r[0].shape)
except Exception as e:
    print("IVF untrained search EXC:", type(e).__name__, e)
print("DONE")
