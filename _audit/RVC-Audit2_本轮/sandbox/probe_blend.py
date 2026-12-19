# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.retrieval import search_l2, FeatureIndex

# k > N: search_l2 pads with inf and -1 indices
db = np.random.randn(3,4).astype(np.float32)
q = np.random.randn(2,4).astype(np.float32)
s, ix = search_l2(q, db, k=8)
print("k>N scores:", s[0])
print("k>N indices:", ix[0])
# pipeline blend: w = (1/score)^2 -> inf for -1 padding
w = np.square(1.0/np.maximum(s, 1e-6))
w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
print("blend w row0:", w[0], "sum", w[0].sum())
# out = sum(db[ix]*w) with ix=-1 -> db[-1] is last row (WRONG!)
blk = db[np.clip(ix,0,None)]
out = np.sum(blk * w[:,:,None], axis=1)
print("blend out (ix=-1 mapped to db[-1]):", out[0])
# correct: should exclude -1
print("DONE")
