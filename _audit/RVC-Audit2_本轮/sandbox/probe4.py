# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np

# 1) torch_compat: load_pth roundtrip of a real model — check lazy vs eager match
import torch_compat as tc
CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
e = tc.load_pth(CKPT)
w = e.get("model", e)
keys = list(w.keys())
print("eager keys:", len(keys))
# check a couple shapes
for k in keys[:3]:
    print("  ", k, np.asarray(w[k]).shape, np.asarray(w[k]).dtype)

# 2) faiss_writer IP metric rejection
from runtime.faiss_writer import write_faiss_index
from runtime.retrieval import FeatureIndex
idx = FeatureIndex(dim=4, metric="IP")
idx.add(np.random.randn(10,4).astype(np.float32))
try:
    write_faiss_index(idx, os.path.join(os.environ.get("TEMP","."), "ip.index"))
    print("IP write: NOT rejected (BAD)")
except NotImplementedError as e:
    print("IP write rejected OK")
except Exception as e:
    print("IP write EXC:", type(e).__name__, e)

# 3) search_l2 k>N
from runtime.retrieval import search_l2
db = np.random.randn(5,4).astype(np.float32)
q = np.random.randn(2,4).astype(np.float32)
s, ix = search_l2(q, db, k=8)
print("k>N: scores", s.shape, "indices", ix.shape, "any -1:", bool((ix==-1).any()))
print("DONE")
