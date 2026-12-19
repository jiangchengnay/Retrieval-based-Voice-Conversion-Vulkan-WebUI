# -*- coding: utf-8 -*-
import os, sys, tempfile
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
fails=0

# 1) index_for_model / find_index_path_for_model with spkid
from runtime.vc import find_index_path_for_model
for m, sid in [("gan1_e50_s4100.pth", None), ("gan1_e50_s4100.pth", 0), ("nope.pth", None)]:
    r = find_index_path_for_model(m, sid)
    print(f"find_index({m},{sid}) -> {os.path.basename(r) if r else '(none)'}")

# 2) FeatureIndex add with explicit ids mismatch
from runtime.retrieval import FeatureIndex
idx = FeatureIndex(dim=4)
try:
    idx.add(np.zeros((3,4),np.float32), ids=np.array([1,2]))  # len mismatch
    print("add ids mismatch: NOT rejected (BAD)"); fails+=1
except ValueError:
    print("add ids mismatch rejected OK")

# 3) IVFIndex search D mismatch
from runtime.ivf_index import IVFIndex
iv = IVFIndex(dim=4, nlist=2); iv.train(np.zeros((10,4),np.float32)); iv.add(np.zeros((10,4),np.float32))
try:
    iv.search(np.zeros((2,8),np.float32), k=2)
    print("IVF dim mismatch: NOT rejected (BAD)"); fails+=1
except ValueError:
    print("IVF dim mismatch rejected OK")

# 4) conv1d empty T
from runtime import nn
try:
    o = nn._conv1d_numpy(np.zeros((1,2,0),np.float32), np.zeros((3,2,3),np.float32), None, 1, 0, 1)
    print("conv1d empty T:", o.shape)
except Exception as e:
    print("conv1d empty T EXC:", type(e).__name__, e)

# 5) softmax empty
from runtime import backend
try:
    o = backend.softmax(np.zeros((0,4),np.float32))
    print("softmax empty rows:", o.shape)
except Exception as e:
    print("softmax empty EXC:", type(e).__name__, e)
print("fails=", fails, "DONE")
