# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import _deweight_norm
rng=np.random.default_rng(0)
v = rng.standard_normal((8,4,3)).astype(np.float32)
g = np.abs(rng.standard_normal((8,1,1))).astype(np.float32)+0.5
w = _deweight_norm(v, g)
# manual: w = g * v / ||v||_over_all_but_dim2
norm = np.linalg.norm(v.reshape(8,-1,3).transpose(0,2,1).reshape(-1,3) if False else v, axis=(0,1)) if False else None
# vits convention: norm over all dims except last (kernel)
norm = np.sqrt((v**2).sum(axis=(0,1)))  # [K]? no
# Actually g shape [D0,1,1], norm along dim0 and dim1
v2 = v.reshape(v.shape[0], -1, v.shape[2])  # [D0, D1, K]
norm = np.linalg.norm(v2, axis=1, keepdims=True)  # [D0,1,K]
ref = g * v2 / np.maximum(norm, 1e-12)
d = float(np.max(np.abs(w - ref)))
print("deweight_norm vs manual maxdiff:", d)
print("w shape", w.shape, "g broadcast ok")
print("DONE")
