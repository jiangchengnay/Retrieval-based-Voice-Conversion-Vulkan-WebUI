# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import _deweight_norm
rng=np.random.default_rng(0)
v = rng.standard_normal((8,4,3)).astype(np.float32)
g = (np.abs(rng.standard_normal((8,1,1))).astype(np.float32)+0.5)
w = _deweight_norm(v, g)
norm = np.linalg.norm(v.reshape(8,-1), axis=1).reshape(-1,1,1)
ref = v * (g/norm)
print("deweight_norm vs manual(flatten) maxdiff:", float(np.max(np.abs(w-ref))))
print("dtype:", w.dtype)
print("DONE")
