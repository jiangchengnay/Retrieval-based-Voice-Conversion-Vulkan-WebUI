# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import nn, backend

# 1) interpolate_linear exact-size vs scale_factor
# pipeline _interp_linear_size vs nn.interpolate_linear
from runtime.pipeline import _interp_linear_size
rng=np.random.default_rng(0)
x = rng.standard_normal((1,10,7)).astype(np.float32)  # [B,C,L]
for n_out in [13, 14, 15, 20]:
    a = _interp_linear_size(x, n_out, axis=-1)
    print(f"_interp_linear_size n_out={n_out}: shape {a.shape}")

# 2) embedding negative index GPU fallback
tbl = rng.standard_normal((10,4)).astype(np.float32)
ids = np.array([-1, 0, 9], dtype=np.int64)
try:
    g = backend.embedding(ids, tbl)
    n = nn._embedding_numpy(ids, tbl)
    print("embedding neg: gpu==numpy", np.allclose(g,n), g.shape)
except Exception as e:
    print("embedding neg EXC:", type(e).__name__, e)

# 3) softmax axis!= -1 fallback
x2 = rng.standard_normal((3,4,5)).astype(np.float32)
o = backend.softmax(x2)  # axis=-1
print("softmax axis default:", o.shape)
# nn.softmax with axis=0 (non -1) -> numpy
o2 = nn.softmax(x2, axis=0)
print("nn.softmax axis=0:", o2.shape)
print("DONE")
