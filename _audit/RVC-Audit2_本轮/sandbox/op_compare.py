# -*- coding: utf-8 -*-
"""算子级 numpy vs Vulkan 一致性对比（审计用，只读原项目）。"""
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")

import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn

rng = np.random.default_rng(0)

def cmp(name, a, bref, tol=1e-4):
    d = np.max(np.abs(a.astype(np.float64) - bref.astype(np.float64)))
    rel = d / (np.max(np.abs(bref)) + 1e-12)
    print(f"{name:32s} maxdiff={d:.3e} rel={rel:.3e} shape_a={a.shape} shape_b={bref.shape}")
    return d

# matmul (large enough to hit GPU)
A = rng.standard_normal((256, 512)).astype(np.float32)
B = rng.standard_normal((512, 128)).astype(np.float32)
cmp("matmul", vk.matmul(A, B), A @ B)

# layer_norm
X = rng.standard_normal((64, 256)).astype(np.float32)
g = rng.standard_normal((256,)).astype(np.float32)
b = rng.standard_normal((256,)).astype(np.float32)
ref = nn.layer_norm(X, g, b)
cmp("layer_norm", vk.layer_norm(X, g, b), ref)

# softmax
cmp("softmax", vk.softmax(X), nn.softmax(X))

# rmsnorm
cmp("rmsnorm", vk.rmsnorm(X, g), (X / np.sqrt((X*X).mean(-1,keepdims=True)+1e-5))*g)

# conv1d
x = rng.standard_normal((2, 8, 200)).astype(np.float32)
w = rng.standard_normal((16, 8, 5)).astype(np.float32)
bb = rng.standard_normal((16,)).astype(np.float32)
cmp("conv1d s1 p2 d1", vk.conv1d(x, w, bb, 1, 2, 1), nn._conv1d_numpy(x, w, bb, 1, 2, 1))
cmp("conv1d s2 p1 d1", vk.conv1d(x, w, bb, 2, 1, 1), nn._conv1d_numpy(x, w, bb, 2, 1, 1))

# conv_transpose1d
wt = rng.standard_normal((8, 16, 4)).astype(np.float32)
cmp("conv_t1d s2 p1 op1", vk.conv_transpose1d(x, wt, bb, 2, 1, 1, 1), nn._conv_transpose1d_numpy(x, wt, bb, 2, 1, 1, 1))

# conv2d
x2 = rng.standard_normal((1, 4, 32, 32)).astype(np.float32)
w2 = rng.standard_normal((8, 4, 3, 3)).astype(np.float32)
b2 = rng.standard_normal((8,)).astype(np.float32)
cmp("conv2d", vk.conv2d(x2, w2, b2, 1, 1), nn._conv2d_numpy(x2, w2, b2, 1, 1, 1))

print("DONE")
