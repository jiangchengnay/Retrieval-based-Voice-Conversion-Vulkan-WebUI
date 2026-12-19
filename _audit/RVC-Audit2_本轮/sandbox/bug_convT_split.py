# -*- coding: utf-8 -*-
"""BUG: _conv_t1d_split_gpu 在 output_padding != 0 时输出错位。
复现：强制把 _GRID_POINTS_MAX 调小，触发时间维切分路径，与 numpy 参考对比。
"""
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn

rng = np.random.default_rng(12345)
# 极小可控用例：B=1,Cin=1,Cout=2,K=3,L=12
x = rng.standard_normal((1, 1, 12)).astype(np.float32)
w = rng.standard_normal((1, 2, 3)).astype(np.float32)
b = None
s, p, op, d = 1, 0, 2, 1

vk._GRID_POINTS_MAX = 4   # 强制切分

gpu = vk.conv_transpose1d(x, w, b, s, p, op, d)
ref = nn._conv_transpose1d_numpy(x, w, b, s, p, op, d)

print("gpu shape:", gpu.shape, "ref shape:", ref.shape)
diff = np.abs(gpu.astype(np.float64) - ref.astype(np.float64))
print("maxdiff:", diff.max())
print("per-col maxdiff:")
for i in range(ref.shape[2]):
    print(f"  col {i:3d}: {diff[0,:,i].max():.4e}")
print("gpu[0]:", np.round(gpu[0,0],4))
print("ref[0]:", np.round(ref[0,0],4))
print("DONE")
