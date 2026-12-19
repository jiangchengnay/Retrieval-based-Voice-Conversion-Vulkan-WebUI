# -*- coding: utf-8 -*-
"""验证根因：_conv_t1d_split_gpu 的 il_hi 误用 output_padding。
正确映射应为 ow = il*s - p + kk*d（op 只影响输出长度，不影响坐标）。"""
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn

rng = np.random.default_rng(7)
x2 = rng.standard_normal((2, 8, 200)).astype(np.float32)
w2 = rng.standard_normal((8, 16, 4)).astype(np.float32)
bb = rng.standard_normal((16,)).astype(np.float32)
vk._GRID_POINTS_MAX = 4000
s, p, op, d = 1, 0, 1, 1
B, C_in, L = x2.shape
C_out, K = w2.shape[1], w2.shape[2]
oL = (L-1)*s - 2*p + d*(K-1) + op + 1

# 用"正确"的 il_hi（不含 op）复刻切分
def fixed_split(x, w, b, s, p, op, d, chunk):
    B, C_in, L = x.shape
    C_out, K = w.shape[1], w.shape[2]
    oL = (L-1)*s - 2*p + d*(K-1) + op + 1
    cols = []
    for k in range((oL+chunk-1)//chunk):
        ow0 = k*chunk; ow1 = min(oL, ow0+chunk)
        il_lo = max(0, -(-(ow0 + p - (K-1)*d) // s))     # 不含 op
        il_hi = min(L-1, (ow1 - 1 + p) // s)              # 不含 op
        xk = x[:, :, il_lo:il_hi+1]
        loc = nn._conv_transpose1d_numpy(xk, w, b, s, p, op, d)
        ow_start = il_lo*s
        off = ow0 - ow_start
        cols.append(loc[:, :, off:off+(ow1-ow0)])
    return np.concatenate(cols, axis=2)

ref = nn._conv_transpose1d_numpy(x2, w2, bb, s, p, op, d)
limit = vk._GRID_POINTS_MAX*9//10
chunk = min(oL, max(1, limit//max(1,B*C_out)))
fixed = fixed_split(x2, w2, bb, s, p, op, d, chunk)
print("fixed vs ref maxdiff:", np.max(np.abs(fixed.astype(np.float64)-ref.astype(np.float64))))
print("DONE")
