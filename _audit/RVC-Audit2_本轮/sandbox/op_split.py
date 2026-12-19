# -*- coding: utf-8 -*-
"""强制触发 split_gpu 路径，对比 numpy 参考（审计）。"""
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn
rng = np.random.default_rng(7)

# 强制切分：把 grid 上限设小
vk._GRID_POINTS_MAX = 4000

def check(name, g, n):
    if g.shape != n.shape:
        print(f"{name}: SHAPE gpu={g.shape} np={n.shape}")
        return False
    d = float(np.max(np.abs(g.astype(np.float64)-n.astype(np.float64))))
    tag = "OK " if d < 1e-3 else "DIFF"
    print(f"{tag} {name} maxdiff={d:.3e}")
    return d < 1e-3

# conv1d split
x = rng.standard_normal((2, 8, 300)).astype(np.float32)
w = rng.standard_normal((16, 8, 5)).astype(np.float32)
bb = rng.standard_normal((16,)).astype(np.float32)
fails = 0
for st in (1, 2):
    for pd in (0, 2, (1,3)):
        for dil in (1, 2):
            try:
                g = vk.conv1d(x, w, bb, st, pd, dil)
            except Exception as e:
                print(f"conv1d EXC st={st} pd={pd} dil={dil}: {e}"); fails+=1; continue
            n = nn._conv1d_numpy(x, w, bb, st, pd, dil)
            if not check(f"conv1d st={st} pd={pd} dil={dil}", g, n): fails+=1

# conv_transpose1d split
x2 = rng.standard_normal((2, 8, 200)).astype(np.float32)
w2 = rng.standard_normal((8, 16, 4)).astype(np.float32)
for st in (1, 2):
    for pd in (0, 1):
        for opad in (0, 1):
            for dil in (1, 2):
                try:
                    g = vk.conv_transpose1d(x2, w2, bb, st, pd, opad, dil)
                except Exception as e:
                    print(f"conv_t1d EXC st={st} pd={pd} opad={opad} dil={dil}: {e}"); fails+=1; continue
                n = nn._conv_transpose1d_numpy(x2, w2, bb, st, pd, opad, dil)
                if not check(f"conv_t1d st={st} pd={pd} opad={opad} dil={dil}", g, n): fails+=1

print("fails=", fails, "DONE")
