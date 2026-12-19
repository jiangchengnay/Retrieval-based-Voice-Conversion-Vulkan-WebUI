# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn
rng = np.random.default_rng(1)

x = rng.standard_normal((2, 8, 200)).astype(np.float32)
w = rng.standard_normal((16, 8, 3)).astype(np.float32)
bb = rng.standard_normal((16,)).astype(np.float32)

for dil in (1, 2, 3, 4):
    for st in (1, 2):
        for pd in (0, 1, 2):
            try:
                g = vk.conv1d(x, w, bb, st, pd, dil)
            except Exception as e:
                print(f"dil={dil} st={st} pd={pd} GPU EXC {type(e).__name__}: {e}")
                continue
            n = nn._conv1d_numpy(x, w, bb, st, pd, dil)
            if g.shape != n.shape:
                print(f"dil={dil} st={st} pd={pd} SHAPE MISMATCH gpu={g.shape} np={n.shape}")
                continue
            d = float(np.max(np.abs(g.astype(np.float64)-n.astype(np.float64))))
            flag = "OK " if d < 1e-3 else "!! DIFF"
            print(f"{flag} dil={dil} st={st} pd={pd} maxdiff={d:.3e}")
print("DONE")
