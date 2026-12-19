# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn
rng = np.random.default_rng(3)
# force GPU: x.size >= 1024 and B*Cout*oL < grid max
x = rng.standard_normal((4, 16, 64)).astype(np.float32)   # 4096 elems
w = rng.standard_normal((16, 16, 4)).astype(np.float32)
bb = rng.standard_normal((16,)).astype(np.float32)
# confirm GPU path taken
print("x.size=", x.size, "threshold=", vk._THRESHOLD)
fails = 0
for st in (1, 2, 3):
    for pd in (0, 1, 2):
        for opad in (0, 1, 2):
            for dil in (1, 2, 3):
                try:
                    g = vk.conv_transpose1d(x, w, bb, st, pd, opad, dil)
                except Exception as e:
                    print(f"EXC st={st} pd={pd} opad={opad} dil={dil}: {type(e).__name__}: {e}")
                    fails += 1
                    continue
                n = nn._conv_transpose1d_numpy(x, w, bb, st, pd, opad, dil)
                if g.shape != n.shape:
                    print(f"SHAPE st={st} pd={pd} opad={opad} dil={dil} gpu={g.shape} np={n.shape}")
                    fails += 1
                    continue
                d = float(np.max(np.abs(g.astype(np.float64)-n.astype(np.float64))))
                if d > 1e-3:
                    print(f"DIFF st={st} pd={pd} opad={opad} dil={dil} maxdiff={d:.3e}")
                    fails += 1
print("fails=", fails, "DONE")
