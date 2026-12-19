# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.hubert import HubertEncoder, _ATTN_NUMPY_FORCED, _ATTN_GPU_FORCED
CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\hubert_base"
enc = HubertEncoder(CKPT)
rng = np.random.RandomState(0)
for T in [1600, 3200, 16000]:
    x = rng.standard_normal((1,T)).astype(np.float32)*0.3
    # default (hybrid)
    o_def = enc.encode(x, version=2)
    print(f"T={T}: encode shape {o_def.shape} finite={np.isfinite(o_def).all()}")
# test very short T (edge): T must be > conv stack receptive field
for T in [400, 800, 1000]:
    x = rng.standard_normal((1,T)).astype(np.float32)*0.3
    try:
        o = enc.encode(x, version=2)
        print(f"T={T}: OK {o.shape}")
    except Exception as e:
        print(f"T={T}: EXC {type(e).__name__}: {e}")
print("DONE")
