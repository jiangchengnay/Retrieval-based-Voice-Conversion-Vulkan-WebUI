# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
import torch_compat as tc
CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"

# eager
e = tc.load_pth(CKPT)
w_e = e.get("model", e)
# lazy
lz = tc.load_pth_lazy(CKPT)
w_l = lz.get("model", lz)

keys_e = set(w_e.keys()); keys_l = set(w_l.keys())
print("eager keys:", len(keys_e), "lazy keys:", len(keys_l), "same set:", keys_e == keys_l)

# compare a few tensors eager vs lazy materialized
fails = 0
for k in list(keys_e)[:8]:
    a = np.asarray(w_e[k])
    b = np.asarray(tc.materialize(w_l[k]) if hasattr(tc, "materialize") else w_l[k])
    if a.shape != b.shape:
        print(f"  {k}: SHAPE {a.shape} vs {b.shape}"); fails+=1; continue
    d = float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))) if a.size else 0.0
    if d > 0:
        print(f"  {k}: DIFF {d}"); fails+=1
print("eager vs lazy mismatches:", fails)
tc.close_lazy(w_l)
print("DONE")
