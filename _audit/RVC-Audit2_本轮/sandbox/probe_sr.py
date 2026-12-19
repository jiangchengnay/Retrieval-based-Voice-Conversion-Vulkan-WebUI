# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
import torch_compat as tc
from runtime.models.vits import VitsConfig

for name in ["f0G48k.pth","f0G40k.pth","f0D48k.pth"]:
    p = rf"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\{name}"
    if not os.path.isfile(p): continue
    cpt = tc.load_pth(p)
    w = cpt.get("model", cpt.get("weight", cpt))
    try:
        cfg = VitsConfig(w, None)
        print(f"{name}: no-config rates={cfg.upsample_rates} upp={cfg.upp} sr={cfg.sr} kernels={cfg.upsample_kernels}")
    except Exception as e:
        print(f"{name}: no-config EXC {type(e).__name__}: {e}")
    # with explicit sr
    for sr in [32000,40000,48000]:
        try:
            cfg2 = VitsConfig(w, None, sr=sr)
            ok = cfg2.upp == sr//100
            print(f"   {name} sr={sr}: rates={cfg2.upsample_rates} upp={cfg2.upp} (expect {sr//100}) {'OK' if ok else 'MISMATCH'}")
        except Exception as e:
            print(f"   {name} sr={sr}: EXC {type(e).__name__}: {e}")
print("DONE")
