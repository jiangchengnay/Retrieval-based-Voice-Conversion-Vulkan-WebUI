# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train import process_ckpt as pc

G = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
d = tempfile.mkdtemp()

# savee: 底模 -> 推理格式
out = os.path.join(d, "small.pth")
try:
    p = pc.extract_small_model(G, out, sr=48000, if_f0=1, version="v2", info="test")
    print("extract_small_model OK ->", os.path.isfile(p), os.path.getsize(p) if os.path.isfile(p) else 0)
    # read back
    import torch_compat as tc
    back = tc.load_pth(p)
    print("  read back keys:", len(back.get("weight", back)), "has config:", "config" in back)
except Exception as e:
    import traceback; traceback.print_exc()
    print("extract_small_model EXC:", type(e).__name__, e)

# merge two models
try:
    o2 = os.path.join(d, "merged.pth")
    pc.merge(G, G, 0.5, o2)
    print("merge OK ->", os.path.isfile(o2), os.path.getsize(o2) if os.path.isfile(o2) else 0)
except Exception as e:
    import traceback; traceback.print_exc()
    print("merge EXC:", type(e).__name__, e)
print("DONE")
