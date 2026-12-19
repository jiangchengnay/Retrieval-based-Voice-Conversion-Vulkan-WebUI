# -*- coding: utf-8 -*-
import os, sys, importlib
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
R = np.random.RandomState(0)
X = (R.standard_normal((1,16000))*0.3).astype(np.float32)

def run(mode):
    os.environ["RVC_HUBERT_ATTN"] = mode
    import runtime.models.hubert as hb
    importlib.reload(hb)
    enc = hb.load_hubert_model(r"E:\valkyr-api-python\projects\rvc-vulkan\assets\hubert_base")
    return enc.encode(X, version=2)

o_np = run("numpy")
o_gpu = run("gpu")
d = float(np.max(np.abs(o_np - o_gpu)))
print("hubert attn numpy vs gpu maxdiff:", d, "shape", o_np.shape)
print("DONE")
