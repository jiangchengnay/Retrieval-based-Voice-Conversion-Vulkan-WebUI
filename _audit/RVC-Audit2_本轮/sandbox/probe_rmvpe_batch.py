# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
# verify rmvpe batch (GPU) vs host path produce identical f0
os.environ["RVC_RMVPE_UNET_BATCH"] = "0"
import importlib
import runtime.models.rmvpe as rm
importlib.reload(rm)
m1 = rm.load_rmvpe()
rng=np.random.RandomState(0)
x = (0.3*np.sin(2*np.pi*220*np.arange(16000)/16000)).astype(np.float32)
f0_host = m1.infer_from_audio(x, thred=0.03)

os.environ["RVC_RMVPE_UNET_BATCH"] = "1"
importlib.reload(rm)
m2 = rm.load_rmvpe()
print("batch flag:", m2._unet_batch_flag)
f0_batch = m2.infer_from_audio(x, thred=0.03)
d = float(np.max(np.abs(f0_host - f0_batch)))
print("rmvpe host vs batch f0 maxdiff:", d)
print("host voiced:", int((f0_host>0).sum()), "batch voiced:", int((f0_batch>0).sum()))
print("DONE")
