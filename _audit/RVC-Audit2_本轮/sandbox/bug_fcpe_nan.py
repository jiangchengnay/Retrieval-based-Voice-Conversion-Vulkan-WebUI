# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.fcpe import load_fcpe

fc = load_fcpe()
# silent audio
for desc, x in [
    ("zeros", np.zeros(16000*2, dtype=np.float32)),
    ("tiny", (1e-8*np.random.randn(16000*2)).astype(np.float32)),
    ("sine", (0.3*np.sin(2*np.pi*440*np.arange(16000*2)/16000)).astype(np.float32)),
]:
    f0 = fc.infer(x, sr=16000)
    print(f"{desc}: shape={f0.shape} nan={int(np.isnan(f0).sum())} voiced={int((f0>0).sum())} "
          f"range=[{np.nanmin(f0):.2f},{np.nanmax(f0):.2f}]")

# direct decode with latent all exactly 0
fc2 = fc
lat0 = np.zeros((1,5,360), dtype=np.float32)
d = fc2._decode(lat0, "local_argmax", 0.006)
print("all-zero latent -> f0:", d, "nan:", np.isnan(d).any())
print("DONE")
