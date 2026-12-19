# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np

# fcpe decode NaN check: can decoded*mask produce NaN?
from runtime.models.fcpe import FCPE
# simulate: latent all zeros, confidence=0 <= threshold -> mask -inf; decoded = 0*... ?
# cents all positive -> numerator>0 if latent>0; but latent can be exactly 0
latent = np.zeros((1,3,360), dtype=np.float32)
fc = FCPE.__new__(FCPE)
fc.cent_table = (20*np.arange(360)+1997.379).astype(np.float32)
fc.out_dims = 360
try:
    f0 = fc._decode(latent, "local_argmax", 0.006)
    print("all-zero latent decode:", f0, "any NaN:", np.isnan(f0).any())
except Exception as e:
    print("decode EXC:", type(e).__name__, e)

# rmvpe infer short
from runtime.models.rmvpe import load_rmvpe
rm = load_rmvpe()
for T in [1600, 3200, 16000]:
    x = (0.3*np.sin(2*np.pi*440*np.arange(T)/16000)).astype(np.float32)
    f0 = rm.infer_from_audio(x, thred=0.03)
    print(f"rmvpe T={T}: f0 shape {f0.shape} voiced={int((f0>0).sum())} range [{f0.min():.1f},{f0.max():.1f}]")

# very short
for T in [160, 320]:
    x = np.zeros(T, dtype=np.float32)
    try:
        f0 = rm.infer_from_audio(x, thred=0.03)
        print(f"rmvpe silent T={T}: shape {f0.shape}")
    except Exception as e:
        print(f"rmvpe T={T} EXC:", type(e).__name__, e)
print("DONE")
