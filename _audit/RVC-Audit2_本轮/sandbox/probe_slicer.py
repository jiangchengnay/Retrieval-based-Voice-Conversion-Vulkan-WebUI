# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.dsp.slicer import Slicer
sr=16000
# production params (PreProcess): threshold=-42, min_length=1500, min_interval=400, hop_size=15, max_sil_kept=500
sl=Slicer(sr=sr, threshold=-42, min_length=1500, min_interval=400, hop_size=15, max_sil_kept=500)
print("win_size", sl.win_size, "hop", sl.hop_size, "min_length(frames)", sl.min_length, "min_interval", sl.min_interval, "max_sil_kept", sl.max_sil_kept, "thr", sl.threshold)
t=np.arange(sr*6)/sr
# 2s tone, 2s silence, 2s tone
x=np.concatenate([0.3*np.sin(2*np.pi*220*t[:sr*2]), np.zeros(sr*2), 0.3*np.sin(2*np.pi*220*t[:sr*2])])
chunks=sl.slice(x)
print("chunks:", len(chunks), "lens:", [len(c) for c in chunks])
print("DONE")
