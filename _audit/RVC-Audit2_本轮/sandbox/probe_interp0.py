# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.pipeline import change_rms
# change_rms(data1, data2) with data2 EMPTY -> n_out=0 -> _interp_linear_size(0)
try:
    o = change_rms(np.zeros(100,np.float32), np.zeros(0,np.float32), 16000,16000, 0.5)
    print("change_rms empty data2:", o.shape)
except Exception as e:
    print("change_rms empty data2 EXC:", type(e).__name__, e)
print("DONE")
