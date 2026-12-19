# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train.extract_f0 import FeatureInput
fi = FeatureInput(sr=16000, hop=160)
# coarse_f0 has assert min>=1: f0 very small (e.g. 1 Hz)?
for f0 in [[0.0], [1.0], [10.0], [50.0], [1100.0], [5000.0], [0.001]]:
    try:
        c = fi.coarse_f0(np.array(f0, np.float64))
        print(f"coarse_f0({f0}) = {c.tolist()}")
    except AssertionError as e:
        print(f"coarse_f0({f0}) ASSERT FAIL: {e}")
    except Exception as e:
        print(f"coarse_f0({f0}) EXC {type(e).__name__}: {e}")
print("DONE")
