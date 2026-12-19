# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train.train import _cat_batch, SamplingConfig
cfg = SamplingConfig(max_frames=900)
def mk(T, P, F):
    return {"phone": np.zeros((1,2*T,768),np.float32),
            "pitch": np.zeros((1,2*T),np.int64),
            "pitchf": np.zeros((1,2*T),np.float32),
            "spec": np.zeros((1,1025,F),np.float32),
            "spec_mel": np.zeros((1,128,F),np.float32),
            "wave": np.zeros((1,F*cfg.hop),np.float32),
            "spec_lengths": np.int64(F)}
# batch=1 passthrough
one = mk(50, 100, 50)
b1 = _cat_batch([one], cfg)
print("single: phone", b1["phone"].shape, "spec_lengths", b1["spec_lengths"])
# batch=2 different F
a = mk(50,100,50); b = mk(40,80,40)
b2 = _cat_batch([a,b], cfg)
print("multi: phone", b2["phone"].shape, "pitch", b2["pitch"].shape, "spec", b2["spec"].shape)
print("  spec_lengths", b2["spec_lengths"])
# consistency: B from spec_lengths
B = int(np.asarray(b2["spec_lengths"]).reshape(-1).shape[0])
print("  B:", B)
print("DONE")
