# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train.smart import SmartSampler

# simulate train: params dict with live ndarray, optimizer mutates in place
w = {"p": np.zeros((3,), dtype=np.float32)}
sm = SmartSampler(enabled=True, epoch_segment=2, save_interval_epochs=1,
                  keep_segment_best=True, keep_global_best=True)
d = tempfile.mkdtemp()
# step1: loss=0.1 (best), weights = [1,1,1]
w["p"][:] = 1.0
sm.observe(1, 0.1, w, d)
# step2: loss=0.5 (worse), weights mutated to [9,9,9]
w["p"][:] = 9.0
sm.observe(2, 0.5, w, d)   # triggers finalize (step%2==0)
# check best_segment file content
g = np.load(os.path.join(d, "best_segment_01.npz"))
print("best_segment weights:", g["p"], "(expected [1,1,1] = weights at best step)")
print("global:", np.load(os.path.join(d, "best_global.npz"))["p"])
print("DONE")
