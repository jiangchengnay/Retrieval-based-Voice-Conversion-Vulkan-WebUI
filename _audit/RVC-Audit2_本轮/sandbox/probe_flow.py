# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import SynthesizerTrn
CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
syn = SynthesizerTrn(CKPT)
rng = np.random.RandomState(0)
P = 40
x = rng.standard_normal((1, syn.cfg.hidden, P)).astype(np.float32)
x_mask = np.ones((1,1,P), dtype=np.float32)
g = np.zeros((1, 256, 1), dtype=np.float32)
# flow.reverse then forward should invert (approx)
z = syn.flow.reverse(x, x_mask, g)
x2 = syn.flow.forward(z, x_mask, g)
d = float(np.max(np.abs(x2 - x)))
print("flow reverse->forward maxdiff:", d, "shape", z.shape)

# check convert to 40k model behavior
print("DONE")
