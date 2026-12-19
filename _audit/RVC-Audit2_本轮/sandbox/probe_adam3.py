# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train.train import AdamW

rng = np.random.default_rng(0)
g0 = (rng.standard_normal((4,3))*0.1).astype(np.float32)
grads = [rng.standard_normal((4,3)).astype(np.float32)*0.05 for _ in range(5)]

# impl
P = {"w": g0.copy()}
opt = AdamW(P, lr=1e-3, betas=(0.8,0.99), eps=1e-9, weight_decay=0.0)
for g in grads:
    opt.step({"w": g})
p_impl = P["w"].copy()

# ref (independent state)
p = g0.astype(np.float64).copy()
m = np.zeros((4,3)); v = np.zeros((4,3))
for t, g in enumerate(grads, 1):
    m = 0.8*m + 0.2*g
    v = 0.99*v + 0.01*g*g
    mh = m/(1-0.8**t); vh = v/(1-0.99**t)
    p -= 1e-3*mh/(np.sqrt(vh)+1e-9)
d = float(np.max(np.abs(p_impl - p)))
print("AdamW impl vs correct ref maxdiff:", d)
print("DONE")
