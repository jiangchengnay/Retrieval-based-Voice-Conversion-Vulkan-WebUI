# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train.train import AdamW

def adamw_ref(p, m, v, t, lr, b1, b2, eps, wd):
    p = p.astype(np.float64).copy()
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g*g
    if wd: p *= (1.0 - lr*wd)
    p -= lr*(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
    return p, m, v

for wd in [0.0, 0.01]:
    rng = np.random.default_rng(0)
    P = {"w": (rng.standard_normal((4,3))*0.1).astype(np.float32)}
    opt = AdamW(P, lr=1e-3, betas=(0.8,0.99), eps=1e-9, weight_decay=wd)
    m_ref = np.zeros((4,3)); v_ref = np.zeros((4,3))
    maxd = 0.0
    for step in range(1, 6):
        g = rng.standard_normal((4,3)).astype(np.float32)*0.05
        opt.step({"w": g})
        p_ref, m_ref, v_ref = adamw_ref(P["w"], m_ref, v_ref, step, 1e-3, 0.8, 0.99, 1e-9, wd)
        d = float(np.max(np.abs(P["w"] - p_ref)))
        maxd = max(maxd, d)
    print(f"wd={wd}: maxdiff over 5 steps = {maxd:.3e}")
print("DONE")
