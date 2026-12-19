# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train.train import AdamW

# reference AdamW (decoupled) in f64
def adamw_ref(p, g, m, v, t, lr, b1, b2, eps, wd):
    p = p.astype(np.float64).copy()
    m = m.astype(np.float64); v = v.astype(np.float64)
    if wd: p *= (1.0 - lr*wd)
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g*g
    mh = m/(1-b1**t); vh = v/(1-b2**t)
    p -= lr*mh/(np.sqrt(vh)+eps)
    return p

rng = np.random.default_rng(0)
P = {"w": (rng.standard_normal((4,3))*0.1).astype(np.float32)}
opt = AdamW(P, lr=1e-3, betas=(0.8,0.99), eps=1e-9, weight_decay=0.01)
m_ref = np.zeros((4,3)); v_ref = np.zeros((4,3))
for step in range(1, 6):
    g = rng.standard_normal((4,3)).astype(np.float32)*0.05
    opt.step({"w": g})
    p_ref = adamw_ref(P["w"], g, m_ref, v_ref, step, 1e-3, 0.8, 0.99, 1e-9, 0.01)
    # update ref m/v
    m_ref = 0.8*m_ref + 0.2*g; v_ref = 0.99*v_ref + 0.01*g*g
    d = float(np.max(np.abs(P["w"] - p_ref)))
    print(f"step {step}: adamw vs ref maxdiff = {d:.3e}")
print("DONE")
