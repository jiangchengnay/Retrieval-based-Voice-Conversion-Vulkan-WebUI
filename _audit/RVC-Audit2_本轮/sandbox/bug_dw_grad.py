# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits_train import AutogradTape

rng = np.random.default_rng(7)
v3 = (rng.standard_normal((5,3,4))*0.7).astype(np.float64)
g1 = (np.abs(rng.standard_normal(5))+0.5).astype(np.float64)

t = AutogradTape()
out = t.deweight_norm(v3, g1)
print("deweight_norm out shape:", np.asarray(out).shape, "type", type(out))
print("tape records:", len(getattr(t, "_ops", getattr(t, "tape", []))))
t.backward()
gv = t.grad_of(v3)
gg = t.grad_of(g1)
print("grad_of(v3):", None if gv is None else np.asarray(gv).shape)
print("grad_of(g1):", None if gg is None else np.asarray(gg).shape)
print("DONE")
