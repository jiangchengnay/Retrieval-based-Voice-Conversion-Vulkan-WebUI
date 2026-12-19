# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.train import smart as sm

d = tempfile.mkdtemp()
w = {"a": np.arange(6, dtype=np.float32).reshape(2,3), "b": np.zeros(4, np.float32)}
dw = {"d.a": np.ones(5, np.float32)}
og = {"m": {"a": np.ones((2,3), np.float32)}, "v": {"a": np.full((2,3),0.5,np.float32)}, "t": 3, "lr": 1e-4}
od = {"m": {"d.a": np.ones(5, np.float32)}, "v": {"d.a": np.zeros(5, np.float32)}, "t": 3, "lr": 1e-4}
p = os.path.join(d, "resume_state.npz")
sm.save_resume(p, w, og, od, 42, 1e-4, {"loss_total": 1.5}, 2, d_weights=dw)
res = sm.load_resume(p)
print("load_resume len:", len(res))
weights, opt_g, opt_d, d_weights, meta = res
print("weights keys:", sorted(weights.keys()))
print("d_weights:", None if d_weights is None else sorted(d_weights.keys()))
print("meta:", meta)
print("opt_g t:", opt_g["t"], "opt_d t:", opt_d["t"])
ok = (set(weights)==set(w) and d_weights is not None and set(d_weights)==set(dw) and meta["step"]==42)
print("roundtrip OK:", ok)
print("DONE")
