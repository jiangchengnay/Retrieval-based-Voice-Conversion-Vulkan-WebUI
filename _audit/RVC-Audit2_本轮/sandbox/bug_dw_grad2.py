# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
# default tape dtype
os.environ.pop("RVC_TRAIN_TAPE_F32", None)
from runtime.models import vits_train as vt
from runtime.models.vits_train import AutogradTape
print("_td_dtype =", vt._td_dtype())

rng = np.random.default_rng(7)
# f64 inputs (test uses f64)
v64 = (rng.standard_normal((5,3,4))*0.7).astype(np.float64)
g64 = (np.abs(rng.standard_normal(5))+0.5).astype(np.float64)
t = AutogradTape()
t.deweight_norm(v64, g64)
t.backward()
print("f64 input grad_of(v64):", t.grad_of(v64) is not None)

# f32 inputs
v32 = v64.astype(np.float32); g32 = g64.astype(np.float32)
t2 = AutogradTape()
t2.deweight_norm(v32, g32)
t2.backward()
print("f32 input grad_of(v32):", t2.grad_of(v32) is not None)

# with RVC_TRAIN_TAPE_F32=0
os.environ["RVC_TRAIN_TAPE_F32"] = "0"
import importlib
importlib.reload(vt)
from runtime.models.vits_train import AutogradTape as AT2
print("f64 mode _td_dtype =", vt._td_dtype())
t3 = AT2()
t3.deweight_norm(v64, g64)
t3.backward()
print("f64 mode grad_of(v64):", t3.grad_of(v64) is not None)
print("DONE")
