# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import SynthesizerTrn
from runtime import vulkan_weights as _vw

CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
rng = np.random.RandomState(1)
P = 64
phone = rng.standard_normal((1, P, 768)).astype(np.float32)
pitch = rng.randint(0, 256, (1, P)).astype(np.int64)
nsff0 = np.zeros((1, P), dtype=np.float32)
nsff0[0,:P//2] = rng.uniform(100,300,(P//2,)).astype(np.float32)
sid = np.array([0], dtype=np.int64)

def fresh():
    syn = SynthesizerTrn(CKPT)
    return syn

# Case A: two fresh instances, one resident, one free_all before infer
A = fresh(); oA = A.infer(phone,pitch,nsff0,sid,seed=42).copy()

B = fresh(); B.dec.register_persistent_weights()
_vw._weights.free_all()
oB = B.infer(phone,pitch,nsff0,sid,seed=42).copy()
print("A(fresh resident) vs B(fresh, free_all before infer): max|Δ| =", float(np.max(np.abs(oA-oB))))

# Case C: same instance A: infer, free_all, infer again
C = fresh()
oC1 = C.infer(phone,pitch,nsff0,sid,seed=42).copy()
_vw._weights.free_all()
oC2 = C.infer(phone,pitch,nsff0,sid,seed=42).copy()
print("C same-instance: run1 vs run2(after free_all): max|Δ| =", float(np.max(np.abs(oC1-oC2))))
print("C run1 vs A: ", float(np.max(np.abs(oC1-oA))))
print("C run2 vs B: ", float(np.max(np.abs(oC2-oB))))

# Case D: same instance, free_all TWICE (fully clean?)
D = fresh()
oD1 = D.infer(phone,pitch,nsff0,sid,seed=42).copy()
_vw._weights.free_all()
D.dec.register_persistent_weights()
_vw._weights.free_all()
oD2 = D.infer(phone,pitch,nsff0,sid,seed=42).copy()
print("D run1 vs run2(free_all x2): max|Δ| =", float(np.max(np.abs(oD1-oD2))))
print("D run2 vs B: ", float(np.max(np.abs(oD2-oB))))
print("DONE")
