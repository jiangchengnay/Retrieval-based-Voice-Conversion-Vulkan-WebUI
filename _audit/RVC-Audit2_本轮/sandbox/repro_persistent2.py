# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import SynthesizerTrn
from runtime import vulkan_weights as _vw

CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
rng = np.random.RandomState(1)
P = 64
syn = SynthesizerTrn(CKPT)
phone = rng.standard_normal((1, P, 768)).astype(np.float32)
pitch = rng.randint(1, 200, (1, P)).astype(np.int64)
nsff0 = (rng.random((1, P)).astype(np.float32) * 400 + 100).astype(np.float32)
sid = np.array([0], dtype=np.int64)

# exactly test_persistent sequence
o_persist = syn.infer(phone, pitch, nsff0, sid, seed=42).copy()
_vw._weights.free_all()
o_plain = syn.infer(phone, pitch, nsff0, sid, seed=42).copy()
d = float(np.abs(o_persist - o_plain).max())
print("常驻 vs 非常驻 max|Δ| =", d)

# rerun same path twice to check determinism
o_plain2 = syn.infer(phone, pitch, nsff0, sid, seed=42).copy()
print("非常驻 vs 非常驻2 max|Δ| =", float(np.abs(o_plain - o_plain2).max()))

syn.dec.register_persistent_weights()
o_persist2 = syn.infer(phone, pitch, nsff0, sid, seed=42).copy()
print("常驻 vs 常驻2 max|Δ| =", float(np.abs(o_persist - o_persist2).max()))
print("DONE")
