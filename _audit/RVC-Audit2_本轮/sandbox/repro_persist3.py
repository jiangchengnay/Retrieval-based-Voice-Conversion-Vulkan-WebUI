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
phone = rng.standard_normal((1, P, 768)).astype(np.float32)
pitch = rng.randint(1, 200, (1, P)).astype(np.int64)
nsff0 = (rng.random((1, P)).astype(np.float32) * 400 + 100).astype(np.float32)
sid = np.array([0], dtype=np.int64)

# synth A: fresh, resident
synA = SynthesizerTrn(CKPT)
oA = synA.infer(phone, pitch, nsff0, sid, seed=42).copy()

# synth B: fresh, force non-resident/non-batch BEFORE first infer
synB = SynthesizerTrn(CKPT)
synB.dec._dec_resident = False
synB.dec._dec_batch = False
oB = synB.infer(phone, pitch, nsff0, sid, seed=42).copy()

print("A(resident) vs B(seq) max|Δ| =", float(np.max(np.abs(oA-oB))))
# also batch-only
synC = SynthesizerTrn(CKPT)
synC.dec._dec_resident = False
oC = synC.infer(phone, pitch, nsff0, sid, seed=42).copy()
print("A(resident) vs C(batch) max|Δ| =", float(np.max(np.abs(oA-oC))))
print("C(batch) vs B(seq) max|Δ| =", float(np.max(np.abs(oC-oB))))
print("DONE")
