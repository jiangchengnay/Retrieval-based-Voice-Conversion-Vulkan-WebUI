# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND", "vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import SynthesizerTrn

CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
rng = np.random.RandomState(1)
P = 64
syn = SynthesizerTrn(CKPT)
phone = rng.standard_normal((1, P, 768)).astype(np.float32)
pitch = rng.randint(1, 200, (1, P)).astype(np.int64)
nsff0 = (rng.random((1, P)).astype(np.float32) * 400 + 100).astype(np.float32)
sid = np.array([0], dtype=np.int64)
outs = [syn.infer(phone, pitch, nsff0, sid, seed=42).copy() for _ in range(8)]
base = outs[0]
print("resident run-to-run max|Δ| (vs run0):", [float(np.max(np.abs(o-base))) for o in outs[1:]])
# also async off
syn.dec._dec_async = False
outs2 = [syn.infer(phone, pitch, nsff0, sid, seed=42).copy() for _ in range(5)]
b2 = outs2[0]
print("resident async=OFF run-to-run:", [float(np.max(np.abs(o-b2))) for o in outs2[1:]])
print("async-on run0 vs async-off run0:", float(np.max(np.abs(base-b2))))
print("DONE")
