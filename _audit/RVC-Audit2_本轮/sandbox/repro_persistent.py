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
dec = syn.dec
print("dec flags:", "resident=", getattr(dec,"_dec_resident",None), "batch=", getattr(dec,"_dec_batch",None), "async=", getattr(dec,"_dec_async",None))

o_res = syn.infer(phone, pitch, nsff0, sid, seed=42).copy()
dec._dec_resident = False
o_batch = syn.infer(phone, pitch, nsff0, sid, seed=42).copy()
dec._dec_batch = False
o_seq = syn.infer(phone, pitch, nsff0, sid, seed=42).copy()
dec._dec_batch = True
dec._dec_resident = True

print("resident vs batch  max|Δ| =", float(np.max(np.abs(o_res-o_batch))))
print("resident vs seq    max|Δ| =", float(np.max(np.abs(o_res-o_seq))))
print("batch    vs seq    max|Δ| =", float(np.max(np.abs(o_batch-o_seq))))
print("DONE")
