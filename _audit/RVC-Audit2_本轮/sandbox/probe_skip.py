# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import SynthesizerTrn
CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
rng = np.random.RandomState(3)
P = 96
syn = SynthesizerTrn(CKPT)
phone = rng.standard_normal((1, P, 768)).astype(np.float32)
pitch = rng.randint(1, 200, (1, P)).astype(np.int64)
nsff0 = (rng.random((1,P)).astype(np.float32)*400+100).astype(np.float32)
sid = np.array([0], dtype=np.int64)

full = syn.infer(phone, pitch, nsff0, sid, seed=7)
print("full:", full.shape)
# partial: head=40, length=30
for head, length in [(40,30),(0,20),(60,36),(80,16)]:
    try:
        part = syn.infer(phone, pitch, nsff0, sid, seed=7, skip_head=head, return_length=length)
        seg = full[:, :, head*480:(head+length)*480]
        if part.shape[2] == seg.shape[2]:
            d = float(np.max(np.abs(part - seg)))
            print(f"head={head} len={length}: shape {part.shape} maxdiff vs full-slice = {d:.3e}")
        else:
            print(f"head={head} len={length}: shape {part.shape} vs slice {seg.shape} MISMATCH")
    except Exception as e:
        print(f"head={head} len={length} EXC:", type(e).__name__, e)
print("DONE")
