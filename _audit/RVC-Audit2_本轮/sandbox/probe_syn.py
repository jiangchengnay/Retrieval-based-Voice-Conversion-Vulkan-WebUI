# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models.vits import load_synthesizer, _load_cache
CKPT = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth"
# load twice -> cache hit
s1 = load_synthesizer(CKPT)
s2 = load_synthesizer(CKPT)
print("cache same instance:", s1 is s2)
print("cache size:", len(_load_cache))
# switch to another model then back
CKPT2 = r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G40k.pth"
s3 = load_synthesizer(CKPT2)
print("second model:", s3 is not s1, "sr:", s3.cfg.sr)
print("DONE")
