# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.pipeline import Pipeline
from runtime.native_config import Config
from runtime.models.vits import SynthesizerTrn
from runtime.models.hubert import load_hubert_model

syn = SynthesizerTrn(r"E:\valkyr-api-python\projects\rvc-vulkan\assets\pretrained_v2\f0G48k.pth")
hub = load_hubert_model(r"E:\valkyr-api-python\projects\rvc-vulkan\assets\hubert_base")
pipe = Pipeline(48000, Config())
for dur in [0.5, 3.0, 12.0]:
    n = int(16000*dur)
    t = np.arange(n)/16000
    audio = (0.3*np.sin(2*np.pi*220*t)).astype(np.float32)
    for sl in [0, 2.0]:
        try:
            times=[0.,0.,0.]
            sr, out = pipe.pipeline(hub, syn, 0, audio, times, 0, "rmvpe",
                                    None, 0.0, 1, 48000, 48000, 1.0, "v2", 0.33,
                                    slice_length=sl)
            print(f"dur={dur} slice={sl}: sr={sr} out_len={len(out)} ({len(out)/sr:.2f}s)")
        except Exception as e:
            print(f"dur={dur} slice={sl}: EXC {type(e).__name__}: {e}")
print("DONE")
