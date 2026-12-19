# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.dsp.audio_io import write_audio
sr=16000
t=np.arange(int(sr*4.0))/sr
x=(0.4*np.sin(2*np.pi*220*t)).astype(np.float32)
write_audio(r"E:\valkyr-api-python\projects\rvc-vulkan\_tmp_test_sine16k.wav", x, sr)
print("ok")
