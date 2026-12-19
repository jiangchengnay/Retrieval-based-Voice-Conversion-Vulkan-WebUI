# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.dsp.audio_io import write_audio
sr = 16000
t = np.arange(int(sr*3.0))/sr
# speech-like: f0 sweep + harmonics + AM
f0 = 120 + 40*np.sin(2*np.pi*1.5*t)
phase = 2*np.pi*np.cumsum(f0)/sr
x = 0.3*np.sin(phase) + 0.15*np.sin(2*phase) + 0.08*np.sin(3*phase)
x *= (0.6+0.4*np.sin(2*np.pi*3*t))
x = x.astype(np.float32)
write_audio(r"E:\valkyr-api-python\projects\rvc-vulkan\_tmp_test_speech16k.wav", x, sr)
print("written", x.shape)
