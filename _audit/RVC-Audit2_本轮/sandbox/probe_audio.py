# -*- coding: utf-8 -*-
import os, sys, struct, wave, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.dsp import audio_io as aio

d = tempfile.mkdtemp()
# 24-bit wav write & read back
def write_wav_24(path, data_int, sr=16000):
    with wave.open(path,"wb") as w:
        w.setnchannels(1); w.setsampwidth(3); w.setframerate(sr)
        w.writeframes(data_int.tobytes())

# known int24 values
vals = np.array([0, 1, -1, 8388607, -8388608, 100000, -100000], dtype=np.int32)
raw = b""
for v in vals:
    u = v & 0xFFFFFF
    raw += bytes([u & 0xFF, (u>>8)&0xFF, (u>>16)&0xFF])
p = os.path.join(d,"t24.wav")
with wave.open(p,"wb") as w:
    w.setnchannels(1); w.setsampwidth(3); w.setframerate(16000)
    w.writeframes(raw)
decoded = aio._decode_pcm(raw, 3)
print("24-bit decode:", decoded)
print("expected approx:", (vals/8388608.0))

# 32-bit int
vals32 = np.array([0, 1, -1, 2147483647, -2147483648], dtype=np.int32)
dec32 = aio._decode_pcm(vals32.tobytes(), 4)
print("32-bit decode:", dec32)
print("expected:", vals32/2147483648.0)
print("DONE")
