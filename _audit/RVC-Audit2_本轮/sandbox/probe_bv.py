# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
# write_audio with subtype=FLOAT roundtrip precision (backend_vulkan uses it)
from runtime.dsp.audio_io import write_audio, load_audio
d = tempfile.mkdtemp()
x = np.random.RandomState(0).standard_normal(5000).astype(np.float32)*0.5
p = os.path.join(d, "f.wav")
write_audio(p, x, 16000, subtype="FLOAT")
y = load_audio(p)
d2 = float(np.max(np.abs(x - y)))
print("FLOAT roundtrip maxdiff:", d2)
# check header says IEEE float
with open(p,"rb") as f: head = f.read(40)
print("RIFF/WAVE:", head[:4], head[8:12], "fmt tag:", int.from_bytes(head[20:22],"little"))
print("DONE")
