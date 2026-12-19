# -*- coding: utf-8 -*-
import os, sys, tempfile, subprocess
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.dsp.audio_io import write_audio

d = tempfile.mkdtemp()
# need a model in models/ — use existing
sr=16000; t=np.arange(sr*2)/sr
f0=120+30*np.sin(2*np.pi*1.5*t); ph=2*np.pi*np.cumsum(f0)/sr
x=(0.3*np.sin(ph)).astype(np.float32)
wav = os.path.join(d,"in.wav"); write_audio(wav, x, sr)

# list models
import glob
models = glob.glob(r"E:\valkyr-api-python\projects\rvc-vulkan\models\*.pth")
print("models:", [os.path.basename(m) for m in models][:5])
if not models:
    print("no model in models/, skip cli"); sys.exit(0)
model = os.path.basename(models[0])

# --list-speakers
env = dict(os.environ); env["PYTHONIOENCODING"]="utf-8"
r = subprocess.run([sys.executable,"-m","runtime.cli","--model",model,"--list-speakers"],
                   capture_output=True, text=True, env=env, cwd=r"E:\valkyr-api-python\projects\rvc-vulkan", timeout=120)
print("list-speakers rc:", r.returncode, "out:", r.stdout[:100].replace(chr(10)," "))

# no input/output -> error
r = subprocess.run([sys.executable,"-m","runtime.cli","--model",model],
                   capture_output=True, text=True, env=env, cwd=r"E:\valkyr-api-python\projects\rvc-vulkan", timeout=60)
print("no in/out rc:", r.returncode)

# bad index rate
r = subprocess.run([sys.executable,"-m","runtime.cli","--model",model,"--input",wav,"--output",os.path.join(d,"o.wav"),"--index-rate","2.0"],
                   capture_output=True, text=True, env=env, cwd=r"E:\valkyr-api-python\projects\rvc-vulkan", timeout=60)
print("bad index-rate rc:", r.returncode, "err:", r.stderr[-80:].replace(chr(10)," "))
print("DONE")
