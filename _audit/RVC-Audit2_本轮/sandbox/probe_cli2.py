# -*- coding: utf-8 -*-
import os, sys, tempfile, subprocess
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.dsp.audio_io import write_audio
ROOT = r"E:\valkyr-api-python\projects\rvc-vulkan"
d = tempfile.mkdtemp()
sr=16000; t=np.arange(sr*2)/sr
f0=120+30*np.sin(2*np.pi*1.5*t); ph=2*np.pi*np.cumsum(f0)/sr
x=(0.3*np.sin(ph)).astype(np.float32)
wav = os.path.join(d,"in.wav"); write_audio(wav, x, sr)
model = r"assets\weights\gan1_e50_s4100.pth"
env = dict(os.environ); env["PYTHONIOENCODING"]="utf-8"
def run(args, t=300):
    return subprocess.run([sys.executable,"-m","runtime.cli"]+args, capture_output=True, text=True, env=env, cwd=ROOT, timeout=t)
r = run(["--model",model,"--list-speakers"], 180)
print("list-speakers rc:", r.returncode, "| out:", r.stdout[:120].replace(chr(10)," "))
# bad index rate
r = run(["--model",model,"--input",wav,"--output",os.path.join(d,"o.wav"),"--index-rate","2.0"], 60)
print("bad index-rate rc:", r.returncode, "| err tail:", r.stderr[-120:].replace(chr(10)," "))
# real convert
r = run(["--model",model,"--input",wav,"--output",os.path.join(d,"o.wav"),"--index-rate","0","--f0-method","pm"], 300)
print("convert rc:", r.returncode)
print("  stdout:", r.stdout[-200:].replace(chr(10)," "))
print("  out exists:", os.path.isfile(os.path.join(d,"o.wav")))
# missing model
r = run(["--model","nonexist.pth","--input",wav,"--output",os.path.join(d,"o2.wav"),"--index-rate","0"], 60)
print("missing model rc:", r.returncode, "| err tail:", r.stderr[-100:].replace(chr(10)," "))
print("DONE")
