# -*- coding: utf-8 -*-
import os, sys, tempfile
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
try:
    from fastapi.testclient import TestClient
except Exception as e:
    print("no fastapi TestClient:", e); sys.exit(0)

import numpy as np
from runtime.dsp.audio_io import write_audio
# make a speech wav
sr=16000; t=np.arange(sr*2)/sr
f0=120+30*np.sin(2*np.pi*1.5*t); ph=2*np.pi*np.cumsum(f0)/sr
x=(0.3*np.sin(ph)).astype(np.float32)
tmp = tempfile.mktemp(suffix=".wav"); write_audio(tmp, x, sr)

import runtime.api as api
client = TestClient(api.app, raise_server_exceptions=False)

# health
r = client.get("/health"); print("health:", r.status_code, r.json())

# models
r = client.get("/models"); print("models:", r.status_code, len(r.json().get("models",[])), "models")

# path traversal on /output
r = client.get("/output/..%2f..%2fREADME.md"); print("/output traversal:", r.status_code)
r = client.get("/themes/..%2f..%2fREADME.md"); print("/themes traversal:", r.status_code)

# files/delete traversal
r = client.post("/files/delete", data={"path": "../README.md"}); print("files/delete traversal:", r.status_code, r.json())

# infer with bad f0 method
import io
with open(tmp,"rb") as f: data=f.read()
r = client.post("/infer", files={"audio": ("in.wav", data, "audio/wav")}, data={"model":"nonexist.pth","f0_method":"bad"})
print("infer bad f0:", r.status_code)
r = client.post("/infer", files={"audio": ("in.wav", data, "audio/wav")}, data={"model":"nonexist.pth"})
print("infer missing model:", r.status_code, r.json().get("detail","")[:60])
print("DONE")
