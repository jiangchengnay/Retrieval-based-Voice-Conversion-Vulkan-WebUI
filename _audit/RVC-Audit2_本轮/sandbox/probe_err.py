# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np

# 1) FeatureIndex.load on a corrupted/non-npz file
from runtime.retrieval import FeatureIndex
import tempfile
d = tempfile.mkdtemp()
p = os.path.join(d, "bad.npz")
with open(p,"wb") as f: f.write(b"not a zip")
try:
    FeatureIndex.load(p); print("bad npz: NOT rejected (BAD)")
except Exception as e:
    print("bad npz rejected:", type(e).__name__)

# 2) safetensors truncated
from runtime import safetensors as st
p2 = os.path.join(d,"t.safetensors")
import json
h = json.dumps({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}).encode()
with open(p2,"wb") as f: f.write(np.uint64(len(h)).tobytes()); f.write(h)  # no data
try:
    r = st.SafetensorsReader(p2); print("truncated st: NOT rejected (BAD)")
except Exception as e:
    print("truncated st rejected:", type(e).__name__, str(e)[:50])

# 3) ivf load bad
from runtime.ivf_index import IVFIndex
p3 = os.path.join(d,"bad.ivf.npz")
with open(p3,"wb") as f: f.write(b"PKgarbage")
try:
    IVFIndex.load(p3); print("bad ivf: NOT rejected (BAD)")
except Exception as e:
    print("bad ivf rejected:", type(e).__name__)
print("DONE")
