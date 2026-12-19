# -*- coding: utf-8 -*-
import os, sys, tempfile
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.pipeline import Pipeline
from runtime.native_config import Config
from runtime.retrieval import FeatureIndex

pipe = Pipeline(48000, Config())
# _resolve_index cases
for fi, ir in [(None,0.75),(None,0.0),("",0.75),("nonexist.npz",0.75)]:
    try:
        idx, vecs = pipe._resolve_index(fi, ir)
        print(f"_resolve_index({fi!r},{ir}) -> index={idx is not None}, vectors={vecs is not None}")
    except Exception as e:
        print(f"_resolve_index({fi!r},{ir}) EXC {type(e).__name__}: {e}")

# FeatureIndex instance
d = tempfile.mkdtemp()
fidx = FeatureIndex(dim=8); fidx.add(np.random.randn(20,8).astype(np.float32))
idx, vecs = pipe._resolve_index(fidx, 0.75)
print("instance FeatureIndex: index set, vectors shape", None if vecs is None else vecs.shape)
print("DONE")
