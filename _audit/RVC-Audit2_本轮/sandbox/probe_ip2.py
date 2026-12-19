# -*- coding: utf-8 -*-
import os, sys, struct
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
# minimal faiss IndexFlatIP (metric_type=0) builder
def build_flat_ip(vecs):
    d = vecs.shape[1]; n = vecs.shape[0]
    b = b""
    b += struct.pack("<I", 0x49467849)  # "IxFI"
    b += struct.pack("<i", d); b += struct.pack("<q", n)
    b += struct.pack("<q", 1<<20); b += struct.pack("<q", 1<<20)
    b += struct.pack("<B", 1)
    b += struct.pack("<i", 0)  # metric_type=0 = IP
    b += struct.pack("<Q", n*d)
    b += np.ascontiguousarray(vecs, dtype="<f4").tobytes()
    return b
rng = np.random.default_rng(1)
v = rng.standard_normal((15, 8)).astype(np.float32)
p = os.path.join(os.environ.get("TEMP","."), "flatip.index")
with open(p, "wb") as f: f.write(build_flat_ip(v))
from runtime import faiss_reader
idx = faiss_reader.read_faiss_index(p)
print("read faiss IndexFlatIP -> metric:", idx.metric)
q = rng.standard_normal((2,8)).astype(np.float32)
s, ix = idx.search(q, k=3)
ip = q @ v.T
ip_top = np.argsort(-ip, axis=1)[:, :3]
print("search (L2):", ix[0])
print("IP top     :", ip_top[0])
print("MISMATCH:", not np.array_equal(ix, ip_top))
print("DONE")
