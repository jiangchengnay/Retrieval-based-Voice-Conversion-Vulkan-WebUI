# -*- coding: utf-8 -*-
import os, sys, struct
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np

def build_flat_ip(vecs):
    d=vecs.shape[1]; n=vecs.shape[0]; b=b""
    b+=struct.pack("<I",0x49467849)
    b+=struct.pack("<i",d)+struct.pack("<q",n)
    b+=struct.pack("<q",1<<20)+struct.pack("<q",1<<20)
    b+=struct.pack("<B",1)+struct.pack("<i",0)  # IP
    b+=struct.pack("<Q",n*d)
    b+=np.ascontiguousarray(vecs,dtype="<f4").tobytes()
    return b

rng=np.random.default_rng(1)
v=rng.standard_normal((15,8)).astype(np.float32)
p=os.path.join(os.environ.get("TEMP","."),"flatip.index")
open(p,"wb").write(build_flat_ip(v))
from runtime import faiss_reader
idx=faiss_reader.read_faiss_index(p)
print("metric:",idx.metric)
q=rng.standard_normal((5,8)).astype(np.float32)
s,ix=idx.search(q,k=3)
ip=q@v.T
ip_top=np.argsort(-ip,axis=1)[:,:3]
for r in range(5):
    same=np.array_equal(ix[r],ip_top[r])
    print(f"row{r}: L2={ix[r].tolist()} IP={ip_top[r].tolist()} same={same}")
print("DONE")
