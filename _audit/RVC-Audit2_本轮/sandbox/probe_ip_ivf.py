# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.ivf_index import IVFIndex
rng=np.random.default_rng(0)
v=rng.standard_normal((50,8)).astype(np.float32)
iv=IVFIndex(dim=8, nlist=4, nprobe=4, metric="IP")
iv.train(v); iv.add(v, np.arange(50))
q=rng.standard_normal((5,8)).astype(np.float32)
s,ix=iv.search(q,k=3)
ip=q@v.T
ip_top=np.argsort(-ip,axis=1)[:,:3]
same=[np.array_equal(ix[r],ip_top[r]) for r in range(5)]
print("IVF metric:", iv.metric)
print("IVF IP-index search vs IP-top same:", same)
print("=> IVF also searches L2 regardless of metric:", not all(same))
print("DONE")
