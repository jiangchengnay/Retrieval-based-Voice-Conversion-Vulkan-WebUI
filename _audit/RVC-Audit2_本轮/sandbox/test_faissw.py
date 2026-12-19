# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.retrieval import FeatureIndex
from runtime.ivf_index import IVFIndex
from runtime import faiss_writer as fw
from runtime import faiss_reader as fr

d = tempfile.mkdtemp()
rng = np.random.default_rng(0)
fails=0

# Flat L2 roundtrip
v = rng.standard_normal((50, 8)).astype(np.float32)
idx = FeatureIndex(dim=8); idx.add(v)
p = os.path.join(d,"flat.index")
fw.write_faiss_index(idx, p)
back = fr.read_faiss_index(p)
print("flat ntotal", back.ntotal, "vs", idx.ntotal, "vecdiff", float(np.max(np.abs(back._vectors - v))))

# IVF roundtrip
iv = IVFIndex(dim=8, nlist=4, nprobe=1)
iv.train(v); iv.add(v, np.arange(50))
p2 = os.path.join(d,"ivf.index")
try:
    fw.write_faiss_index(iv, p2)
    back2 = fr.read_faiss_index(p2)
    print("ivf ntotal", back2.ntotal, "vs", iv.ntotal)
except Exception as e:
    print("IVF write/read EXC", type(e).__name__, e); fails+=1

# test the normalize_speaker_info hardcoded 109
from runtime.train.process_ckpt import normalize_speaker_info as n1
from runtime.vc import normalized_speaker_info as n2
info = [{"id":0,"name":"a"},{"id":150,"name":"high"},{"id":109,"name":"edge"}]
print("process_ckpt normalize (hard 109):", n1(info))
print("vc normalize (n_spk=200):", n2({"speaker_info":info}, 200))
print("DONE")
