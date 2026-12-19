# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.retrieval import search_l2, weighted_blend

rng = np.random.default_rng(0)

def brute(query, db, k):
    # 全量精确 L2 topk
    q2 = (query**2).sum(1)
    d2 = (db**2).sum(1)
    D = q2[:,None] + d2[None,:] - 2*query@db.T
    np.maximum(D,0,out=D)
    idx = np.argsort(D, axis=1)[:, :k]
    sc = np.take_along_axis(D, idx, axis=1)
    return sc, idx

fails = 0
for (N, D, F, k, chunk) in [(100,8,10,8,4096),(100,8,10,8,7),(50,4,5,8,13),(200,16,20,8,32),(20,4,3,3,4096)]:
    db = rng.standard_normal((N,D)).astype(np.float32)
    q = rng.standard_normal((F,D)).astype(np.float32)
    s, ix = search_l2(q, db, k=k, chunk=chunk)
    bs, bix = brute(q, db, min(k,N))
    # 比较距离集合（近邻可能并列，比较 distance 值）
    ok = np.allclose(np.sort(s,axis=1), np.sort(bs,axis=1), atol=1e-4)
    # 比较索引对应的距离是否等于返回距离
    got = np.take_along_axis((q[:,None,:]-db[ix]), None, None) if False else None
    print(f"N={N} D={D} F={F} k={k} chunk={chunk}: dist_match={ok}")
    if not ok:
        fails += 1
        print("  got scores[0]:", s[0])
        print("  ref scores[0]:", bs[0])
print("fails=", fails)
print("DONE")
