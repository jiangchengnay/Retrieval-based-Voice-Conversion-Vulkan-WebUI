# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import vulkan_ops as vk
from runtime import nn
rng=np.random.default_rng(5)
fails=0
x=rng.standard_normal((2,8,24,24)).astype(np.float32)
w=rng.standard_normal((16,8,3,3)).astype(np.float32)
b=rng.standard_normal((16,)).astype(np.float32)
for st in [(1,1),(2,2),(1,2),(2,1)]:
    for pd in [(0,0),(1,1),(1,2),(2,1)]:
        try:
            g=vk.conv2d(x,w,b,stride=st,padding=pd)
        except Exception as e:
            print(f"conv2d st={st} pd={pd} EXC {type(e).__name__}: {e}"); fails+=1; continue
        n=nn._conv2d_numpy(x,w,b,st,pd,1)
        if g.shape!=n.shape:
            print(f"conv2d st={st} pd={pd} SHAPE gpu={g.shape} np={n.shape}"); fails+=1; continue
        d=float(np.max(np.abs(g.astype(np.float64)-n.astype(np.float64))))
        if d>1e-3:
            print(f"conv2d st={st} pd={pd} DIFF {d:.3e}"); fails+=1
w1=rng.standard_normal((16,8,1,1)).astype(np.float32)
g=vk.conv2d(x,w1,b,stride=1,padding=0); n=nn._conv2d_numpy(x,w1,b,1,0,1)
print("1x1 maxdiff", float(np.max(np.abs(g-n))))
print("fails=",fails,"DONE")
