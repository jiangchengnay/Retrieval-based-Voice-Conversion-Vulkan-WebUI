# -*- coding: utf-8 -*-
"""复现 BUG-007：set_clarity_mix 模块全局在多线程并发下串味。"""
import os, sys, threading, time
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime.models import vits

observed = []
lock = threading.Lock()

def worker(mix, tag):
    # 模拟 api.py: set_clarity_mix(mix) 然后推理读取
    vits.set_clarity_mix(mix)
    time.sleep(0.001)  # 模拟设置与读取之间的调度窗口
    got = vits.get_clarity_mix()
    with lock:
        observed.append((tag, mix, got))

# 两个"请求"并发设不同值
threads = []
for mix, tag in [(0.2, "A"), (1.0, "B")]:
    for _ in range(50):
        t = threading.Thread(target=worker, args=(mix, tag))
        threads.append(t)
for t in threads: t.start()
for t in threads: t.join()

# 统计：tag A 应始终读到 0.2，tag B 应读到 1.0
mism = [(tag, set_v, got) for (tag, set_v, got) in observed if abs(set_v - got) > 1e-9]
print(f"total={len(observed)} mismatch={len(mism)}")
for m in mism[:8]:
    print("  串味:", m)
print("BUG-007 reproduced" if mism else "no race observed")
print("DONE")
