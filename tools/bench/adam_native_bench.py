# -*- coding: utf-8 -*-
"""AdamW 微基准：numpy 15-pass vs CPU 融合内核（同数据交错，取 min）。

合成 94.4M 元素（60 个大参数）。2026-11-09 实测：f16 1906.9→164.9ms、
f32 773.2→172.3ms（K-120）。真实参数口径见 `adam_native_ab.py`。

用法：.venv/Scripts/python.exe tools/bench/adam_native_bench.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from runtime.train import adamw_native as AN  # noqa: E402

LR, B1, B2, MDN, VDN, EPS, WD = 1e-4, 0.8, 0.99, 0.19, 0.0297, 1e-8, 1e-2
SIZES = [(5242880, 16), (1048576, 8), (262144, 4), (65536, 16), (4096, 16)]


def make(dtype, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for base, rep in SIZES:
        for k in range(rep):
            n = base
            p = (rng.standard_normal(n) * 0.1).astype(dtype)
            g = (rng.standard_normal(n) * 0.01).astype(np.float32)
            m = (rng.standard_normal(n) * 1e-3).astype(np.float32)
            v = (rng.standard_normal(n) * 1e-4 + 1e-3).astype(np.float32)
            out.append([f'{base}_{k}', p, g, m, v])
    return out


def numpy_run(d):
    for _, p, g, m, v in d:
        p *= 1.0 - LR * WD
        t1 = np.empty_like(g)
        t2 = np.empty_like(g)
        m *= B1
        np.multiply(g, 1.0 - B1, out=t1)
        m += t1
        v *= B2
        np.multiply(g, 1.0 - B2, out=t1)
        np.multiply(t1, g, out=t1)
        v += t1
        np.divide(m, MDN, out=t1)
        np.divide(v, VDN, out=t2)
        np.sqrt(t2, out=t2)
        t2 += EPS
        t1 *= LR
        t1 /= t2
        p -= t1


def native_run(d):
    params = {x[0]: x[1] for x in d}
    gs = {x[0]: x[2] for x in d}
    ms = {x[0]: x[3] for x in d}
    vs = {x[0]: x[4] for x in d}
    return AN.update(params, ms, vs, list(params), gs,
                     LR, B1, B2, MDN, VDN, EPS, WD)


for dtype, label in ((np.float16, 'f16'), (np.float32, 'f32')):
    d = make(dtype)
    nelem = sum(x[1].size for x in d)
    A, B = [], []
    for _ in range(6):
        t = time.perf_counter()
        numpy_run(d)
        A.append(time.perf_counter() - t)
        t = time.perf_counter()
        ok = native_run(d)
        B.append(time.perf_counter() - t)
    print(f'{label}: {nelem/1e6:.1f}M 元素 × {len(d)} 参数 | '
          f'numpy min {min(A)*1000:7.1f} ms / med {sorted(A)[len(A)//2]*1000:7.1f} | '
          f'native min {min(B)*1000:6.1f} ms / med {sorted(B)[len(B)//2]*1000:6.1f} | '
          f'{min(B)/min(A)*100:5.1f}%')
print("DONE")
