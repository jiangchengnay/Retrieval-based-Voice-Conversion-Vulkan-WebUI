# -*- coding: utf-8 -*-
"""AdamW 内核探针：numpy 原实现 vs numba 融合内核（单 pass，bit-exact 校验）。

背景（2026-11-08 CPU 剖析，B=1 10 步）：
  `_adam_update` 累计 8.47s / 20 次调用 = 0.42s/次，每步 G+D 两次 ≈ 0.85s，
  占单步 4.9s 的 17%，是主机侧第二大单项（最大是 GPU 本身 0.90s）。

  现实现每参数 11 个 numpy pass + 2 个 empty_like 临时数组（52M 参数 ⇒
  每步分配/释放约 416MB），Python 层 numpy 调用约 5000+ 次/步。

  本探针只回答两件事：
    1. 纯 AdamW 数学在现代 CPU 上到底该多快（带宽下限）；
    2. numba 融合内核能否 **bit-exact** 复现 numpy 结果的每一位
       （逐元素独立运算，只要公式顺序一致，float32 结果应逐位相同）。

用法：.venv/Scripts/python.exe tools/bench/adam_probe.py [total_M]
默认 total_M=34（判别器参数量级，34M）。
"""
import sys
import time

import numpy as np
from numba import njit, prange

TOTAL_M = float(sys.argv[1]) if len(sys.argv) > 1 else 34.0
TARGET = int(TOTAL_M * 1e6)

# 典型 GAN 参数形状（放大到目标总量）
BASE_SHAPES = [
    (192, 192, 5), (384, 192, 5), (768, 192, 5), (192, 768, 24),
    (1024, 192), (192, 1024), (192, 192), (768, 768), (1, 192), (512, 192, 3),
]


def build_params(total):
    shapes, got = [], 0
    while got < total:
        for sh in BASE_SHAPES:
            n = int(np.prod(sh))
            if got + n > total:
                sh = (int(total - got),)
                n = sh[0]
            shapes.append(sh)
            got += n
            if got >= total:
                break
    return shapes


SHAPES = build_params(TARGET)


@njit(parallel=True, cache=False)
def _adamw_numba(p, g, m, v, lr, b1, b2, mdn, vdn, eps, wd):
    n = p.size
    lr32 = np.float32(lr)
    b132 = np.float32(b1)
    b232 = np.float32(b2)
    mdn32 = np.float32(mdn)
    vdn32 = np.float32(vdn)
    eps32 = np.float32(eps)
    if wd != 0.0:
        c = np.float32(1.0 - lr * wd)
        for i in prange(n):
            p[i] = p[i] * c
    om1 = np.float32(1.0 - b1)
    om2 = np.float32(1.0 - b2)
    for i in prange(n):
        gi = g[i]
        # 严格对齐 numpy 版顺序：m*=b1; m+=(1-b1)*g; v*=b2; v+=((1-b2)*g)*g
        t = om1 * gi
        mi = m[i] * b132 + t
        t2 = om2 * gi
        t2 = t2 * gi
        vi = v[i] * b232 + t2
        m[i] = mi
        v[i] = vi
        mh = mi / mdn32
        vh = vi / vdn32
        vh = np.sqrt(vh)
        vh = vh + eps32
        p[i] = p[i] - ((mh * lr32) / vh)


def adam_numpy(params, grads, m, v, lr, b1, b2, mdn, vdn, eps, wd):
    for name in params:
        p = params[name]
        g = np.asarray(grads[name], dtype=np.float32)
        if wd:
            p *= 1.0 - lr * wd
        t1 = np.empty_like(g)
        t2 = np.empty_like(g)
        m[name] *= b1
        np.multiply(g, 1.0 - b1, out=t1)
        m[name] += t1
        v[name] *= b2
        np.multiply(g, 1.0 - b2, out=t1)
        np.multiply(t1, g, out=t1)
        v[name] += t1
        np.divide(m[name], mdn, out=t1)
        np.divide(v[name], vdn, out=t2)
        np.sqrt(t2, out=t2)
        t2 += eps
        t1 *= lr
        t1 /= t2
        p -= t1


def build():
    rng = np.random.default_rng(0)
    params, grads = {}, {}
    for i, sh in enumerate(SHAPES):
        params['p%d' % i] = rng.standard_normal(sh, dtype=np.float32) * 0.05
        grads['p%d' % i] = rng.standard_normal(sh, dtype=np.float32) * 0.01
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    return params, grads, m, v


def main():
    LR, B1, B2, EPS, WD = 1e-4, 0.8, 0.99, 1e-8, 0.01
    MDN, VDN = 0.2, 0.009999999

    params, grads, m, v = build()
    n_el = sum(x.size for x in params.values())
    print('PROBE params=%d tensors, %.1fM elements (%.0f MB f32)'
          % (len(params), n_el / 1e6, n_el * 4 / 1048576))

    # ---- 预热 numba 编译（用最小张量）----
    _p = np.zeros(4, np.float32); _g = np.zeros(4, np.float32)
    _m = np.zeros(4, np.float32); _v = np.zeros(4, np.float32)
    _adamw_numba(_p, _g, _m, _v, LR, B1, B2, MDN, VDN, EPS, WD)
    _adamw_numba(_p, _g, _m, _v, LR, B1, B2, MDN, VDN, EPS, WD)

    # ---- numpy 原实现 ----
    t0 = time.perf_counter()
    adam_numpy(params, grads, m, v, LR, B1, B2, MDN, VDN, EPS, WD)
    t_np = time.perf_counter() - t0
    snap_p = {k: x.copy() for k, x in params.items()}

    # ---- numba 融合（重放同一初值：把 p 还原后重算）----
    params2, grads2, m2, v2 = build()
    t0 = time.perf_counter()
    for _i, name in enumerate(params2):
        # numba 0.67 + numpy 2.4：多维数组上用 p[i] 线性索引会越界崩溃
        # （实测 segfault），一律传 reshape(-1) 的连续视图（零拷贝）。
        _adamw_numba(params2[name].reshape(-1), grads2[name].reshape(-1),
                     m2[name].reshape(-1), v2[name].reshape(-1),
                     LR, B1, B2, MDN, VDN, EPS, WD)
    t_nb = time.perf_counter() - t0

    md = max(float(np.max(np.abs(snap_p[k] - params2[k]))) for k in params)
    md_m = max(float(np.max(np.abs(m[k] - m2[k]))) for k in m)
    md_v = max(float(np.max(np.abs(v[k] - v2[k]))) for k in v)

    print('numpy  单次更新: %.3fs  (%.1f GB/s 有效带宽)'
          % (t_np, n_el * 4 * 6 / t_np / 1e9))
    print('numba  单次更新: %.3fs  (%.1f GB/s)  加速 %.2fx'
          % (t_nb, n_el * 4 * 6 / t_nb / 1e9, t_np / t_nb))
    print('bit-exact 校验: max|Δp|=%.3e  max|Δm|=%.3e  max|Δv|=%.3e'
          % (md, md_m, md_v))
    print('VERDICT:', 'BIT_EXACT_OK' if (md == 0.0 and md_m == 0.0 and md_v == 0.0)
          else 'DIFF (非逐位一致)')


if __name__ == '__main__':  # Windows: numba parallel 用 spawn，必须保护入口
    main()
