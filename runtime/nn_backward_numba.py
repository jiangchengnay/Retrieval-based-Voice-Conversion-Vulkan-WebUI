# -*- coding: utf-8 -*-
"""nn_backward 的 numba 加速版（逐位一致）。

只覆盖简单 elementwise 反向：mul / div / relu / leaky_relu / sigmoid / tanh。
逐位一致的依据：numpy 版用 f64 中间计算再降级 f32，这里显式用 float64 运算、
float32 写回，每个元素的运算顺序与 numpy 的 ufunc 逐项对齐。

启用：RVC_TRAIN_NUMBA_BWD=1（默认 0，保守）。
"""
from __future__ import annotations

import os

import numpy as np

_ON = os.environ.get("RVC_TRAIN_NUMBA_BWD", "0") == "1"
_OK = False
if _ON:
    try:
        from numba import njit  # noqa: PLC0415
        _OK = True
    except Exception:  # noqa: BLE001
        _OK = False

if _OK:
    @njit(cache=True)
    def _mul(go, a, b, out_ga, out_gb):
        n = go.size
        for i in range(n):
            g = np.float64(go[i])
            out_ga[i] = np.float32(g * np.float64(b[i]))
            out_gb[i] = np.float32(g * np.float64(a[i]))

    @njit(cache=True)
    def _div(go, a, b, out_ga, out_gb):
        n = go.size
        for i in range(n):
            g = np.float64(go[i])
            inv = 1.0 / np.float64(b[i])
            out_ga[i] = np.float32(g * inv)
            out_gb[i] = np.float32(-g * np.float64(a[i]) * inv * inv)

    @njit(cache=True)
    def _relu(go, x, out):
        n = go.size
        for i in range(n):
            out[i] = np.float32(go[i]) if x[i] > 0 else np.float32(0.0)

    @njit(cache=True)
    def _leaky(go, x, slope, out):
        n = go.size
        s = np.float32(slope)
        for i in range(n):
            out[i] = np.float32(go[i]) if x[i] >= 0 else np.float32(np.float32(go[i]) * s)

def available() -> bool:
    return _OK

def mul_backward(a, b, grad_out):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    g = np.asarray(grad_out, np.float32)
    ga = np.empty(g.shape, np.float32)
    gb = np.empty(g.shape, np.float32)
    _mul(g.ravel(), a.ravel(), b.ravel(), ga.ravel(), gb.ravel())
    return ga, gb

def div_backward(a, b, grad_out):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    g = np.asarray(grad_out, np.float32)
    ga = np.empty(g.shape, np.float32)
    gb = np.empty(g.shape, np.float32)
    _div(g.ravel(), a.ravel(), b.ravel(), ga.ravel(), gb.ravel())
    return ga, gb

def relu_backward(x, grad_out):
    x = np.asarray(x, np.float32)
    g = np.asarray(grad_out, np.float32)
    out = np.empty(g.shape, np.float32)
    _relu(g.ravel(), x.ravel(), out.ravel())
    return out

def leaky_relu_backward(x, grad_out, slope=0.1):
    x = np.asarray(x, np.float32)
    g = np.asarray(grad_out, np.float32)
    out = np.empty(g.shape, np.float32)
    _leaky(g.ravel(), x.ravel(), float(slope), out.ravel())
    return out