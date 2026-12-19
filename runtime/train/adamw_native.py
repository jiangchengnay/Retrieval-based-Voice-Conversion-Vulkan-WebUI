# -*- coding: utf-8 -*-
"""AdamW 融合内核的 ctypes 绑定（CPU，SIMD，单 pass）。

`runtime/train/train.py:_adam_update_numpy` 原实现每个参数要跑 15 个 numpy pass
（约 138 B/元素内存流量）。本模块把它换成一次遍历（约 24 B/元素），
**逐位一致**（所有中间值 f32，运算顺序与 numpy 版逐条对齐；p 只在读写时
与 f16 互转，f16 侧舍入一致）。

缺 DLL 或形状/dtype 不符时 `update()` 返回 False，调用方回退 numpy 实现。

DLL 构建：
    cd engine/cpu && zig build-lib adamw_cpu.zig -dynamic -O ReleaseFast \
        -femit-bin=zig-out/bin/adamw_cpu.dll
可用 `RVC_ADAMW_DLL` 指定其他路径；`RVC_TRAIN_ADAM_NATIVE=0` 强制关闭。
"""
from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

_ABI_VERSION = 1

_lib = None
_load_error = None


class _Desc(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.c_void_p),
        ("g", ctypes.c_void_p),
        ("m", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("n", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
    ]


def _candidates():
    env = os.environ.get("RVC_ADAMW_DLL")
    if env:
        yield env
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    yield os.path.join(root, "engine", "cpu", "zig-out", "bin", "adamw_cpu.dll")
    yield os.path.join(root, "engine", "cpu", "zig-out", "bin", "libadamw_cpu.so")


def _load():
    global _lib, _load_error
    if _lib is not None or _load_error is not None:
        return _lib
    if sys.platform != "win32" and not sys.platform.startswith("linux"):
        _load_error = f"unsupported platform {sys.platform}"
        return None
    for path in _candidates():
        if not os.path.exists(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            lib.rvc_adamw_abi_version.restype = ctypes.c_uint32
            if lib.rvc_adamw_abi_version() != _ABI_VERSION:
                _load_error = f"abi mismatch in {path}"
                return None
            fn = lib.rvc_adamw_batch
            fn.restype = None
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_float, ctypes.c_float,
                ctypes.c_float, ctypes.c_uint16, ctypes.c_uint32,
            ]
            _lib = lib
            return _lib
        except Exception as exc:  # noqa: BLE001
            _load_error = f"{path}: {exc}"
    _load_error = "adamw_cpu.dll not found"
    return None


def available() -> bool:
    return _load() is not None


def load_error() -> str | None:
    _load()
    return _load_error


def update(params, moments_m, moments_v, names, grads, lr, b1, b2,
           denom_m, denom_v, eps, wd) -> bool:
    """对 `names` 里所有参数做一次 AdamW 单步（就地）。

    返回 True 表示整批都由内核处理；False 表示调用方必须回退 numpy
    （未加载 DLL，或存在形状/dtype/连续性不符的参数——宁可不做也不做错）。
    """
    lib = _load()
    if lib is None:
        return False
    descs = []
    arrays = []  # 保持引用，避免内核执行期间被 GC 回收
    for name in names:
        g = grads.get(name)
        if g is None:
            continue
        # 与 numpy 路径一致：BatchTensor / 非 f32 的梯度先转成 f32 数组。
        if not isinstance(g, np.ndarray) or g.dtype != np.float32:
            g = np.asarray(g, dtype=np.float32)
        if not g.flags.c_contiguous:
            g = np.ascontiguousarray(g)
        p = params[name]
        m = moments_m[name]
        v = moments_v[name]
        if p.shape != g.shape or m.shape != g.shape or v.shape != g.shape:
            return False
        if not (g.flags.c_contiguous and m.flags.c_contiguous
                and v.flags.c_contiguous):
            return False
        if p.dtype == np.float16:
            flags = 1
            if not p.flags.c_contiguous:
                return False
        elif p.dtype == np.float32:
            flags = 0
            if not p.flags.c_contiguous:
                return False
        else:
            return False
        descs.append(_Desc(p.ctypes.data, g.ctypes.data, m.ctypes.data,
                           v.ctypes.data, p.size, flags))
        arrays.append((p, g, m, v))
    if not descs:
        return True
    buf = (_Desc * len(descs))(*descs)
    c32 = np.float32(1.0 - lr * wd) if wd else np.float32(1.0)
    c16 = np.float16(1.0 - lr * wd) if wd else np.float16(1.0)
    lib.rvc_adamw_batch(
        ctypes.cast(buf, ctypes.c_void_p), len(descs),
        ctypes.c_float(lr), ctypes.c_float(b1), ctypes.c_float(b2),
        ctypes.c_float(denom_m), ctypes.c_float(denom_v),
        ctypes.c_float(eps),
        ctypes.c_float(np.float32(1.0 - b1)), ctypes.c_float(np.float32(1.0 - b2)),
        ctypes.c_float(c32), ctypes.c_uint16(int(c16.view(np.uint16))),
        1 if wd else 0,
    )
    return True


def selftest(verbose: bool = False) -> bool:
    """小规模自检：与 numpy 参考实现逐位比对（f32 与 f16 各一组）。"""
    if not available():
        if verbose:
            print(f"[adamw_native] 不可用：{load_error()}")
        return False
    rng = np.random.default_rng(1234)
    ok = True
    for dtype in (np.float32, np.float16):
        n = 4001
        p0 = (rng.standard_normal(n) * 0.1).astype(dtype)
        g0 = (rng.standard_normal(n) * 0.01).astype(np.float32)
        m0 = (rng.standard_normal(n) * 1e-3).astype(np.float32)
        v0 = (rng.standard_normal(n) * 1e-4 + 1e-3).astype(np.float32)
        lr, b1, b2, mdn, vdn, eps, wd = 1e-4, 0.8, 0.99, 0.19, 0.0297, 1e-8, 1e-2
        # 参考：train.py 的 numpy 实现（逐条抄）
        p, g, m, v = p0.copy(), g0.copy(), m0.copy(), v0.copy()
        p *= 1.0 - lr * wd
        t1 = np.empty_like(g)
        t2 = np.empty_like(g)
        m *= b1
        np.multiply(g, 1.0 - b1, out=t1)
        m += t1
        v *= b2
        np.multiply(g, 1.0 - b2, out=t1)
        np.multiply(t1, g, out=t1)
        v += t1
        np.divide(m, mdn, out=t1)
        np.divide(v, vdn, out=t2)
        np.sqrt(t2, out=t2)
        t2 += eps
        t1 *= lr
        t1 /= t2
        p -= t1
        # 内核
        q = {"p": p0.copy()}
        mm = {"p": m0.copy()}
        vv = {"p": v0.copy()}
        if not update(q, mm, vv, ["p"], {"p": g0}, lr, b1, b2, mdn, vdn, eps, wd):
            ok = False
            continue
        bits = np.uint16 if dtype == np.float16 else np.uint32
        same = (q["p"].view(bits) == p.view(bits)).all() and \
               (mm["p"].view(np.uint32) == m.view(np.uint32)).all() and \
               (vv["p"].view(np.uint32) == v.view(np.uint32)).all()
        if verbose:
            d = np.abs(q["p"].astype(np.float32) - p.astype(np.float32)).max()
            print(f"[adamw_native] {np.dtype(dtype).name}: 逐位一致={same} maxabs={d:.3e}")
        ok = ok and bool(same)
    return ok


if __name__ == "__main__":
    print("available:", available(), "error:", load_error())
    print("selftest:", selftest(verbose=True))
