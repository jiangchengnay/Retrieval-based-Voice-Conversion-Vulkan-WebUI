# -*- coding: utf-8 -*-
"""P1-007 回归测试：f32 GPU 反向 vs f64 参考 maxdiff 跨边界校验全覆盖。

问题：f32/f64 混合精度边界 maxdiff 校验未全覆盖（仅部分反向算子有）。
本测试对全部 GPU 反向接线算子（conv1d / conv1d_groups / conv2d）
统一做 GPU 输出 vs runtime.nn_backward f64 参考的 maxdiff 门禁，
全部超限即失败；缺后端实现时报告 SKIP 不判失败。

阈值：conv1d/conv2d 单次 rel_err ≤ 1e-4（与 tests_nn_backward 同口径；
GPU f32 计算 vs f64 参考的合理量级）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from runtime import backend as be
from runtime import nn_backward as nb

if be.get_backend() != "vulkan":
    print("SKIP: 非 vulkan 后端（backend=%s），无 GPU 反向可校验" % be.get_backend())
    raise SystemExit(0)

fails = []
skips = []
passed = 0


def report(name, ok, rel, skipped=None):
    global passed
    if skipped:
        skips.append("%s(%s)" % (name, skipped))
        print("  [SKIP] %s: %s" % (name, skipped))
        return
    if ok:
        passed += 1
        print("  [PASS] %s (rel_err=%.3e)" % (name, rel))
    else:
        fails.append("%s(rel_err=%.3e)" % (name, rel))
        print("  [FAIL] %s (rel_err=%.3e)" % (name, rel))


def rel_err(got, ref):
    g = np.asarray(got, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    denom = max(float(np.abs(r).max()), 1e-12)
    return float(np.abs(g - r).max()) / denom


# ---- conv1d_backward_gpu ----
print("=== conv1d_backward_gpu vs f64 参考 ===")
fn1 = be._impl("conv1d_backward_gpu")
if fn1 is None:
    skips.append("conv1d_backward_gpu(后端未实现)")
    print("  [SKIP] conv1d_backward_gpu 后端未实现")
else:
    rng = np.random.default_rng(7)
    for label, stride, pad, dil in [
        ("s=1,p=0,d=1", 1, 0, 1),
        ("s=2,p=1,d=1", 2, 1, 1),
        ("s=1,p=1,d=2", 1, 1, 2),
        ("s=2,p=(2,1),d=1", 2, (2, 1), 1),
    ]:
        x = rng.standard_normal((2, 4, 16)).astype(np.float32)
        w = rng.standard_normal((6, 4, 3)).astype(np.float32)
        # go 形状由前向决定
        from runtime import nn as nn_ops
        y = nn_ops.conv1d(x, w, None, stride=stride, padding=pad, dilation=dil)
        go = rng.standard_normal(y.shape).astype(np.float32)
        gx_r, gw_r, _ = nb.conv1d_backward(x, w, go, stride=stride, padding=pad, dilation=dil)
        gx_g, gw_g, _ = fn1(x, w, go, stride=stride, padding=pad, dilation=dil)
        e = max(rel_err(gx_g, gx_r), rel_err(gw_g, gw_r))
        report("conv1d_bwd " + label, e < 1e-4, e)

# ---- conv1d_groups_backward_gpu ----
print("=== conv1d_groups_backward_gpu vs f64 参考 ===")
fn2 = be._impl("conv1d_groups_backward_gpu")
if fn2 is None:
    skips.append("conv1d_groups_backward_gpu(后端未实现)")
    print("  [SKIP] 后端未实现")
else:
    rng = np.random.default_rng(8)
    for label, groups, stride, pad in [
        ("g=2,s=1,p=0", 2, 1, 0),
        ("g=2,s=2,p=1", 2, 2, 1),
        ("g=4,s=1,p=1", 4, 1, 1),
    ]:
        x = rng.standard_normal((2, 8, 20)).astype(np.float32)
        w = rng.standard_normal((12, 8 // groups, 3)).astype(np.float32)
        # nn.conv1d 无 groups 参数：oL 用前向公式（group conv 输出长度同）
        T = x.shape[2]
        oL = (T + 2 * pad - (w.shape[2] - 1) - 1) // stride + 1
        go = rng.standard_normal((2, w.shape[0], oL)).astype(np.float32)
        # f64 参考：组循环 nn_backward
        from runtime.vulkan_ops import _cg_bwd_numpy_fallback
        gx_r, gw_r, _ = _cg_bwd_numpy_fallback(x, w, go, groups, stride, pad, None)
        gx_g, gw_g, _ = fn2(x, w, go, groups, stride=stride, padding=pad)
        e = max(rel_err(gx_g, gx_r), rel_err(gw_g, gw_r))
        report("cg_bwd " + label, e < 1e-4, e)

# ---- conv2d_backward_gpu ----
print("=== conv2d_backward_gpu vs f64 参考 ===")
fn3 = be._impl("conv2d_backward_gpu")
if fn3 is None:
    skips.append("conv2d_backward_gpu(后端未实现)")
    print("  [SKIP] 后端未实现")
else:
    rng = np.random.default_rng(9)
    for label, stride, pad, dil in [
        ("s=1,p=0,d=1", 1, 0, 1),
        ("s=(2,1),p=(1,1),d=1", (2, 1), (1, 1), 1),
        ("s=1,p=1,d=2", 1, 1, 2),
    ]:
        x = rng.standard_normal((2, 3, 8, 8)).astype(np.float32)
        w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
        from runtime import nn as nn_ops
        y = nn_ops.conv2d(x, w, None, stride=stride, padding=pad, dilation=dil)
        go = rng.standard_normal(y.shape).astype(np.float32)
        gx_r, gw_r, _ = nb.conv2d_backward(x, w, go, stride=stride, padding=pad, dilation=dil)
        gx_g, gw_g, _ = fn3(x, w, go, stride=stride, padding=pad, dilation=dil)
        e = max(rel_err(gx_g, gx_r), rel_err(gw_g, gw_r))
        report("conv2d_bwd " + label, e < 1e-4, e)

print("=====")
print("结果: %d 通过, %d 失败, %d 跳过" % (passed, len(fails), len(skips)))
if fails:
    for f in fails:
        print("FAIL:", f)
    raise SystemExit(1)
print("PASS: P1-007 GPU反向算子 f32/f64 跨边界 maxdiff 校验全覆盖")
