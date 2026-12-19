# -*- coding: utf-8 -*-
"""runtime.nn_backward 反向算子集测试（T44）。

对每个 bp 算子：随机小张量 + 固定 grad_out，用中心差分（eps=1e-5，纯 float64
参考前向）数值梯度对照，相对误差阈值 1e-4（浮点协议见 nn_backward docstring）。

用法::

    python runtime/tests_nn_backward.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime import nn as nn_ops  # noqa: E402
from runtime import nn_backward as nb  # noqa: E402

RESULTS: list[tuple[str, bool, float]] = []


def report(name, ok, err):
    RESULTS.append((name, ok, float(err)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  (rel_err={err:.3e})")
    if not ok:
        raise AssertionError(f"{name} 数值梯度对照失败 rel_err={err:.3e}")


def rel_err(got, num, atol=1e-8):
    got = np.asarray(got, dtype=np.float64).ravel()
    num = np.asarray(num, dtype=np.float64).ravel()
    denom = float(np.max(np.abs(num))) + atol
    return float(np.max(np.abs(got - num)) / denom)


def grad_and_check(name, bp, fwd, args, kwargs=None, eps=1e-5, only=None,
                   tol=1e-4):
    """通用：bp(*args, **kwargs) 给出梯度元组；fwd(*args) -> 输出。

    数值梯度的标量 = sum(fwd(*args) * go)，go 为随机 grad_out。
    ``only`` 指定要核对的参数下标（默认 bp 返回的个数）。
    """
    kwargs = kwargs or {}
    out = np.asarray(fwd(*args, **kwargs), dtype=np.float64)
    go = np.random.default_rng(abs(hash(name)) % 2**31).standard_normal(out.shape)
    grads = bp(*args, go)
    if isinstance(grads, np.ndarray):
        grads = (grads,)
    nums = nb.numerical_grad(
        lambda *a: np.sum(np.asarray(fwd(*a, **kwargs), dtype=np.float64) * go),
        tuple(args), only=only, eps=eps,
    )
    check_idx = list(range(len(grads))) if only is None else sorted(only)
    worst = 0.0
    for i, gi in enumerate(grads):
        if gi is None:
            continue
        idx_of_param = check_idx[i] if only is None else i
        if idx_of_param not in nums:
            continue
        e = rel_err(gi, nums[idx_of_param])
        worst = max(worst, e)
        if e > tol:
            report(f"{name}[grad#{i}]", False, e)
            return
    report(name, worst < tol, worst)


def frand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def test_linear():
    print("=== linear_backward ===")
    x, w, b = frand(3, 8), frand(5, 8), frand(5)
    grad_and_check(
        "linear(no bias)",
        lambda x_, w_, go: nb.linear_backward(x_, w_, go, None),
        lambda x_, w_: nn_ops.linear(x_, w_),
        (x, w),
    )
    grad_and_check(
        "linear(bias)",
        lambda x_, w_, b_, go: nb.linear_backward(x_, w_, go, b_),
        lambda x_, w_, b_: nn_ops.linear(x_, w_, b_),
        (x, w, b),
    )


def test_conv1d():
    print("=== conv1d_backward ===")
    x, w = frand(2, 4, 16), frand(6, 4, 3)
    b = frand(6)
    for stride, pad, dil in [(1, 0, 1), (2, 1, 1), (2, (2, 1), 1), (1, 1, 2)]:
        grad_and_check(
            f"conv1d(s={stride},p={pad},d={dil})",
            lambda x_, w_, go, s=stride, p=pad, d=dil: nb.conv1d_backward(
                x_, w_, go, stride=s, padding=p, dilation=d, b=None),
            lambda x_, w_, s=stride, p=pad, d=dil: nn_ops.conv1d(
                x_, w_, stride=s, padding=p, dilation=d),
            (x, w),
        )
    # bias
    grad_and_check(
        "conv1d bias",
        lambda x_, w_, b_, go: nb.conv1d_backward(x_, w_, go, stride=2, padding=1, b=b_),
        lambda x_, w_, b_: nn_ops.conv1d(x_, w_, b_, stride=2, padding=1),
        (x, w, b),
    )


def test_conv2d():
    print("=== conv2d_backward ===")
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 3, 12, 12))
    w = rng.standard_normal((5, 3, 3, 3))
    b = rng.standard_normal(5)
    for stride, pad, dil in [(1, 0, 1), ((2, 1), (1, 1), 1), (1, 1, 2)]:
        grad_and_check(
            f"conv2d(s={stride},p={pad},d={dil})",
            lambda x_, w_, go, s=stride, p=pad, d=dil: nb.conv2d_backward(
                x_, w_, go, stride=s, padding=p, dilation=d, b=None),
            lambda x_, w_, s=stride, p=pad, d=dil: nn_ops.conv2d(
                x_, w_, stride=s, padding=p, dilation=d),
            (x, w),
        )
    grad_and_check(
        "conv2d bias",
        lambda x_, w_, b_, go: nb.conv2d_backward(x_, w_, go, stride=(2, 1), padding=(1, 1), b=b_),
        lambda x_, w_, b_: nn_ops.conv2d(x_, w_, b_, stride=(2, 1),
                                         padding=(1, 1)),
        (x, w, b),
    )


def test_conv_transpose1d():
    print("=== conv_transpose1d_backward ===")
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 4, 16))
    w = rng.standard_normal((4, 6, 3))
    b = rng.standard_normal(6)
    for stride, pad, op, dil in [(1, 0, 0, 1), (2, 1, 0, 1), (2, 1, 1, 1),
                                 (2, 1, 0, 2)]:
        grad_and_check(
            f"convT(s={stride},p={pad},op={op},d={dil})",
            lambda x_, w_, go, s=stride, p=pad, o=op, d=dil:
                nb.conv_transpose1d_backward(
                    x_, w_, go, stride=s, padding=p, output_padding=o,
                    dilation=d, b=None),
            lambda x_, w_, s=stride, p=pad, o=op, d=dil:
                nn_ops.conv_transpose1d(
                    x_, w_, stride=s, padding=p, output_padding=o, dilation=d),
            (x, w),
        )
    grad_and_check(
        "convT bias",
        lambda x_, w_, b_, go: nb.conv_transpose1d_backward(x_, w_, go, stride=2, padding=1, b=b_),
        lambda x_, w_, b_: nn_ops.conv_transpose1d(
            x_, w_, b_, stride=2, padding=1),
        (x, w, b),
    )


def test_layer_norm():
    print("=== layer_norm_backward ===")
    rng = np.random.default_rng(4)
    x = rng.standard_normal((4, 3, 12))
    g = rng.standard_normal(12)
    be = rng.standard_normal(12)

    def bp(x_, g_, be_, go):
        return nb.layer_norm_backward(x_, g_, be_, go)

    grad_and_check("layer_norm", bp, nn_ops.layer_norm, (x, g, be))


def test_activations():
    print("=== activations ===")
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, 4, 8))
    for name, fwd, bp in [
        ("softmax", lambda a: nn_ops.softmax(a, axis=-1),
         lambda a, go: nb.softmax_backward(nn_ops.softmax(a, axis=-1), go)),
        ("relu", nn_ops.relu, nb.relu_backward),
        ("leaky_relu", lambda a: nn_ops.leaky_relu(a, 0.1),
         lambda a, go: nb.leaky_relu_backward(a, go, 0.1)),
        ("gelu", nn_ops.gelu, nb.gelu_backward),
        ("sigmoid", nn_ops.sigmoid,
         lambda a, go: nb.sigmoid_backward(nn_ops.sigmoid(a), go)),
        ("tanh", nn_ops.tanh, lambda a, go: nb.tanh_backward(nn_ops.tanh(a), go)),
    ]:
        grad_and_check(name, bp, fwd, (x,))


def test_embedding():
    print("=== embedding_backward ===")
    rng = np.random.default_rng(6)
    ids = np.array([[0, 1, 2], [1, 2, 3]])
    table = rng.standard_normal((4, 5))
    out = nn_ops.embedding(ids, table)
    go = rng.standard_normal(out.shape)
    gt = nb.embedding_backward(ids, go, table.shape)
    num = np.zeros_like(table)
    for i, g2 in zip(ids.ravel(), go.reshape(-1, 5)):
        num[i] += g2
    e = float(np.abs(gt - num).max())
    report("embedding", e < 1e-9, e)


def test_interpolate():
    print("=== interpolate_linear_backward ===")
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 3, 10))
    for sf in (2, 3):
        grad_and_check(
            f"interp(sf={sf})",
            lambda x_, go, s=sf: nb.interpolate_linear_backward(x_, go, s),
            lambda x_, s=sf: nn_ops.interpolate_linear(x_, scale_factor=s),
            (x,),
        )
    # axis 测试
    x2 = rng.standard_normal((2, 10, 3))
    grad_and_check(
        "interp(axis=1)",
        lambda x_, go: nb.interpolate_linear_backward(x_, go, 2, axis=1),
        lambda x_: nn_ops.interpolate_linear(x_, scale_factor=2, axis=1),
        (x2,),
    )


def test_einsum():
    print("=== einsum_backward ===")
    rng = np.random.default_rng(8)
    A = rng.standard_normal((2, 3, 4))
    B = rng.standard_normal((2, 5, 4))
    C = rng.standard_normal((7, 4))  # 标签 "md" -> m=7, d=4 与 A 的 d=4 对齐
    exprs = [
        ("bqd,bkd->bqk", (A, B)),
        ("bqd,md->bqm", (A, C)),
        ("bqk,bkd->bqd", (B, B.transpose(0, 2, 1))),
    ]
    for expr, arrs in exprs:
        go_shape = np.einsum(expr, *arrs).shape
        grad_and_check(
            f"einsum({expr})",
            lambda *a, e_=expr: nb.einsum_backward(e_, a[:-1], a[-1]),
            lambda *a, e_=expr: np.einsum(e_, *a[:-1]),
            arrs + (np.random.default_rng(9).standard_normal(go_shape),),
        )


def test_shape_ops():
    print("=== 形状类算子（手算对照）===")
    rng = np.random.default_rng(10)
    x = rng.standard_normal((2, 3, 16))
    go = rng.standard_normal((2, 3, 8))
    # slice
    g = nb.slice_backward(go, x.shape, 3, 11, axis=-1)
    num = np.zeros_like(x)
    num[:, :, 3:11] = go
    report("slice_backward", float(np.abs(g - num).max()) < 1e-12,
           float(np.abs(g - num).max()))
    # pad
    gx = nb.pad_backward(go, 2, 3, axis=-1)
    num = go[:, :, 2:-3]
    report("pad_backward", float(np.abs(gx - num).max()) < 1e-12,
           float(np.abs(gx - num).max()))
    # flip
    xf = np.flip(x, axis=1)
    gf = nb.flip_backward(xf, axis=1)
    report("flip_backward", float(np.abs(gf - x).max()) < 1e-12,
           float(np.abs(gf - x).max()))
    # repeat_interleave
    y = np.repeat(x, 4, axis=-1)
    gy = nb.repeat_interleave_backward(x, y, 4, axis=-1)
    num = y.reshape(2, 3, 16, 4).sum(axis=-1)
    report("repeat_interleave_backward",
           float(np.abs(gy - num).max()) < 1e-12,
           float(np.abs(gy - num).max()))


def _mel_fwd_f64(y, n_fft, hop, win, n_mels, sr, fmin, fmax):
    """纯 float64 的 mel 前向参考（与 runtime.train.mel_processing 同链）。"""
    from runtime.dsp.mel import mel_filter_bank

    mb = mel_filter_bank(sr, n_fft, n_mels, fmin, fmax, htk=False).astype(np.float64)
    pad = (n_fft - hop) // 2
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    out = []
    for b in range(y.shape[0]):
        x = np.pad(y[b], (pad, pad), mode="reflect")
        n = len(x)
        nf = 1 + (n - n_fft) // hop
        idx = np.arange(n_fft)[None, :] + hop * np.arange(nf)[:, None]
        S = np.fft.rfft(x[idx] * w, n=n_fft, axis=1).T
        mag = np.sqrt(S.real ** 2 + S.imag ** 2 + 2e-7)
        out.append(np.log(np.maximum(mb @ mag, 2e-6)))
    return np.stack(out, axis=0)


def test_mel_spectrogram():
    print("=== mel_spectrogram_backward ===")
    rng = np.random.default_rng(11)
    n_fft, hop, win, n_mels, sr = 64, 16, 64, 8, 8000
    y = (rng.standard_normal((1, 160)) * 0.3)

    def fwd(y_):
        return _mel_fwd_f64(y_, n_fft, hop, win, n_mels, sr, 0.0, None)

    def bp(y_, go):
        return nb.mel_spectrogram_backward(
            y_, go, n_fft, sr, hop, win, n_mels, 0.0, None, center=False)

    grad_and_check("mel_spectrogram", bp, fwd, (y,), eps=1e-6)
    # 与 float32 前向（runtime）的输出一致 + float32 下梯度合理
    from runtime.train.mel_processing import mel_spectrogram_torch

    y32 = y.astype(np.float32)
    out32 = np.asarray(mel_spectrogram_torch(
        y32, n_fft, n_mels, sr, hop, win, 0.0, None, center=False), dtype=np.float64)
    out64 = fwd(y)
    e = float(np.abs(out32 - out64).max())
    print(f"  float32 vs float64 mel fwd max|Δ|={e:.2e}")
    go = rng.standard_normal(out32.shape)
    gy = bp(y, go)
    num = nb.numerical_grad(
        lambda ya: np.sum(np.asarray(mel_spectrogram_torch(
            ya.astype(np.float32), n_fft, n_mels, sr, hop, win, 0.0, None,
            center=False), dtype=np.float64) * go), (y,), eps=1e-3)
    e2 = rel_err(gy, num[0])
    report(f"mel(f32 fwd, eps=1e-3)", e2 < 1e-2, e2)


def main():
    print("===== runtime/tests_nn_backward.py =====")
    test_linear()
    test_conv1d()
    test_conv2d()
    test_conv_transpose1d()
    test_layer_norm()
    test_activations()
    test_embedding()
    test_interpolate()
    test_einsum()
    test_shape_ops()
    test_mel_spectrogram()
    fails = [n for n, ok, _ in RESULTS if not ok]
    print(
        f"\n结果: {len(RESULTS) - len(fails)}/{len(RESULTS)} 通过"
        + ("" if not fails else f"，失败: {fails}")
    )
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
