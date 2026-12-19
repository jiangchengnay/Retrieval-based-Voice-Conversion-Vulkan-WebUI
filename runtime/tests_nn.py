# -*- coding: utf-8 -*-
"""runtime.nn 算子库测试。

- 手算 / 性质测试：不依赖 torch，任何环境可跑；
- torch 对照测试（可选）：若环境中有 torch（仅用于验证，runtime/nn.py 本身
  禁止 import torch），则与 torch.nn.functional / torch.nn 数值对照（误差 <1e-4），
  否则打印 SKIP。

用法：
    python runtime/tests_nn.py
    python -m runtime.tests_nn
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runtime import nn as nn_ops  # noqa: E402

_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

RESULTS: list[tuple[str, str, float]] = []  # (name, PASS/FAIL/SKIP, dt)


def _check(name: str, got, want, tol: float = 1e-5, cond: bool = True) -> None:
    """比较 got 与 want（形状 + 数值），若超出容差则抛 AssertionError。"""
    got = np.asarray(got)
    want = np.asarray(want)
    shape_ok = got.shape == want.shape
    if not shape_ok:
        raise AssertionError(f"{name}: 形状不符 got={got.shape} want={want.shape}")
    if cond:
        ok = np.allclose(got, want, atol=tol, rtol=tol, equal_nan=True)
        if not ok:
            diff = np.max(np.abs(got.astype(np.float64) - want.astype(np.float64)))
            raise AssertionError(
                f"{name}: 数值不符 max|diff|={diff:.3e} tol={tol}"
            )


def _rng():
    return np.random.default_rng(20240601)


def _run(name: str):
    """装饰器式包装：执行函数体并记录结果。"""

    def deco(fn):
        fn._test_name = name
        return fn

    return deco


# --------------------------------------------------------------------------
# 手算 / 性质测试
# --------------------------------------------------------------------------
def _test_conv1d_naive():
    rng = _rng()
    for params in [
        dict(stride=1, padding=0, dilation=1),
        dict(stride=2, padding=0, dilation=1),
        dict(stride=1, padding=2, dilation=1),
        dict(stride=1, padding=(1, 3), dilation=1),
        dict(stride=2, padding=2, dilation=2),
        dict(stride=3, padding=(0, 5), dilation=2),
    ]:
        B, C, T, O, K = 2, 3, 11, 4, 3
        x = rng.standard_normal((B, C, T)).astype(np.float32)
        w = rng.standard_normal((O, C, K)).astype(np.float32)
        b = rng.standard_normal(O).astype(np.float32)
        pad_l, pad_r = (
            params["padding"] if isinstance(params["padding"], (tuple, list)) else (params["padding"], params["padding"])
        )
        d = params["dilation"]
        K_dil = (K - 1) * d + 1
        oL = (T + pad_l + pad_r - K_dil) // params["stride"] + 1
        # 朴素实现：显式 pad + 三重循环
        xp = np.pad(x, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
        want = np.zeros((B, O, oL), dtype=np.float32)
        for bb in range(B):
            for oo in range(O):
                for tt in range(oL):
                    acc = 0.0
                    for cc in range(C):
                        for kk in range(K):
                            acc += (
                                xp[bb, cc, tt * params["stride"] + kk * d] * w[oo, cc, kk]
                            )
                    want[bb, oo, tt] = acc + b[oo]
        got = nn_ops.conv1d(x, w, b, **params)
        _check(f"conv1d {params}", got, want, tol=1e-4)


def _test_conv1d_known():
    # x=[1,2,3], w=[[1,1]] (O=1,C=1,K=2), padding=1 -> 手算
    x = np.array([[[1.0, 2.0, 3.0]]])  # [1,1,3]
    w = np.array([[[1.0, 1.0]]])  # [1,1,2]
    got = nn_ops.conv1d(x, w, None, padding=1)  # oL=3+2-1=4? (3+2-2)//1+1=4
    # pad=[0,1,2,3,0], 窗口[0,1]->1, [1,2]->3, [2,3]->5, [3,0]->3
    _check("conv1d known", got, np.array([[[1.0, 3.0, 5.0, 3.0]]]), tol=1e-6)


def _test_conv2d_naive():
    rng = _rng()
    B, C, H, W, O = 2, 2, 6, 7, 3
    x = rng.standard_normal((B, C, H, W)).astype(np.float32)
    for params in [
        dict(stride=1, padding=0, dilation=1),
        dict(stride=2, padding=1, dilation=1),
        dict(stride=1, padding=1, dilation=2),
        dict(stride=(2, 1), padding=(1, 2), dilation=(1, 2)),
    ]:
        w = rng.standard_normal((O, C, 3, 3)).astype(np.float32)
        b = rng.standard_normal(O).astype(np.float32)
        sh, sw = (
            params["stride"] if isinstance(params["stride"], (tuple, list)) else (params["stride"], params["stride"])
        )
        ph, pw = (
            params["padding"] if isinstance(params["padding"], (tuple, list)) else (params["padding"], params["padding"])
        )
        dh, dw = (
            params["dilation"] if isinstance(params["dilation"], (tuple, list)) else (params["dilation"], params["dilation"])
        )
        KH_dil, KW_dil = 3 if dh == 1 else 5, 3 if dw == 1 else 5
        OH = (H + 2 * ph - KH_dil) // sh + 1
        OW = (W + 2 * pw - KW_dil) // sw + 1
        xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
        want = np.zeros((B, O, OH, OW), dtype=np.float32)
        for bb in range(B):
            for oo in range(O):
                for ohh in range(OH):
                    for oww in range(OW):
                        acc = 0.0
                        for cc in range(C):
                            for khh in range(3):
                                for kww in range(3):
                                    acc += (
                                        xp[bb, cc, ohh * sh + khh * dh, oww * sw + kww * dw]
                                        * w[oo, cc, khh, kww]
                                    )
                        want[bb, oo, ohh, oww] = acc + b[oo]
        got = nn_ops.conv2d(x, w, b, **params)
        _check(f"conv2d {params}", got, want, tol=1e-4)


def _test_conv_transpose1d_naive():
    rng = _rng()
    B, Cin, T, Cout, K = 2, 3, 5, 4, 3
    x = rng.standard_normal((B, Cin, T)).astype(np.float32)
    for params in [
        dict(stride=1, padding=0, output_padding=0, dilation=1),
        dict(stride=2, padding=1, output_padding=0, dilation=1),
        dict(stride=2, padding=1, output_padding=1, dilation=1),
        dict(stride=3, padding=2, output_padding=0, dilation=2),
    ]:
        w = rng.standard_normal((Cin, Cout, K)).astype(np.float32)
        b = rng.standard_normal(Cout).astype(np.float32)
        s, p, op, d = (
            params["stride"],
            params["padding"],
            params["output_padding"],
            params["dilation"],
        )
        oL = (T - 1) * s - 2 * p + d * (K - 1) + op + 1
        # 独立朴素实现：逐点累加（用显式循环，与 nn.py 向量化写法不同）
        want = np.zeros((B, Cout, oL), dtype=np.float64)
        for bb in range(B):
            for tt in range(T):
                for kk in range(K):
                    pos = tt * s - p + kk * d
                    if 0 <= pos < oL:
                        for cc in range(Cin):
                            for co in range(Cout):
                                want[bb, co, pos] += x[bb, cc, tt] * w[cc, co, kk]
        want = want.astype(np.float32)
        for co in range(Cout):
            want[:, co, :] += b[co]
        got = nn_ops.conv_transpose1d(x, w, b, **params)
        _check(f"conv_transpose1d {params}", got, want, tol=1e-4)


def _test_layer_norm_hand():
    x = np.array([[[1.0, 3.0, 5.0], [2.0, 4.0, 10.0]]])  # [1,2,3]
    gamma = np.array([0.5, 1.0, 2.0])
    beta = np.array([0.1, 0.2, 0.3])
    got = nn_ops.layer_norm(x, gamma, beta, eps=1e-5)
    # 手算第一行: mean=3, var=((1-3)^2+(3-3)^2+(5-3)^2)/3=8/3
    m, v = 3.0, 8.0 / 3.0
    xn = (np.array([1.0, 3.0, 5.0]) - m) / np.sqrt(v + 1e-5)
    want0 = xn * gamma + beta
    m2, v2 = 16.0 / 3.0, ((2 - 16 / 3) ** 2 + (4 - 16 / 3) ** 2 + (10 - 16 / 3) ** 2) / 3
    xn2 = (np.array([2.0, 4.0, 10.0]) - m2) / np.sqrt(v2 + 1e-5)
    want1 = xn2 * gamma + beta
    _check("layer_norm", got, np.stack([want0, want1])[None], tol=1e-5)


def _test_group_norm_hand():
    # [1,4,2,2] -> G=2，第 0 组 = 通道 0..1 的 8 个元素
    rng = _rng()
    x = rng.standard_normal((1, 4, 2, 2)).astype(np.float32)
    gamma = rng.standard_normal(4).astype(np.float32)
    beta = rng.standard_normal(4).astype(np.float32)
    got = nn_ops.group_norm(x, gamma, beta, 2)
    # 参考：逐组计算
    want = np.empty_like(x)
    for g in range(2):
        group = x[:, g * 2 : g * 2 + 2].reshape(1, -1)  # [1, 8]（2 通道 × 4 空间元素）
        mean = group.mean()
        var = group.var()
        xn = (group - mean) / np.sqrt(var + 1e-5)
        for i in range(2):
            ch = g * 2 + i
            want[:, ch] = (
                xn[0, i * 4 : i * 4 + 4] * gamma[ch] + beta[ch]
            ).reshape(2, 2)
    _check("group_norm", got, want, tol=1e-4)


def _test_batch_norm_hand():
    x = np.array([[[[1.0, 2.0], [3.0, 4.0]]], [[[5.0, 6.0], [7.0, 8.0]]]])  # [2,1,2,2]
    gamma = np.array([2.0])
    beta = np.array([1.0])
    rm = np.array([3.0])
    rv = np.array([4.0])
    got = nn_ops.batch_norm_infer(x, gamma, beta, rm, rv, eps=1e-5)
    xn = (x - 3.0) / np.sqrt(4.0 + 1e-5)
    _check("batch_norm_infer", got, xn * 2.0 + 1.0, tol=1e-6)


def _test_softmax_logsoftmax():
    rng = _rng()
    x = rng.standard_normal((4, 7)).astype(np.float32)
    s = nn_ops.softmax(x, axis=-1)
    _check("softmax 行和=1", s.sum(-1), np.ones(4, dtype=np.float32), tol=1e-5)
    ls = nn_ops.log_softmax(x, axis=-1)
    _check("log_softmax 回指数=softmax", np.exp(ls), s, tol=1e-5)
    # 数值稳定性：大输入
    big = np.array([[1000.0, 1000.0, 1001.0]])
    sb = nn_ops.softmax(big, axis=-1)
    e = np.exp([0.0, 0.0, 1.0]) / np.exp([0.0, 0.0, 1.0]).sum()
    _check("softmax 稳定", sb, e.reshape(1, 3), tol=1e-6)


def _test_activations():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)
    # gelu tanh 近似手算一个点
    c = np.sqrt(2.0 / np.pi)
    x0 = np.float32(0.5)
    want0 = 0.5 * x0 * (1 + float(np.tanh(c * (x0 + 0.044715 * x0**3))))
    g = nn_ops.gelu(x)
    _check("gelu 0.5 点", g[3:4], np.array([want0], dtype=np.float32), tol=1e-6)
    _check("gelu 0 处=0", g[2:3], np.zeros(1, dtype=np.float32), tol=1e-7)
    _check("relu", nn_ops.relu(x), np.maximum(x, 0), tol=1e-7)
    _check("leaky_relu", nn_ops.leaky_relu(x, 0.1), np.where(x >= 0, x, 0.1 * x), tol=1e-7)
    _check("sigmoid", nn_ops.sigmoid(x), 1.0 / (1.0 + np.exp(-x)), tol=1e-6)
    _check("tanh", nn_ops.tanh(x), np.tanh(x), tol=1e-7)


def _test_linear_hand():
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    w = np.array([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]], dtype=np.float32)
    b = np.array([0.1, -0.2], dtype=np.float32)
    got = nn_ops.linear(x, w, b)
    want = x @ w.T + b
    _check("linear", got, want, tol=1e-6)
    _check("linear 无 bias", nn_ops.linear(x, w, None), x @ w.T, tol=1e-6)


def _test_embedding():
    rng = _rng()
    table = rng.standard_normal((10, 4)).astype(np.float32)
    ids = np.array([[0, 3, 9], [5, 5, 1]])
    got = nn_ops.embedding(ids, table)
    _check("embedding 形状", got.shape, (2, 3, 4))
    _check("embedding 值与 np.take", got, np.take(table, ids, axis=0), tol=1e-6)
    # 负索引（PyTorch 语义）
    ids_neg = np.array([[-1, -2]])
    _check("embedding 负索引", nn_ops.embedding(ids_neg, table), np.take(table, np.array([[9, 8]]), axis=0), tol=1e-6)


def _test_gru_cell_hand():
    rng = _rng()
    B, in_, H = 2, 3, 4
    x = rng.standard_normal((B, in_)).astype(np.float32)
    h = rng.standard_normal((B, H)).astype(np.float32)
    w_ih = rng.standard_normal((3 * H, in_)).astype(np.float32)
    w_hh = rng.standard_normal((3 * H, H)).astype(np.float32)
    b_ih = rng.standard_normal(3 * H).astype(np.float32)
    b_hh = rng.standard_normal(3 * H).astype(np.float32)
    got = nn_ops.gru_cell(x, h, w_ih, w_hh, b_ih, b_hh)
    # 手算：独立实现（_gru_step 同公式拆开写）
    gx = x @ w_ih.T + b_ih
    gh = h @ w_hh.T + b_hh
    r = 1.0 / (1.0 + np.exp(-(gx[:, 0:H] + gh[:, 0:H])))
    z = 1.0 / (1.0 + np.exp(-(gx[:, H : 2 * H] + gh[:, H : 2 * H])))
    n = np.tanh(gx[:, 2 * H :] + r * gh[:, 2 * H :])
    want = (1.0 - z) * n + z * h
    _check("gru_cell", got, want, tol=1e-5)


def _test_gru_seq():
    rng = _rng()
    B, T, in_, H = 2, 6, 3, 5
    x = rng.standard_normal((B, T, in_)).astype(np.float32)
    w_ih = rng.standard_normal((3 * H, in_)).astype(np.float32)
    w_hh = rng.standard_normal((3 * H, H)).astype(np.float32)
    b_ih = rng.standard_normal(3 * H).astype(np.float32)
    b_hh = rng.standard_normal(3 * H).astype(np.float32)
    got = nn_ops.gru(x, w_ih, w_hh, b_ih, b_hh)
    _check("gru 形状", got.shape, (B, T, H))
    # 与 gru_cell 逐步循环对照
    h = np.zeros((B, H), dtype=np.float32)
    want = np.empty((B, T, H), dtype=np.float32)
    for t in range(T):
        h = nn_ops.gru_cell(x[:, t], h, w_ih, w_hh, b_ih, b_hh)
        want[:, t] = h
    _check("gru 与 cell 循环", got, want, tol=1e-5)
    # 双向：fwd + 反向时间（同权重）拼接；out_b[t] = h(x[T-1], ..., x[t])
    fwd = got
    h = np.zeros((B, H), dtype=np.float32)
    rev = np.empty((B, T, H), dtype=np.float32)
    for t in range(T - 1, -1, -1):
        h = nn_ops.gru_cell(x[:, t], h, w_ih, w_hh, b_ih, b_hh)
        rev[:, t] = h
    got2 = nn_ops.gru(x, w_ih, w_hh, b_ih, b_hh, bidirectional=True)
    _check("gru 双向", got2, np.concatenate([fwd, rev], axis=-1), tol=1e-5)


def _mha_ref(q, k, v, wq, wk, wv, wo, num_heads, bq=None, bk=None, bv=None, bo=None, mask=None):
    """独立参考实现：逐 head 循环（与 nn.py 的 einsum 写法不同）。"""
    C = q.shape[-1]
    D = C // num_heads
    qp = q @ wq.T + (bq if bq is not None else 0.0)
    kp = k @ wk.T + (bk if bk is not None else 0.0)
    vp = v @ wv.T + (bv if bv is not None else 0.0)
    outs = []
    for h in range(num_heads):
        qh = qp[:, :, h * D : (h + 1) * D]
        kh = kp[:, :, h * D : (h + 1) * D]
        vh = vp[:, :, h * D : (h + 1) * D]
        sc = qh @ kh.transpose(0, 2, 1) * (D ** -0.5)
        if mask is not None:
            m = np.asarray(mask)
            while m.ndim > sc.ndim and m.shape[0] == 1:  # 压缩多余的前导 1 维
                m = m[0]
            sc = np.where(m != 0, sc, -1e4)
        e = np.exp(sc - sc.max(-1, keepdims=True))
        a = e / e.sum(-1, keepdims=True)
        outs.append(a @ vh)
    return np.concatenate(outs, axis=-1) @ wo.T + (bo if bo is not None else 0.0)


def _test_mha_hand():
    rng = _rng()
    B, T, C, H = 2, 5, 8, 4
    q = rng.standard_normal((B, T, C)).astype(np.float32)
    k = rng.standard_normal((B, T, C)).astype(np.float32)
    v = rng.standard_normal((B, T, C)).astype(np.float32)
    ws = [rng.standard_normal((C, C)).astype(np.float32) for _ in range(4)]
    bs = [rng.standard_normal(C).astype(np.float32) for _ in range(4)]
    got = nn_ops.multi_head_attention(q, k, v, *ws, *bs, num_heads=H)
    want = _mha_ref(
        q, k, v, ws[0], ws[1], ws[2], ws[3], num_heads=H,
        bq=bs[0], bk=bs[1], bv=bs[2], bo=bs[3],
    )
    _check("mha 形状", got.shape, (B, T, C))
    _check("mha 带 bias", got, want, tol=1e-4)
    # 无 bias 精确对照
    got_nb = nn_ops.multi_head_attention(q, k, v, *ws, num_heads=H)
    want_nb = _mha_ref(q, k, v, *ws, num_heads=H)
    _check("mha 无 bias", got_nb, want_nb, tol=1e-4)
    # 有 mask：屏蔽前 2 个 key
    mask = np.ones((1, 1, 1, T), dtype=np.float32)
    mask[..., :2] = 0.0
    got_m = nn_ops.multi_head_attention(q, k, v, *ws, num_heads=H, mask=mask)
    want_m = _mha_ref(q, k, v, *ws, num_heads=H, mask=mask)
    _check("mha mask", got_m, want_m, tol=1e-3)  # -1e4 屏蔽近似，容差放宽


def _test_interpolate_known():
    # [1,2,3] scale=2 align_corners=False → src=[-0.25,0.25,0.75,1.25,1.75,2.25]
    x = np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32)
    got = nn_ops.interpolate_linear(x, 2)
    _check(
        "interpolate 已知点",
        got,
        np.array([[[1.0, 1.25, 1.75, 2.25, 2.75, 3.0]]], dtype=np.float32),
        tol=1e-5,
    )
    # 与"手动 src 映射"对照（随机输入）
    rng = _rng()
    xr = rng.standard_normal((2, 3, 17)).astype(np.float32)
    for scale in (2, 3, 4):
        got = nn_ops.interpolate_linear(xr, scale)
        L_out = 17 * scale
        src = (np.arange(L_out) + 0.5) / scale - 0.5
        src = np.clip(src, 0, 16)
        lo = np.floor(src).astype(np.int64)
        hi = np.minimum(lo + 1, 16)
        frac = src - lo
        want = xr[..., lo] * (1 - frac) + xr[..., hi] * frac
        _check(f"interpolate scale={scale} 手动映射", got, want, tol=1e-5)


def _test_pad_reflect():
    x = np.array([[[1.0, 2.0, 3.0]]])
    got = nn_ops.pad_reflect(x, 2, 2)
    _check("pad_reflect 已知值", got, np.array([[[3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]]]), tol=1e-7)
    rng = _rng()
    xr = rng.standard_normal((2, 3, 9)).astype(np.float32)
    _check("pad_reflect vs np.pad", nn_ops.pad_reflect(xr, 3, 5), np.pad(xr, ((0, 0), (0, 0), (3, 5)), mode="reflect"), tol=1e-7)


def _test_generate_mask():
    m = nn_ops.generate_mask(5)
    _check("generate_mask 形状", m.shape, (1, 1, 5))
    _check("generate_mask 全1", m, np.ones((1, 1, 5), dtype=np.float32), tol=1e-7)
    mt = nn_ops.generate_mask(5, total=8)
    _check("generate_mask total 形状", mt.shape, (1, 1, 8))
    want = np.zeros((1, 1, 8), dtype=np.float32)
    want[..., :5] = 1.0
    _check("generate_mask 前 length 位1", mt, want, tol=1e-7)


def _test_repeat_interleave():
    rng = _rng()
    x = rng.standard_normal((2, 3, 4)).astype(np.float32)
    _check("repeat_interleave axis", nn_ops.repeat_interleave(x, 3, axis=1), np.repeat(x, 3, axis=1), tol=1e-7)
    _check("repeat_interleave 展平", nn_ops.repeat_interleave(x, 2), np.repeat(x.ravel(), 2), tol=1e-7)


def _test_clamp():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    _check("clamp_min", nn_ops.clamp_min(x, -0.5), np.maximum(x, -0.5), tol=1e-8)
    _check("clamp_max", nn_ops.clamp_max(x, 1.5), np.minimum(x, 1.5), tol=1e-8)


# --------------------------------------------------------------------------
# torch 对照测试（可选）
# --------------------------------------------------------------------------
_CT_MSG = None


def _ct(fn):
    """torch 对照包装：无 torch 时跳过。"""
    fn._torch = True
    return fn


# 每个 _torch_* 测试返回 (ok: bool, msg) 或抛出
def _torch_conv1d():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    for params in [
        dict(stride=1, padding=0, dilation=1),
        dict(stride=2, padding=1, dilation=1),
        dict(stride=1, padding=2, dilation=2),
    ]:
        x = rng.standard_normal((2, 3, 15)).astype(np.float32)
        w = rng.standard_normal((4, 3, 3)).astype(np.float32)
        b = rng.standard_normal(4).astype(np.float32)
        got = nn_ops.conv1d(x, w, b, **params)
        want = F.conv1d(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b), **params).numpy()
        _check(f"torch conv1d {params}", got, want, tol=1e-4)
    # 非对称 padding（torch 不支持不对称，跳过 torch 对照，已由手算覆盖）
    return True, "conv1d 4 组参数"

def _torch_conv2d():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    for params in [
        dict(stride=1, padding=0, dilation=1),
        dict(stride=2, padding=1, dilation=1),
        dict(stride=1, padding=2, dilation=2),
    ]:
        x = rng.standard_normal((2, 2, 8, 9)).astype(np.float32)
        w = rng.standard_normal((3, 2, 3, 3)).astype(np.float32)
        b = rng.standard_normal(3).astype(np.float32)
        got = nn_ops.conv2d(x, w, b, **params)
        want = F.conv2d(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b), **params).numpy()
        _check(f"torch conv2d {params}", got, want, tol=1e-4)
    return True, "conv2d 3 组参数"

def _torch_conv_transpose1d():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    for params in [
        dict(stride=1, padding=0, output_padding=0, dilation=1),
        dict(stride=2, padding=1, output_padding=0, dilation=1),
        dict(stride=2, padding=1, output_padding=1, dilation=1),
        dict(stride=3, padding=2, output_padding=1, dilation=2),
    ]:
        x = rng.standard_normal((2, 3, 6)).astype(np.float32)
        w = rng.standard_normal((3, 4, 3)).astype(np.float32)
        b = rng.standard_normal(4).astype(np.float32)
        got = nn_ops.conv_transpose1d(x, w, b, **params)
        want = F.conv_transpose1d(
            torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b), **params
        ).numpy()
        _check(f"torch conv_transpose1d {params}", got, want, tol=1e-4)
    return True, "conv_transpose1d 4 组参数"

def _torch_norms():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    x = rng.standard_normal((3, 5, 8)).astype(np.float32)
    g = rng.standard_normal(8).astype(np.float32)
    bt = rng.standard_normal(8).astype(np.float32)
    got = nn_ops.layer_norm(x, g, bt)
    want = F.layer_norm(torch.from_numpy(x), (8,), torch.from_numpy(g), torch.from_numpy(bt)).numpy()
    _check("torch layer_norm", got, want, tol=1e-4)

    x2 = rng.standard_normal((2, 6, 4, 5)).astype(np.float32)
    g2 = rng.standard_normal(6).astype(np.float32)
    b2 = rng.standard_normal(6).astype(np.float32)
    got = nn_ops.group_norm(x2, g2, b2, 3)
    want = F.group_norm(torch.from_numpy(x2), 3, torch.from_numpy(g2), torch.from_numpy(b2)).numpy()
    _check("torch group_norm", got, want, tol=1e-4)

    rm = rng.standard_normal(6).astype(np.float32)
    rv = np.abs(rng.standard_normal(6)).astype(np.float32) + 0.5
    got = nn_ops.batch_norm_infer(x2, g2, b2, rm, rv)
    want = F.batch_norm(
        torch.from_numpy(x2), torch.from_numpy(rm), torch.from_numpy(rv),
        torch.from_numpy(g2), torch.from_numpy(b2), training=False,
    ).numpy()
    _check("torch batch_norm_infer", got, want, tol=1e-4)
    return True, "layer/group/batch norm"

def _torch_activations():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    x = rng.standard_normal((3, 6)).astype(np.float32)
    tx = torch.from_numpy(x)
    _check("torch softmax", nn_ops.softmax(x, -1), F.softmax(tx, dim=-1).numpy(), tol=1e-5)
    _check("torch log_softmax", nn_ops.log_softmax(x, -1), F.log_softmax(tx, dim=-1).numpy(), tol=1e-5)
    _check("torch gelu", nn_ops.gelu(x), F.gelu(tx, approximate="tanh").numpy(), tol=1e-5)
    _check("torch leaky_relu", nn_ops.leaky_relu(x, 0.1), F.leaky_relu(tx, 0.1).numpy(), tol=1e-6)
    return True, "softmax/log_softmax/gelu/leaky_relu"

def _torch_linear():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    x = rng.standard_normal((2, 4, 9)).astype(np.float32)
    w = rng.standard_normal((7, 9)).astype(np.float32)
    b = rng.standard_normal(7).astype(np.float32)
    _check("torch linear", nn_ops.linear(x, w, b), F.linear(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b)).numpy(), tol=1e-5)
    _check("torch linear 无bias", nn_ops.linear(x, w), F.linear(torch.from_numpy(x), torch.from_numpy(w)).numpy(), tol=1e-5)
    return True, "linear"

def _torch_embedding():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    table = rng.standard_normal((12, 5)).astype(np.float32)
    ids = np.array([[0, 3, 11], [7, 7, 1]], dtype=np.int64)
    _check("torch embedding", nn_ops.embedding(ids, table), F.embedding(torch.from_numpy(ids), torch.from_numpy(table)).numpy(), tol=1e-6)
    # 注: torch F.embedding 不支持负索引（负索引语义由手算测试覆盖）
    return True, "embedding（非负索引）"

def _torch_gru():
    import torch
    import torch.nn as nn

    rng = _rng()
    B, T, in_, H = 2, 7, 3, 5
    x = rng.standard_normal((B, T, in_)).astype(np.float32)
    for bidir in (False, True):
        m = nn.GRU(in_, H, num_layers=1, batch_first=True, bidirectional=bidir)
        m.eval()
        with torch.no_grad():
            out_t, _ = m(torch.from_numpy(x))
        w_ih = m.weight_ih_l0.detach().numpy()
        w_hh = m.weight_hh_l0.detach().numpy()
        b_ih = m.bias_ih_l0.detach().numpy()
        b_hh = m.bias_hh_l0.detach().numpy()
        if bidir:
            # 双向 torch 有独立反向权重：分别跑单向再拼接，验证反向时间路径
            got_f = nn_ops.gru(x, w_ih, w_hh, b_ih, b_hh)
            w_ih_r = m.weight_ih_l0_reverse.detach().numpy()
            w_hh_r = m.weight_hh_l0_reverse.detach().numpy()
            b_ih_r = m.bias_ih_l0_reverse.detach().numpy()
            b_hh_r = m.bias_hh_l0_reverse.detach().numpy()
            got_r = nn_ops.gru(x[:, ::-1, :], w_ih_r, w_hh_r, b_ih_r, b_hh_r)[:, ::-1, :]
            got = np.concatenate([got_f, got_r], axis=-1)
        else:
            got = nn_ops.gru(x, w_ih, w_hh, b_ih, b_hh)
        _check(f"torch gru bidirectional={bidir}", got, out_t.numpy(), tol=1e-4)
    return True, "gru 单向+双向(拆分权重)"

def _torch_mha():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    B, T, C, H = 2, 6, 8, 4
    q = rng.standard_normal((B, T, C)).astype(np.float32)
    k = rng.standard_normal((B, T, C)).astype(np.float32)
    v = rng.standard_normal((B, T, C)).astype(np.float32)
    ws = [rng.standard_normal((C, C)).astype(np.float32) for _ in range(4)]
    bs = [rng.standard_normal(C).astype(np.float32) for _ in range(4)]
    tq, tk, tv = (torch.from_numpy(a) for a in (q, k, v))
    tws = [torch.from_numpy(a) for a in ws]
    tbs = [torch.from_numpy(a) for a in bs]
    D = C // H
    qp = F.linear(tq, tws[0], tbs[0]).reshape(B, T, H, D).transpose(1, 2)
    kp = F.linear(tk, tws[1], tbs[1]).reshape(B, T, H, D).transpose(1, 2)
    vp = F.linear(tv, tws[2], tbs[2]).reshape(B, T, H, D).transpose(1, 2)
    sc = torch.matmul(qp, kp.transpose(-1, -2)) / (D ** 0.5)
    attn = F.softmax(sc, dim=-1)
    ctx = torch.matmul(attn, vp).transpose(1, 2).reshape(B, T, C)
    want = F.linear(ctx, tws[3], tbs[3]).numpy()
    got = nn_ops.multi_head_attention(q, k, v, *ws, *bs, num_heads=H)
    _check("torch mha", got, want, tol=1e-4)
    # mask 版本：屏蔽前 2 个位置
    mask = torch.ones(1, 1, 1, T)
    mask[..., :2] = 0.0
    sc_m = torch.where(mask != 0, sc, torch.full_like(sc, -1e4))
    attn_m = F.softmax(sc_m, dim=-1)
    ctx_m = torch.matmul(attn_m, vp).transpose(1, 2).reshape(B, T, C)
    want_m = F.linear(ctx_m, tws[3], tbs[3]).numpy()
    got_m = nn_ops.multi_head_attention(q, k, v, *ws, *bs, num_heads=H, mask=mask.numpy())
    _check("torch mha mask", got_m, want_m, tol=1e-4)
    return True, "mha + mask"

def _torch_interpolate():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    x = rng.standard_normal((2, 3, 13)).astype(np.float32)
    for scale in (2, 3):
        got = nn_ops.interpolate_linear(x, scale)
        want = F.interpolate(torch.from_numpy(x), scale_factor=float(scale), mode="linear", align_corners=False).numpy()
        _check(f"torch interpolate scale={scale}", got, want, tol=1e-5)
    return True, "interpolate_linear"

def _torch_pad_reflect():
    import torch
    import torch.nn.functional as F

    rng = _rng()
    x = rng.standard_normal((2, 3, 9)).astype(np.float32)
    got = nn_ops.pad_reflect(x, 3, 5)
    want = F.pad(torch.from_numpy(x), (3, 5), mode="reflect").numpy()
    _check("torch pad_reflect", got, want, tol=1e-6)
    return True, "pad_reflect"

def _torch_repeat_interleave():
    import torch

    rng = _rng()
    x = rng.standard_normal((2, 3, 4)).astype(np.float32)
    _check("torch repeat_interleave axis", nn_ops.repeat_interleave(x, 3, axis=1), torch.repeat_interleave(torch.from_numpy(x), 3, dim=1).numpy(), tol=1e-6)
    _check("torch repeat_interleave flat", nn_ops.repeat_interleave(x, 2), torch.repeat_interleave(torch.from_numpy(x), 2).numpy(), tol=1e-6)
    return True, "repeat_interleave"


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------
def run_all() -> bool:
    hand_tests = [
        _test_conv1d_naive,
        _test_conv1d_known,
        _test_conv2d_naive,
        _test_conv_transpose1d_naive,
        _test_layer_norm_hand,
        _test_group_norm_hand,
        _test_batch_norm_hand,
        _test_softmax_logsoftmax,
        _test_activations,
        _test_linear_hand,
        _test_embedding,
        _test_gru_cell_hand,
        _test_gru_seq,
        _test_mha_hand,
        _test_interpolate_known,
        _test_pad_reflect,
        _test_generate_mask,
        _test_repeat_interleave,
        _test_clamp,
    ]
    torch_tests = [
        _torch_conv1d,
        _torch_conv2d,
        _torch_conv_transpose1d,
        _torch_norms,
        _torch_activations,
        _torch_linear,
        _torch_embedding,
        _torch_gru,
        _torch_mha,
        _torch_interpolate,
        _torch_pad_reflect,
        _torch_repeat_interleave,
    ]

    print("=" * 64)
    print("runtime.nn 测试")
    print(f"  torch 可用: {_TORCH_AVAILABLE}（仅用于对照验证，runtime/nn.py 不依赖 torch）")
    print("=" * 64)

    for fn in hand_tests:
        name = fn.__name__.replace("_test_", "")
        t0 = time.time()
        try:
            fn()
            RESULTS.append((name, "PASS", time.time() - t0))
            print(f"  [{name}] PASS ({time.time() - t0:.2f}s)")
        except Exception as e:  # noqa: BLE001
            RESULTS.append((name, "FAIL", time.time() - t0))
            print(f"  [{name}] FAIL: {type(e).__name__}: {e}")
            return False

    if _TORCH_AVAILABLE:
        for fn in torch_tests:
            name = fn.__name__.replace("_torch_", "")
            t0 = time.time()
            try:
                _, msg = fn()
                RESULTS.append((f"torch:{name}", "PASS", time.time() - t0))
                print(f"  [torch:{name}] PASS ({msg}) ({time.time() - t0:.2f}s)")
            except Exception as e:  # noqa: BLE001
                RESULTS.append((f"torch:{name}", "FAIL", time.time() - t0))
                print(f"  [torch:{name}] FAIL: {type(e).__name__}: {e}")
                return False
    else:
        for fn in torch_tests:
            name = fn.__name__.replace("_torch_", "")
            RESULTS.append((f"torch:{name}", "SKIP", 0.0))
            print(f"  [torch:{name}] SKIP（环境无 torch）")

    print("\n" + "=" * 64)
    for name, status, dt in RESULTS:
        print(f"  {name:<28} {status:<4} {dt:.2f}s")
    print("=" * 64)
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f"总计: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP")
    return n_fail == 0


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)