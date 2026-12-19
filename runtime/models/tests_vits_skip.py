# -*- coding: utf-8 -*-
"""runtime/models/tests_vits_skip.py —— VITS 部分合成（skip_head/return_length）自测。

T52 优化验证：实时流式只合成目标段，跳过 ~80% 上下文帧的无效合成量。

验证点：
    1. 数值一致性：全量 infer(seed=42) 的 [1,1,480P] 与 skip_head=S、
       return_length=L 的结果对比，目标段切片全等（max|Δ| < 1e-5）。
       覆盖多组 (S, L)：S=0（无 skip）、S<24（flow_head=0 全量 flow 路径）、
       S 居中、S+_DEC_PAD< P 与 S+L+_DEC_PAD> P（右端截断）等边界。
    2. 数学严格校验：用"固定累加顺序"的 conv（einsum optimize=False）重算
       dec 链，skip 段与全量切片必须逐位一致（max|Δ| == 0）。默认路径仅因
       BLAS/GPU 对不同张量长度的浮点累加顺序不同产生 ~1e-6 尾差（逻辑零差异）。
    3. 性能：P=128, S=100, L=28 场景，skip 版耗时 < 全量版 60%（3 次取均值）。
    4. 默认行为不变：不传 skip_head/return_length 时与现有 infer 完全一致
       （由 tests_vits.py 回归保证；此处再抽样断言一次）。

运行方式：
    py runtime/models/tests_vits_skip.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.models.vits import (  # noqa: E402
    SynthesizerTrn,
    _deweight_norm,
    _DEC_PAD,
)

CKPT = os.path.join(ROOT, "assets", "pretrained_v2", "f0G48k.pth")
UPP = 480

# 默认（BLAS/Vulkan）路径下，不同张量长度的浮点累加顺序尾差上限（实测 ~1e-6）
_EPS = 1e-5


def make_inputs(P: int, seed: int = 1234, phone_dim: int = 768):
    """与 tests_vits.make_inputs 相同的确定性随机输入构造。"""
    rng = np.random.RandomState(seed)
    phone = rng.standard_normal((1, P, phone_dim)).astype(np.float32)
    pitch = rng.randint(0, 256, size=(1, P)).astype(np.int64)
    nsff0 = np.zeros((1, P), dtype=np.float32)
    n_voiced = P // 2
    nsff0[0, :n_voiced] = rng.uniform(100.0, 300.0, size=(n_voiced,)).astype(
        np.float32
    )
    sid = np.array([0], dtype=np.int64)
    return phone, pitch, nsff0, sid


# ---------------------------------------------------------------------------
# 固定累加顺序的 conv1d（einsum optimize=False），用于"数学严格校验"
# ---------------------------------------------------------------------------
def _conv_fixed(x, w, b=None, stride=1, padding=0, dilation=1):
    """与 runtime.nn._conv1d_numpy 相同的滑动窗口卷积，但 einsum 固定顺序。

    einsum optimize=False 使用确定性的累加顺序（不依赖 BLAS 对张量长度的
    分块策略），保证"同数据、同权重、任意长度"逐位一致。
    """
    x = np.asarray(x)
    w = np.asarray(w)
    if isinstance(padding, (tuple, list)):
        pad_l, pad_r = int(padding[0]), int(padding[1])
    else:
        pad_l = pad_r = int(padding)
    B, C, T = x.shape
    O, _, K = w.shape
    K_dil = (K - 1) * dilation + 1
    oL = (T + pad_l + pad_r - K_dil) // stride + 1
    if oL <= 0:
        out = np.zeros((B, O, 0), dtype=x.dtype)
        if b is not None:
            out = out + np.asarray(b, dtype=out.dtype).reshape(1, -1, 1)
        return out
    if dilation == 1:
        w_dil = w
    else:
        w_dil = np.zeros((O, C, K_dil), dtype=w.dtype)
        w_dil[:, :, ::dilation] = w
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad_l, pad_r)))
    win = np.lib.stride_tricks.sliding_window_view(x_pad, K_dil, axis=-1)
    win = win[:, :, ::stride, :]
    out = np.einsum("bctk,ock->bot", win, w_dil, optimize=False)
    if b is not None:
        out = out + np.asarray(b, dtype=out.dtype).reshape(1, -1, 1)
    return out


def _conv_transpose_fixed(x, w, b=None, stride=1, padding=0, output_padding=0,
                          dilation=1):
    """conv_transpose1d 的固定顺序版（einsum optimize=False）。"""
    x = np.asarray(x)
    w = np.asarray(w)
    B, C_in, T = x.shape
    C_out = w.shape[1]
    K = w.shape[2]
    oL = (T - 1) * stride - 2 * padding + dilation * (K - 1) + output_padding + 1
    if oL <= 0:
        return np.zeros((B, C_out, 0), dtype=x.dtype)
    out = np.zeros((B, C_out, oL), dtype=x.dtype)
    for k in range(K):
        pos = np.arange(T) * stride - padding + k * dilation
        valid = (pos >= 0) & (pos < oL)
        if not valid.any():
            continue
        tv = np.nonzero(valid)[0]
        contrib = np.einsum("bct,co->bot", x[:, :, tv], w[:, :, k],
                            optimize=False)
        out[:, :, pos[tv]] += contrib
    if b is not None:
        out = out + np.asarray(b, dtype=out.dtype).reshape(1, -1, 1)
    return out


def _resblock_fixed(rb, x):
    """_ResBlock1.forward 的固定顺序版（convs1/convs2 全部用 _conv_fixed）。"""
    w = rb.w
    k = rb.kernel_size
    dilations = [1, 3, 5]
    for j in range(3):
        d = dilations[j]
        c1 = np.maximum(x * 0.1, x)  # leaky_relu(0.1) 逐点，顺序无关
        c1 = _conv_fixed(
            c1,
            _deweight_norm(w[f"{rb.base}.convs1.{j}.weight_v"],
                           w[f"{rb.base}.convs1.{j}.weight_g"]),
            w[f"{rb.base}.convs1.{j}.bias"],
            dilation=d,
            padding=(k * d - d) // 2,
        )
        c1 = np.maximum(c1 * 0.1, c1)
        c2 = _conv_fixed(
            c1,
            _deweight_norm(w[f"{rb.base}.convs2.{j}.weight_v"],
                           w[f"{rb.base}.convs2.{j}.weight_g"]),
            w[f"{rb.base}.convs2.{j}.bias"],
            padding=(k - 1) // 2,
        )
        x = c2 + x
    return x


# ---------------------------------------------------------------------------
# 1) 数值一致性：skip 目标段与全量切片（默认路径，宽松 <1e-5）
# ---------------------------------------------------------------------------
def test_bitwise_match(syn: SynthesizerTrn):
    print("\n=== 1. 数值一致性：skip 目标段 == 全量切片（max|Δ| < 1e-5） ===")
    cases = [
        (64, 32, 16),   # 任务指定：S 居中
        (64, 0, 16),    # S=0：不 skip，从第 0 帧开始
        (64, 8, 24),    # S<24：flow_head=0（flow 全量路径）
        (64, 48, 16),   # S+L+_DEC_PAD = 80 > P=64：右端截断
        (64, 16, 32),   # S+L = 48 < P：常规
        (64, 63, 1),    # 极端短段
        (32, 8, 12),    # 短窗口
    ]
    worst = 0.0
    for P, S, L in cases:
        phone, pitch, nsff0, sid = make_inputs(P)
        full = syn.infer(phone, pitch, nsff0, sid, seed=42)
        part = syn.infer(phone, pitch, nsff0, sid, seed=42,
                         skip_head=S, return_length=L)
        assert full.shape == (1, 1, UPP * P), full.shape
        assert part.shape == (1, 1, UPP * L), part.shape
        s0 = S * UPP
        seg = full[:, :, s0: s0 + L * UPP]
        d = np.abs(seg - part).max()
        worst = max(worst, float(d))
        msg = f"  P={P:3d} S={S:3d} L={L:3d}  max|Δ|={d:.3e}"
        if d < _EPS:
            print(msg + "  OK")
        else:
            print(msg + "  !! 超出阈值")
    print(f"  最差 max|Δ| = {worst:.3e}（阈值 {_EPS}）")
    assert worst < _EPS, f"存在超出阈值用例: {worst:.3e}"
    print("  全部用例 OK")


# ---------------------------------------------------------------------------
# 2) 数学严格校验：固定累加顺序的 dec 链下，skip 段与全量切片逐位一致
# ---------------------------------------------------------------------------
def _dec_fixed(syn, z, f0, ns, g, seg_offsets=None):
    """GeneratorNSF 链，但所有卷积/转置卷积改用固定顺序（逐位确定）。"""
    from runtime.models.vits import nn as _nn  # noqa: PLC0415

    cfg = syn.dec.cfg
    w = syn.dec.w
    har = syn.dec._sine_gen(f0, ns, seg_offsets=seg_offsets)
    xv = _conv_fixed(z, w["dec.conv_pre.weight"], w["dec.conv_pre.bias"], padding=3)
    if g is not None:
        xv = xv + _conv_fixed(g, w["dec.cond.weight"], w["dec.cond.bias"])
    for i in range(cfg.n_ups):
        xv = _nn.leaky_relu(xv, 0.1)
        wv = _deweight_norm(w[f"dec.ups.{i}.weight_v"], w[f"dec.ups.{i}.weight_g"])
        xv = _conv_transpose_fixed(
            xv, wv, w[f"dec.ups.{i}.bias"],
            stride=cfg.upsample_rates[i],
            padding=(cfg.upsample_kernels[i] - cfg.upsample_rates[i]) // 2,
        )
        xsrc = _conv_fixed(har, w[f"dec.noise_convs.{i}.weight"],
                           w[f"dec.noise_convs.{i}.bias"],
                           stride=cfg.noise_strides[i],
                           padding=cfg.noise_strides[i] // 2)
        xv = xv + xsrc
        xs = None
        for j in range(3):
            rb = syn.dec.resblocks[i * 3 + j]
            rb_x = _resblock_fixed(rb, xv)
            xs = rb_x if xs is None else xs + rb_x
        xv = xs / 3
    xv = _nn.leaky_relu(xv, 0.01)
    xv = _conv_fixed(xv, w["dec.conv_post.weight"], None, padding=3)
    return _nn.tanh(xv)


def test_math_strict(syn: SynthesizerTrn):
    """用固定累加顺序重算：证明部分合成算法在数学上逐位等价于全量切片。

    默认路径的 ~1e-6 尾差仅来自 BLAS/GPU 对"不同张量长度"的累加顺序差异，
    逻辑上无任何差异。此测试直接以固定顺序路径断言 max|Δ| == 0。
    """
    print("\n=== 2. 数学严格校验：固定顺序 conv 下切片逐位一致（==0） ===")
    from runtime.models.vits import nn as _nn  # noqa: PLC0415

    P, S, L = 64, 32, 16
    phone, pitch, nsff0, sid = make_inputs(P)
    nz, ns = syn._make_noise(phone, 42)
    w = syn.weight_dict
    g = _nn.embedding(sid, w["emb_g.weight"])[0].reshape(1, -1, 1)
    x = syn.enc_p.embed(phone, pitch) * (syn.cfg.hidden ** 0.5)
    x = _nn.leaky_relu(x, 0.1)
    xm = _nn.generate_mask(P)
    h = syn.enc_p.encode(x, xm)
    m, logs = syn.enc_p.stats(h)
    m = m * xm
    logs = logs * xm
    z_full = syn.flow.reverse(
        (m + np.exp(logs) * nz * 0.66666) * xm, xm, g)

    # 全量固定顺序 dec
    o_full = _dec_fixed(syn, z_full * xm, nsff0, ns, g)
    # 部分固定顺序 dec（沿用 _infer_partial 的切片与相位/噪声逻辑）
    flow_head = max(S - 24 - _DEC_PAD, 0)
    zs = max(S - _DEC_PAD, 0)
    ze = min(P, S + L + _DEC_PAD)
    z_seg = z_full[:, :, zs:ze]
    xm_seg = xm[:, :, zs:ze]
    rad_acc = syn._phase_offsets(nsff0)
    n_seg = ze - zs
    if zs == 0:
        off = np.zeros((1, n_seg, 1), dtype=np.float32)
        if n_seg > 1:
            off[:, 1:, :] = rad_acc[:, : n_seg - 1, :]
    else:
        off = rad_acc[:, zs - 1: zs - 1 + n_seg, :]
    ns_seg = ns[:, zs * UPP: ze * UPP, :]
    o_part = _dec_fixed(syn, z_seg * xm_seg, nsff0[:, zs:ze], ns_seg, g,
                        seg_offsets=off)
    s0 = (S - zs) * UPP
    seg = o_part[:, :, s0: s0 + L * UPP]
    d = np.abs(o_full[:, :, S * UPP: (S + L) * UPP] - seg).max()
    print(f"  固定顺序 dec：全量切片 vs skip 段 max|Δ| = {d:.3e}")
    assert d == 0.0, "固定顺序下仍不一致（存在真实逻辑差异）"
    print("  OK（数学逐位一致）")


# ---------------------------------------------------------------------------
# 3) 性能：skip 版耗时 < 全量版 60%（3 次取均值）
# ---------------------------------------------------------------------------
def test_perf(syn: SynthesizerTrn):
    print("\n=== 3. 性能：P=128, S=100, L=28（3 次取均值，< 全量 60%） ===")
    P, S, L = 128, 100, 28
    phone, pitch, nsff0, sid = make_inputs(P)
    # 预热（分配/常量缓存/Vulkan 初始化）
    syn.infer(phone, pitch, nsff0, sid, seed=1)
    syn.infer(phone, pitch, nsff0, sid, seed=1, skip_head=S, return_length=L)

    def bench(fn, n=3):
        ts = []
        for _ in range(n):
            t0 = time.time()
            fn()
            ts.append(time.time() - t0)
        return np.mean(ts)

    t_full = bench(lambda: syn.infer(phone, pitch, nsff0, sid, seed=1))
    t_part = bench(lambda: syn.infer(phone, pitch, nsff0, sid, seed=1,
                                     skip_head=S, return_length=L))
    ratio = t_part / t_full
    print(f"  全量 infer: {t_full:.3f}s")
    print(f"  skip  infer: {t_part:.3f}s")
    print(f"  skip/全量 = {ratio:.1%}")
    assert ratio < 0.60, (
        f"性能不达标: skip/全量 = {ratio:.1%}（要求 < 60%）"
    )
    print("  OK（< 60%）")


# ---------------------------------------------------------------------------
# 4) 默认行为不变
# ---------------------------------------------------------------------------
def test_default_unchanged(syn: SynthesizerTrn):
    print("\n=== 4. 默认行为不变 ===")
    phone, pitch, nsff0, sid = make_inputs(64)
    o1 = syn.infer(phone, pitch, nsff0, sid, seed=42)
    o2 = syn.infer(phone, pitch, nsff0, sid, seed=42, skip_head=None,
                   return_length=None)
    d = np.abs(o1 - o2).max()
    print(f"  默认路径 vs 显式 None: max|Δ|={d:.3e}")
    assert d == 0.0
    try:
        syn.infer(phone, pitch, nsff0, sid, seed=42, skip_head=60,
                  return_length=10)
        raise AssertionError("越界 head 未报错")
    except ValueError:
        print("  越界参数报错 OK")


def main():
    print(f"checkpoint: {CKPT}")
    t0 = time.time()
    syn = SynthesizerTrn(CKPT)
    print(f"加载耗时 {time.time() - t0:.2f}s，cfg={syn.cfg}")
    test_bitwise_match(syn)
    test_math_strict(syn)
    test_default_unchanged(syn)
    test_perf(syn)
    print("\n全部 skip 自测通过 OK")


if __name__ == "__main__":
    main()