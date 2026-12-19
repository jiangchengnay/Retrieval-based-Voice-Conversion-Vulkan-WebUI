"""f16 参数 AdamW 探针：numpy 现状 vs numba+uint16 视图手写 half 编解码。

背景（docs/11 K-99）：生产参数是 float16（G 560/560、D 55/110，合计 109M 元素），
numpy 的 f16 标量循环无 SIMD（实测 f32→f16 cast 仅 1.5 GB/s vs 纯 f32 10.3 GB/s），
AdamW 0.85 s/步里主要是这块。numba 不支持 float16 数组（NotImplementedError），
但**支持 uint16**——于是把 f16 buffer 当 uint16 视图，在核内手写编解码。

本探针回答三个问题：
  1. numba 能否读写 uint16 视图（是）；
  2. 手写编解码 + 融合更新的吞吐，比 numpy 快多少；
  3. 与 numpy 原实现是否 **逐位一致**（bit-exact）。

用法：
    .venv/Scripts/python.exe -u tools/bench/half_adam_probe.py [total_M]
"""
import os
import sys
import time

import numpy as np

LR, B1, B2, EPS, WD = 1e-4, 0.8, 0.99, 1e-8, 0.01
MDN, VDN = 1.0 - B1 ** 1, 1.0 - B2 ** 1


# ---------------------------------------------------------------- half 编解码
def _np_roundtrip():
    """参考实现：numpy 原生 f16 语义（被测对象）。"""
    n = 1 << 22
    rng = np.random.default_rng(0)
    p = (rng.standard_normal(n, dtype=np.float32) * 0.05).astype(np.float16)
    return p


def build(total_m):
    """构造与生产同规模的一组 f16 参数 + f32 梯度/矩。"""
    rng = np.random.default_rng(12345)
    n = int(total_m * 1_000_000)
    p = (rng.standard_normal(n, dtype=np.float32) * 0.05).astype(np.float16)
    g = (rng.standard_normal(n, dtype=np.float32) * 0.01).astype(np.float32)
    m = np.zeros(n, np.float32)
    v = np.zeros(n, np.float32)
    return p, g, m, v


# ---------------------------------------------------------------- 参考：numpy
def adam_numpy(p, g, m, v):
    """与 runtime/train/train.py::_adam_update_numpy 逐条对齐的 f16 版。"""
    if WD:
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


# ---------------------------------------------------------------- 候选：numba
try:
    from numba import njit, prange  # noqa: PLC0415

    _HAS_NUMBA = True
except Exception:  # noqa: BLE001
    _HAS_NUMBA = False

if _HAS_NUMBA:

    @njit(cache=False, inline='always')
    def _f16_to_f32(h):
        """IEEE754 half → float32（含 subnormal / inf / nan）。"""
        s = np.uint32(h & np.uint16(0x8000)) << np.uint32(16)
        e = (h >> np.uint16(10)) & np.uint16(0x1F)
        m = h & np.uint16(0x03FF)
        if e == np.uint16(0):
            if m == np.uint16(0):
                bits = s
            else:
                # subnormal：左移归一化
                sh = np.uint32(0)
                mm = np.uint32(m)
                while (mm & np.uint32(0x0400)) == np.uint32(0):
                    mm = mm << np.uint32(1)
                    sh = sh + np.uint32(1)
                mant = (mm & np.uint32(0x03FF)) << np.uint32(13)
                expo = np.uint32(113) - sh        # 127 - 15 + 1 - sh
                bits = s | (expo << np.uint32(23)) | mant
        elif e == np.uint16(0x1F):
            bits = s | np.uint32(0x7F800000) | (np.uint32(m) << np.uint32(13))
        else:
            bits = s | ((np.uint32(e) + np.uint32(112)) << np.uint32(23)) \
                | (np.uint32(m) << np.uint32(13))
        return _bits_to_f32(bits)

    @njit(cache=False, inline='always')
    def _bits_to_f32(b):
        """uint32 位模式 → float32（numba 标量 bitcast：走一元素视图）。"""
        tmp = np.empty(1, np.uint32)
        tmp[0] = b
        return tmp.view(np.float32)[0]

    @njit(cache=False, inline='always')
    def _f32_to_bits(x):
        tmp = np.empty(1, np.float32)
        tmp[0] = x
        return tmp.view(np.uint32)[0]

    @njit(cache=False, inline='always')
    def _f32_to_f16(x):
        """float32 → half，round-to-nearest-even（与 numpy 的 f16 cast 逐位一致）。"""
        b = _f32_to_bits(x)
        sign = np.uint16((b >> np.uint32(16)) & np.uint32(0x8000))
        expo = (b >> np.uint32(23)) & np.uint32(0xFF)
        mant = b & np.uint32(0x7FFFFF)
        if expo == np.uint32(255):                      # inf / nan
            h = np.uint16(0x7C00) | np.uint16(mant >> np.uint32(13))
            if mant != np.uint32(0) and h == np.uint16(0x7C00):
                h = np.uint16(0x7E00)                   # 保 nan
            return sign | h
        e = np.int32(expo) - np.int32(127) + np.int32(15)
        if e >= np.int32(31):                           # 溢出 → inf
            return sign | np.uint16(0x7C00)
        if e <= np.int32(0):                            # subnormal / 下溢
            if e < np.int32(-10):
                return sign
            mant2 = mant | np.uint32(0x800000)
            sh = np.uint32(14 - e)
            hh = np.uint32(mant2 >> sh)
            rem = mant2 & ((np.uint32(1) << sh) - np.uint32(1))
            half = np.uint32(1) << (sh - np.uint32(1))
            if rem > half or (rem == half and (hh & np.uint32(1)) != np.uint32(0)):
                hh = hh + np.uint32(1)
            return sign | np.uint16(hh)
        hh = mant >> np.uint32(13)
        rem = mant & np.uint32(0x1FFF)
        if rem > np.uint32(0x1000) or (rem == np.uint32(0x1000)
                                       and (hh & np.uint32(1)) != np.uint32(0)):
            hh = hh + np.uint32(1)
            if hh == np.uint32(0x0400):
                hh = np.uint32(0)
                e = e + np.int32(1)
                if e >= np.int32(31):
                    return sign | np.uint16(0x7C00)
        return sign | np.uint16((e << np.int32(10)) | np.int32(hh))

    @njit(cache=False, parallel=True)
    def _adam_half(p16, g, m, v, lr, b1, b2, mdn, vdn, eps, wd):
        """一次遍历完成：weight decay（f16 舍入）+ m/v 更新（f32）+ 参数更新（f16 舍入）。

        舍入顺序与 numpy 原实现完全相同（两次独立 f16 舍入），故逐位一致。
        """
        n = p16.size
        # 注意：numpy 侧 `1.0 - b1` 是 f64 标量运算后再降到 f32（NEP 50 weak
        # scalar），因此这里也必须在 f64 里算再 cast，否则 f32 内先降精度会差 1 ulp。
        lr32 = np.float32(lr)
        c = np.float32(1.0 - lr * wd)
        om1 = np.float32(1.0 - b1)
        om2 = np.float32(1.0 - b2)
        b1_32 = np.float32(b1)
        b2_32 = np.float32(b2)
        mdn32 = np.float32(mdn)
        vdn32 = np.float32(vdn)
        eps32 = np.float32(eps)
        for i in prange(n):
            pv = _f16_to_f32(p16[i])
            if wd != 0.0:
                pv = _f32_to_f16(pv * c)            # 第一次舍入
                pv = _f16_to_f32(pv)
            gi = g[i]
            mi = m[i] * b1_32 + om1 * gi
            vi = v[i] * b2_32 + om2 * gi * gi
            m[i] = mi
            v[i] = vi
            mh = mi / mdn32
            vh = np.sqrt(vi / vdn32) + eps32
            p16[i] = _f32_to_f16(pv - (mh * lr32) / vh)   # 第二次舍入


def main():
    total_m = float(sys.argv[1]) if len(sys.argv) > 1 else 109.0
    print("总参数 %.1f M（生产 G+D = 109M，f16 部分约 92M）" % total_m, flush=True)

    # ---- 正确性：小规模逐位比对
    p0, g0, m0, v0 = build(2.0)
    pa, ma, va = p0.copy(), m0.copy(), v0.copy()
    adam_numpy(pa, g0, ma, va)
    if _HAS_NUMBA:
        pb = p0.view(np.uint16).copy()
        mb, vb = m0.copy(), v0.copy()
        _adam_half(pb, g0, mb, vb, LR, B1, B2, MDN, VDN, EPS, WD)
        pa_bits = pa.view(np.uint16)
        dp = int(np.count_nonzero(pa_bits != pb))
        dm = int(np.count_nonzero(ma != mb))
        dv = int(np.count_nonzero(va != vb))
        print("\n[正确性 2M 元素] p 位差 %d / m 差 %d / v 差 %d" % (dp, dm, dv), flush=True)
        if dp:
            bad = np.flatnonzero(pa_bits != pb)[:5]
            for i in bad:
                print("   idx %d numpy=%04x numba=%04x" % (i, pa_bits[i], pb[i]))
    else:
        print("numba 不可用，只跑 numpy 基线")

    # ---- 吞吐
    p, g, m, v = build(total_m)
    p32 = p.view(np.uint16)
    reps = 5

    pa, ma, va = p.copy(), m.copy(), v.copy()
    adam_numpy(pa, g, ma, va)
    t = time.perf_counter()
    for _ in range(reps):
        adam_numpy(pa, g, ma, va)
    t_np = (time.perf_counter() - t) / reps
    print("\nnumpy 现状     %.3f s/pass  (%.1f M elem/s)"
          % (t_np, p.size / t_np / 1e6), flush=True)

    if _HAS_NUMBA:
        pb, mb, vb = p32.copy(), m.copy(), v.copy()
        _adam_half(pb, g, mb, vb, LR, B1, B2, MDN, VDN, EPS, WD)
        best = 1e9
        for _ in range(reps):
            t = time.perf_counter()
            _adam_half(pb, g, mb, vb, LR, B1, B2, MDN, VDN, EPS, WD)
            best = min(best, time.perf_counter() - t)
        print("numba half(all) %.3f s/pass  (%.1f M elem/s)  加速 %.2fx"
              % (best, p.size / best / 1e6, t_np / best), flush=True)
        import numba as _nb_mod  # noqa: PLC0415
        print("\n--- numba 限线程（与生产 ADAM_THREADS 对齐，避免核超订）---", flush=True)
        for nth in (2, 4, 6, 8):
            _nb_mod.set_num_threads(nth)
            _adam_half(pb, g, mb, vb, LR, B1, B2, MDN, VDN, EPS, WD)
            b2t = 1e9
            for _ in range(reps):
                t = time.perf_counter()
                _adam_half(pb, g, mb, vb, LR, B1, B2, MDN, VDN, EPS, WD)
                b2t = min(b2t, time.perf_counter() - t)
            print("  threads=%d  %.3f s/pass  (%.1f M elem/s)" % (nth, b2t, p.size / b2t / 1e6), flush=True)

        # 大规模逐位复核（跑 1 次后的终态）
        dp = int(np.count_nonzero(pa.view(np.uint16) != pb))
        dm = int(np.count_nonzero(ma != mb))
        dv = int(np.count_nonzero(va != vb))
        print("[正确性 %.0fM 元素] p 位差 %d / m 差 %d / v 差 %d"
              % (total_m, dp, dm, dv), flush=True)


if __name__ == "__main__":
    main()
