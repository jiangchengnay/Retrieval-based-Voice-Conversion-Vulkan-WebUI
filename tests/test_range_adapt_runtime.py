# -*- coding: utf-8 -*-
"""range_adapt_runtime 自测：零位移不变、+3 半音比值正确、unvoiced 不变、限幅模式拉回。"""
from __future__ import annotations

import os
import sys

import numpy as np

# 允许直接运行：python tests/test_range_adapt_runtime.py
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.range_adapt_runtime import adapt_f0, parse_range_adapt_json


def _assert_close(name, got, expect, atol=1e-5, rtol=1e-5):
    got = np.asarray(got, dtype=np.float64)
    expect = np.asarray(expect, dtype=np.float64)
    if not np.allclose(got, expect, atol=atol, rtol=rtol):
        diff = np.max(np.abs(got - expect)) if got.size else 0.0
        raise AssertionError(f"{name}: max_abs_diff={diff} got={got} expect={expect}")


def test_zero_shift_unchanged():
    f0 = np.array([0.0, 100.0, 220.0, 0.0, 440.0], dtype=np.float32)
    out = adapt_f0(f0, semitone_shift=0.0, mode="off")
    _assert_close("zero_shift", out, f0)
    assert out.dtype == np.float32


def test_plus3_semitone_ratio():
    f0 = np.array([0.0, 100.0, 200.0, 400.0], dtype=np.float32)
    out = adapt_f0(f0, semitone_shift=3.0, mode="shift")
    ratio = 2.0 ** (3.0 / 12.0)
    expect = np.array([0.0, 100.0 * ratio, 200.0 * ratio, 400.0 * ratio], dtype=np.float32)
    _assert_close("plus3_ratio", out, expect)
    # 比值正确（仅有声帧）
    voiced = f0 > 0
    got_ratio = out[voiced] / f0[voiced]
    _assert_close("plus3_ratio_direct", got_ratio, np.full(voiced.sum(), ratio, dtype=np.float32))


def test_unvoiced_unchanged():
    f0 = np.array([0.0, 0.0, 220.0, 0.0, -1.0, np.nan, np.inf, 330.0], dtype=np.float32)
    out = adapt_f0(f0, semitone_shift=7.0, mode="median_align", target_median_hz=220.0)
    # 所有无声帧（<=0/非有限）必须保持 0
    bad = (~np.isfinite(f0)) | (f0 <= 0)
    assert np.all(out[bad] == 0.0), f"unvoiced not zero: {out[bad]}"
    # 有声帧仍为正
    good = np.isfinite(f0) & (f0 > 0)
    assert np.all(out[good] > 0), f"voiced became non-positive: {out[good]}"


def test_median_align_mode():
    # 中位数 200 -> 对齐到 300
    f0 = np.array([0.0, 100.0, 200.0, 400.0, 0.0], dtype=np.float32)
    out = adapt_f0(f0, mode="median_align", target_median_hz=300.0)
    voiced_out = out[out > 0]
    med = float(np.median(voiced_out))
    _assert_close("median_align", med, 300.0, atol=1e-3, rtol=1e-4)
    # 无声帧不变
    assert np.all(out[f0 <= 0] == 0.0)


def test_clamp_range_mode():
    f0 = np.array([0.0, 80.0, 200.0, 500.0, 0.0], dtype=np.float32)
    out = adapt_f0(f0, mode="clamp_range", target_min_hz=100.0, target_max_hz=400.0)
    voiced_out = out[out > 0]
    assert float(voiced_out.min()) >= 100.0 - 1e-4
    assert float(voiced_out.max()) <= 400.0 + 1e-4
    # 中间值不变
    _assert_close("clamp_mid", out[2], 200.0)
    # 无声帧不变
    assert np.all(out[[0, 4]] == 0.0)
    # 超出范围被拉回
    _assert_close("clamp_low", out[1], 100.0, atol=1e-3)
    _assert_close("clamp_high", out[3], 400.0, atol=1e-3)


def test_clamp_range_log2_domain():
    # 仅上限：超高音被拉回
    f0 = np.array([440.0, 880.0], dtype=np.float32)
    out = adapt_f0(f0, mode="clamp_range", target_max_hz=660.0)
    _assert_close("clamp_log2_low", out[0], 440.0)
    _assert_close("clamp_log2_high", out[1], 660.0, atol=1e-3)


def test_smooth_alpha_reduces_jump():
    # 模拟实时分段：段1中位数300，段2中位数400，目标220（同向偏高，段间跳变）。
    # 无平滑时段2立即全量校正；有平滑+状态续接时段间过渡更平稳。
    seg1 = np.array([280.0, 300.0, 320.0, 0.0], dtype=np.float32)
    seg2 = np.array([380.0, 400.0, 420.0, 0.0], dtype=np.float32)
    # 无平滑
    no1 = adapt_f0(seg1, mode="median_align", target_median_hz=220.0)
    no2 = adapt_f0(seg2, mode="median_align", target_median_hz=220.0)
    # 有平滑（跨段携带状态）
    sm1, st = adapt_f0(seg1, mode="median_align", target_median_hz=220.0, smooth_alpha=0.3, return_state=True)
    sm2, st2 = adapt_f0(seg2, mode="median_align", target_median_hz=220.0, smooth_alpha=0.3, prev_state=st, return_state=True)
    # 输出仍在合理范围
    for arr in (sm1, sm2):
        voiced = arr[arr > 0]
        assert np.all(voiced > 100.0) and np.all(voiced < 500.0)
        assert arr.shape == seg1.shape
    # 无声帧保持0
    assert sm1[3] == 0.0 and sm2[3] == 0.0
    # 段边界跳变更小：比较段1末有声帧->段2首有声帧的差
    jump_no = abs(float(no2[0]) - float(no1[2]))
    jump_sm = abs(float(sm2[0]) - float(sm1[2]))
    assert jump_sm < jump_no, (jump_sm, jump_no)
    # 状态可用于流式续接
    assert isinstance(st, dict) and "shift_log2" in st
    assert isinstance(st2, dict) and "shift_log2" in st2


def test_smooth_default_none_unchanged():
    f0 = np.array([0.0, 100.0, 200.0, 400.0, 0.0], dtype=np.float32)
    base = adapt_f0(f0, mode="clamp_range", target_min_hz=120.0, target_max_hz=300.0)
    out_none = adapt_f0(f0, mode="clamp_range", target_min_hz=120.0, target_max_hz=300.0, smooth_alpha=None)
    out_state = adapt_f0(f0, mode="clamp_range", target_min_hz=120.0, target_max_hz=300.0, return_state=False)
    assert np.allclose(base, out_none)
    assert np.allclose(base, out_state)
    # mode=off 时 smooth_alpha 不应改变行为
    f1 = np.array([0.0, 220.0, 0.0], dtype=np.float32)
    assert np.allclose(adapt_f0(f1, mode="off", smooth_alpha=0.3), f1)


def test_parse_range_adapt_json():
    assert parse_range_adapt_json(None) is None
    assert parse_range_adapt_json("") is None
    assert parse_range_adapt_json("  ") is None
    obj = parse_range_adapt_json('{"mode":"median_align","target_median_hz":220}')
    assert obj == {"mode": "median_align", "target_median_hz": 220}
    try:
        parse_range_adapt_json("{bad")
        raise AssertionError("expected ValueError for invalid json")
    except ValueError as e:
        assert "Invalid --range-adapt JSON" in str(e)
    try:
        parse_range_adapt_json("[1,2]")
        raise AssertionError("expected ValueError for non-dict json")
    except ValueError as e:
        assert "JSON object" in str(e)


def main():
    tests = [
        test_zero_shift_unchanged,
        test_plus3_semitone_ratio,
        test_unvoiced_unchanged,
        test_median_align_mode,
        test_clamp_range_mode,
        test_clamp_range_log2_domain,
        test_smooth_alpha_reduces_jump,
        test_smooth_default_none_unchanged,
        test_parse_range_adapt_json,
    ]
    ok = 0
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
        ok += 1
    print(f"ALL PASS {ok}/{len(tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
