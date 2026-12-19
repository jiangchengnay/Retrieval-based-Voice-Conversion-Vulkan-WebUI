# -*- coding: utf-8 -*-
"""runtime.backend / runtime.vulkan_ops / runtime._vulkan 集成测试。

覆盖：
    1. 后端一致性：matmul/add/mul/relu 与 numpy 结果一致（无 dll 或强制
       RVC_BACKEND=numpy 时同样成立）；
    2. 小张量阈值路径（<1024 元素直接 numpy，应与 numpy 精确一致）；
    3. Vulkan 直接路径（dll 存在时）：256×256 matmul 相对误差 <1e-5、
       add/mul/relu 零误差、get_backend()=="vulkan"、device_info 含实际 GPU 名；
    4. 性能 sanity：256³ matmul 耗时打印（GPU vs numpy，不设阈值）；
    5. 错误路径：非浮点数组抛 TypeError，float64 自动降级为 float32。

用法：
    python runtime/tests_backend.py
    python -m runtime.tests_backend
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runtime import _vulkan  # noqa: E402
from runtime import backend  # noqa: E402
from runtime import vulkan_ops  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []  # (name, PASS/FAIL/SKIP, detail)
_FORCED_NUMPY = os.environ.get("RVC_BACKEND", "").strip().lower() == "numpy"
_EXPECT_VULKAN = _vulkan.has_dll and not _FORCED_NUMPY


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    """相对误差 ‖a-b‖/‖b‖（b 全零时退化为绝对误差）。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = max(np.linalg.norm(b), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def _check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def _check_error(name: str, fn, exc_type=TypeError, detail: str = "") -> bool:
    """断言调用 fn 抛出 exc_type。"""
    try:
        fn()
    except exc_type:
        RESULTS.append((name, "PASS", detail))
        print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))
        return True
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, "FAIL", f"抛出了 {type(exc).__name__} 而非 {exc_type.__name__}"))
        print(f"  [FAIL] {name}  (抛出了 {type(exc).__name__} 而非 {exc_type.__name__})")
        return False
    else:
        RESULTS.append((name, "FAIL", f"未抛出 {exc_type.__name__}"))
        print(f"  [FAIL] {name}  (未抛出 {exc_type.__name__})")
        return False


def _rng():
    return np.random.default_rng(20240331)


# --------------------------------------------------------------------------
# 1. 后端一致性（任何 backend 下都应与 numpy 一致）
# --------------------------------------------------------------------------
def test_ops_parity() -> bool:
    """backend.matmul/add/mul/relu 与 numpy 结果一致 + relu 不修改输入。"""
    ok = True
    rng = _rng()
    M, K, N = 17, 23, 33  # 非对齐尺寸（触发引擎 pad 路径）
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)

    c = backend.matmul(a, b)
    ok &= _check(
        "backend.matmul vs numpy (17x23x33)",
        c.shape == (M, N) and rel_err(c, a @ b) < 1e-4,
        f"rel_err={rel_err(c, a @ b):.3e}",
    )

    u = rng.standard_normal(12345).astype(np.float32)
    v = rng.standard_normal(12345).astype(np.float32)
    ok &= _check(
        "backend.add vs numpy", rel_err(backend.add(u, v), u + v) < 1e-6,
        f"rel_err={rel_err(backend.add(u, v), u + v):.3e}",
    )
    ok &= _check(
        "backend.mul vs numpy", rel_err(backend.mul(u, v), u * v) < 1e-6,
        f"rel_err={rel_err(backend.mul(u, v), u * v):.3e}",
    )

    r = backend.relu(u)
    e_relu = rel_err(r, np.maximum(u, 0.0))
    ok &= _check(
        "backend.relu vs numpy", e_relu < 1e-7,
        f"rel_err={e_relu:.2e}",
    )
    # relu in-place 副本语义：引擎内原地改的是上传副本，调用方数组不得被修改
    u_copy = u.copy()
    backend.relu(u_copy)
    ok &= _check("backend.relu 输入数组保持不变", np.array_equal(u_copy, u))
    return ok


# --------------------------------------------------------------------------
# 2. 小张量阈值路径
# --------------------------------------------------------------------------
def test_small_tensor_path() -> bool:
    """总元素 <1024 时直接 numpy，结果应与 numpy 精确一致。"""
    ok = True
    rng = _rng()
    a = rng.standard_normal((16, 16)).astype(np.float32)  # 输入总元素 512 < 1024
    b = rng.standard_normal((16, 16)).astype(np.float32)
    c = vulkan_ops.matmul(a, b) if _vulkan.has_dll else backend.matmul(a, b)
    ok &= _check(
        "小张量 matmul 精确一致(16x16)",
        np.array_equal(c, (a @ b).astype(np.float32)),
    )
    u = rng.standard_normal(500).astype(np.float32)
    v = rng.standard_normal(500).astype(np.float32)
    if _vulkan.has_dll:
        ok &= _check(
            "小张量 add 精确一致",
            np.array_equal(vulkan_ops.add(u, v), (u + v).astype(np.float32)),
        )
        ok &= _check(
            "小张量 relu 精确一致",
            np.array_equal(vulkan_ops.relu_inplace(u), np.maximum(u, 0.0).astype(np.float32)),
        )
    return ok


# --------------------------------------------------------------------------
# 3. Vulkan 直接路径（dll 存在时）
# --------------------------------------------------------------------------
def test_vulkan_direct() -> bool:
    """256×256 matmul 相对误差 <1e-5；add/mul/relu 零误差。"""
    ok = True
    if not _vulkan.has_dll:
        RESULTS.append(("vulkan 直接路径", "SKIP", "无 rvc_core.dll"))
        print("  [SKIP] vulkan 直接路径（无 rvc_core.dll）")
        return True

    rng = _rng()
    M = N = K = 256
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)
    want = (a @ b).astype(np.float32)

    t0 = time.perf_counter()
    c = vulkan_ops.matmul(a, b)
    dt = time.perf_counter() - t0
    e = rel_err(c, want)
    ok &= _check(
        "vulkan matmul 256x256 rel_err<1e-5",
        c.shape == (M, N) and e < 1e-5,
        f"rel_err={e:.3e} ({dt*1e3:.2f}ms)",
    )

    u = rng.standard_normal(65536).astype(np.float32)
    v = rng.standard_normal(65536).astype(np.float32)
    ok &= _check(
        "vulkan add 零误差", np.array_equal(vulkan_ops.add(u, v), (u + v).astype(np.float32)),
    )
    ok &= _check(
        "vulkan mul 零误差", np.array_equal(vulkan_ops.mul(u, v), (u * v).astype(np.float32)),
    )
    ok &= _check(
        "vulkan relu 零误差",
        np.array_equal(vulkan_ops.relu_inplace(u), np.maximum(u, 0.0).astype(np.float32)),
    )
    return ok


# --------------------------------------------------------------------------
# 4. backend 探测与 device_info
# --------------------------------------------------------------------------
def test_backend_probe() -> bool:
    """get_backend() 与 device_info() 输出符合预期。"""
    ok = True
    got = backend.get_backend()
    want = "vulkan" if _EXPECT_VULKAN else "numpy"
    ok &= _check(
        f"get_backend() == {want!r}",
        got == want,
        f"got={got!r} (dll={_vulkan.has_dll}, RVC_BACKEND={os.environ.get('RVC_BACKEND', '')!r})",
    )

    info = backend.device_info()
    ok &= _check(
        "device_info 格式",
        info == "numpy (CPU)" or info.startswith("vulkan: "),
        f"info={info!r}",
    )
    if got == "vulkan":
        name = info.split(":", 1)[1].strip()
        ok &= _check(
            "device_info 含实际 GPU 名",
            bool(name) and name != "unknown device",
            f"device={name!r}",
        )
    return ok


# --------------------------------------------------------------------------
# 5. 性能 sanity（256³ matmul，GPU vs numpy）
# --------------------------------------------------------------------------
def test_perf() -> bool:
    """256×256×256 matmul 计时打印（含上传/下载），不设阈值。"""
    rng = _rng()
    M = N = K = 256
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)
    flops = 2 * M * K * N

    t0 = time.perf_counter()
    c = np.asarray(a) @ np.asarray(b)
    numpy_ms = (time.perf_counter() - t0) * 1e3

    line = f"numpy: {numpy_ms:8.2f} ms ({flops / max(numpy_ms, 1e-9) / 1e6:.1f} GFLOP/s)"
    if _vulkan.has_dll:
        t0 = time.perf_counter()
        cg = vulkan_ops.matmul(a, b)
        gpu_ms = (time.perf_counter() - t0) * 1e3
        line += (
            f" | vulkan: {gpu_ms:8.2f} ms "
            f"({flops / max(gpu_ms, 1e-9) / 1e6:.1f} GFLOP/s, incl upload/download)"
        )
        line += f" | rel_err={rel_err(cg, c):.2e}"
    print(f"  [perf] 256^3 matmul: {line}")
    RESULTS.append(("perf 256^3 matmul (sanity)", "PASS", line))
    return True


# --------------------------------------------------------------------------
# 6. 错误路径
# --------------------------------------------------------------------------
def test_errors() -> bool:
    """Vulkan 层：非浮点数组抛 TypeError；float64 自动降级为 float32。"""
    ok = True
    if not _vulkan.has_dll:
        RESULTS.append(("错误路径 (vulkan_ops)", "SKIP", "无 rvc_core.dll"))
        print("  [SKIP] 错误路径（无 rvc_core.dll）")
        return True

    bad_dtypes = [np.int32, np.int64, np.complex64, np.bool_]
    for dt in bad_dtypes:
        x = np.ones((8, 8), dtype=dt)
        ok &= _check_error(
            f"非浮点 {np.dtype(dt).name} 抛 TypeError",
            lambda x=x: vulkan_ops.matmul(x, x),
            detail=f"dtype={np.dtype(dt).name}",
        )

    # float64 自动降级（约定：输入输出均 float32，调用方负责 dtype 语义）
    rng = _rng()
    a = rng.standard_normal((128, 128))
    b = rng.standard_normal((128, 128))
    out = vulkan_ops.matmul(a, b)
    ok &= _check(
        "float64 输入自动降 f32（dtype 检查）",
        out.dtype == np.float32,
        f"out.dtype={out.dtype}",
    )
    ok &= _check(
        "float64 输入数值一致性",
        rel_err(out, (a @ b).astype(np.float32)) < 1e-4,
        f"rel_err={rel_err(out, (a @ b).astype(np.float32)):.3e}",
    )
    # 维度不匹配
    ok &= _check_error(
        "matmul 维度不匹配抛 ValueError",
        lambda: vulkan_ops.matmul(np.ones((3, 4), np.float32), np.ones((5, 8), np.float32)),
        ValueError,
    )
    return ok


# --------------------------------------------------------------------------
# 7. 新算子（T28-T30）：conv1d / layer_norm / softmax / rmsnorm
# --------------------------------------------------------------------------
def test_new_ops_gpu() -> bool:
    """GPU 路径（≥1024 元素）vs numpy；大小张量阈值；大数值 softmax 稳定性。"""
    ok = True
    if not _vulkan.has_dll:
        RESULTS.append(("新算子 GPU 对照", "SKIP", "无 rvc_core.dll"))
        print("  [SKIP] 新算子 GPU 对照（无 rvc_core.dll）")
        return True

    from runtime import nn as _nn  # noqa: PLC0415
    rng = _rng()

    # ── conv1d: K=3 s=1 p=1 有 bias（x.size=1024 走 GPU）──
    B, C, L, Co, K, s, pl, pr, d = 2, 8, 64, 12, 3, 1, 1, 1, 1
    x = rng.standard_normal((B, C, L)).astype(np.float32)
    w = rng.standard_normal((Co, C, K)).astype(np.float32)
    b = rng.standard_normal(Co).astype(np.float32)
    want = _nn._conv1d_numpy(x, w, b, s, (pl, pr), d)
    got = vulkan_ops.conv1d(x, w, b, stride=s, padding=(pl, pr), dilation=d)
    ok &= _check(
        "vulkan conv1d K=3 s=1 p=1 (bias)",
        got.shape == want.shape and rel_err(got, want) < 1e-4,
        f"shape={got.shape} rel_err={rel_err(got, want):.3e}",
    )
    # 无 bias（b=None -> 引擎 b=0 路径）
    want = _nn._conv1d_numpy(x, w, None, s, (pl, pr), d)
    got = vulkan_ops.conv1d(x, w, None, stride=s, padding=(pl, pr), dilation=d)
    ok &= _check(
        "vulkan conv1d 无 bias (b=None)",
        rel_err(got, want) < 1e-4,
        f"rel_err={rel_err(got, want):.3e}",
    )

    # ── conv1d: K=5 dil=2 pad=(2,2)（x.size=1024 走 GPU）──
    B, C, L, Co, K, s, pl, pr, d = 4, 4, 64, 6, 5, 1, 2, 2, 2
    x = rng.standard_normal((B, C, L)).astype(np.float32)
    w = rng.standard_normal((Co, C, K)).astype(np.float32)
    want = _nn._conv1d_numpy(x, w, None, s, (pl, pr), d)
    got = vulkan_ops.conv1d(x, w, None, stride=s, padding=(pl, pr), dilation=d)
    ok &= _check(
        "vulkan conv1d K=5 dil=2 pad=(2,2)",
        got.shape == want.shape and rel_err(got, want) < 1e-4,
        f"shape={got.shape} rel_err={rel_err(got, want):.3e}",
    )

    # ── layer_norm: 256x512 GPU + 多维 [B,T,C] 形状 ──
    rows, cols, eps = 256, 512, 1e-5
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    g = rng.standard_normal(cols).astype(np.float32)
    bt = rng.standard_normal(cols).astype(np.float32)
    got = vulkan_ops.layer_norm(x, g, bt, eps)
    mean, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    want = ((x - mean) / np.sqrt(var + eps) * g + bt).astype(np.float32)
    ok &= _check(
        "vulkan layer_norm 256x512",
        got.shape == x.shape and rel_err(got, want) < 1e-4,
        f"rel_err={rel_err(got, want):.3e}",
    )
    x3 = rng.standard_normal((4, 16, 32)).astype(np.float32)  # [B,T,C]
    g3 = rng.standard_normal(32).astype(np.float32)
    bt3 = rng.standard_normal(32).astype(np.float32)
    got3 = vulkan_ops.layer_norm(x3, g3, bt3, eps)
    mean3, var3 = x3.mean(-1, keepdims=True), x3.var(-1, keepdims=True)
    want3 = ((x3 - mean3) / np.sqrt(var3 + eps) * g3 + bt3).astype(np.float32)
    ok &= _check(
        "vulkan layer_norm [B,T,C] reshape",
        got3.shape == x3.shape and rel_err(got3, want3) < 1e-4,
        f"rel_err={rel_err(got3, want3):.3e}",
    )

    # ── softmax: 128x1024 GPU + 大数值 1000 稳定性 ──
    x = rng.standard_normal((128, 1024)).astype(np.float32)
    got = vulkan_ops.softmax(x)
    e = np.exp(x - x.max(-1, keepdims=True))
    want = (e / e.sum(-1, keepdims=True)).astype(np.float32)
    ok &= _check(
        "vulkan softmax 128x1024",
        got.shape == x.shape and rel_err(got, want) < 1e-4,
        f"rel_err={rel_err(got, want):.3e}",
    )
    big = rng.standard_normal((8, 4096)).astype(np.float32) + 1000.0
    gb = vulkan_ops.softmax(big)
    eb = np.exp(big - big.max(-1, keepdims=True))
    wb = (eb / eb.sum(-1, keepdims=True)).astype(np.float32)
    ok &= _check(
        "vulkan softmax 大数值 1000 稳定",
        np.isfinite(gb).all() and rel_err(gb, wb) < 1e-4,
        f"rel_err={rel_err(gb, wb):.3e} finite={np.isfinite(gb).all()}",
    )

    # ── rmsnorm: 256x512 GPU ──
    x = rng.standard_normal((256, 512)).astype(np.float32)
    g = rng.standard_normal(512).astype(np.float32)
    got = vulkan_ops.rmsnorm(x, g, eps)
    ms = (x * x).mean(-1, keepdims=True)
    want = (x / np.sqrt(ms + eps) * g).astype(np.float32)
    ok &= _check(
        "vulkan rmsnorm 256x512",
        got.shape == x.shape and rel_err(got, want) < 1e-4,
        f"rel_err={rel_err(got, want):.3e}",
    )

    # ── 小张量阈值（<1024）路径：与 numpy 精确一致 ──
    xs = rng.standard_normal((2, 3, 11)).astype(np.float32)  # 66 元素
    ws = rng.standard_normal((4, 3, 3)).astype(np.float32)
    bs = rng.standard_normal(4).astype(np.float32)
    ok &= _check(
        "小张量 conv1d 精确一致",
        np.array_equal(vulkan_ops.conv1d(xs, ws, bs, stride=1, padding=1), _nn._conv1d_numpy(xs, ws, bs, 1, 1, 1)),
    )
    xl = rng.standard_normal((8, 16)).astype(np.float32)  # 128 元素
    gl = rng.standard_normal(16).astype(np.float32)
    bl = rng.standard_normal(16).astype(np.float32)
    ml, vl = xl.mean(-1, keepdims=True), xl.var(-1, keepdims=True)
    ok &= _check(
        "小张量 layer_norm 精确一致",
        np.array_equal(vulkan_ops.layer_norm(xl, gl, bl, 1e-5), ((xl - ml) / np.sqrt(vl + 1e-5) * gl + bl).astype(np.float32)),
    )
    xsm = rng.standard_normal((8, 32)).astype(np.float32)  # 256 元素
    em = np.exp(xsm - xsm.max(-1, keepdims=True))
    ok &= _check(
        "小张量 softmax 精确一致",
        np.array_equal(vulkan_ops.softmax(xsm), (em / em.sum(-1, keepdims=True)).astype(np.float32)),
    )
    return ok


# --------------------------------------------------------------------------
# 8. 新算子性能 sanity（GPU vs numpy，不设阈值）
# --------------------------------------------------------------------------
def test_new_ops_perf() -> bool:
    """512 行 layernorm / 大 conv1d 计时打印（含上传/下载）。"""
    rng = _rng()
    line = ""
    if _vulkan.has_dll:
        rows, cols = 512, 2048
        x = rng.standard_normal((rows, cols)).astype(np.float32)
        g = rng.standard_normal(cols).astype(np.float32)
        bt = rng.standard_normal(cols).astype(np.float32)

        t0 = time.perf_counter()
        vulkan_ops.layer_norm(x, g, bt, 1e-5)
        gpu_ms = (time.perf_counter() - t0) * 1e3
        mb = 8 * rows * cols
        line += f"vulkan layernorm 512x2048: {gpu_ms:7.2f} ms ({mb / max(gpu_ms, 1e-9) / 1e3:.1f} MB/s, incl upload/download)"

        B, C, L, Co, K = 2, 16, 512, 32, 3
        xc = rng.standard_normal((B, C, L)).astype(np.float32)
        wc = rng.standard_normal((Co, C, K)).astype(np.float32)
        t0 = time.perf_counter()
        vulkan_ops.conv1d(xc, wc, None, stride=1, padding=1)
        c_ms = (time.perf_counter() - t0) * 1e3
        line += f" | vulkan conv1d B2xC16xL512 K3: {c_ms:7.2f} ms"

        t0 = time.perf_counter()
        try:
            vulkan_ops.softmax(rng.standard_normal((256, 4096)).astype(np.float32))
            s_ms = (time.perf_counter() - t0) * 1e3
            line += f" | vulkan softmax 256x4096: {s_ms:7.2f} ms"
        except Exception:  # noqa: BLE001
            pass
    numpy_ms = None
    if _vulkan.has_dll:
        rows, cols = 512, 2048
        x = rng.standard_normal((rows, cols)).astype(np.float32)
        g = rng.standard_normal(cols).astype(np.float32)
        bt = rng.standard_normal(cols).astype(np.float32)
        t0 = time.perf_counter()
        m = x.mean(-1, keepdims=True)
        v = x.var(-1, keepdims=True)
        _ = ((x - m) / np.sqrt(v + 1e-5) * g + bt).astype(np.float32)
        numpy_ms = (time.perf_counter() - t0) * 1e3
        line += f" | numpy layernorm 512x2048: {numpy_ms:7.2f} ms"
    print(f"  [perf] 新算子: {line}")
    RESULTS.append(("perf 新算子 (sanity)", "PASS", line))
    return True


# --------------------------------------------------------------------------
# 9. P1 新算子（T31）：conv_transpose1d / conv2d / embedding / add·mul_inplace
# --------------------------------------------------------------------------
def test_new_ops_p1_gpu() -> bool:
    """GPU 路径 vs numpy（<1e-4）；小张量精确一致；常驻 buffer 复用；回退路径。"""
    ok = True
    if not _vulkan.has_dll:
        RESULTS.append(("P1 新算子 GPU 对照", "SKIP", "无 rvc_core.dll"))
        print("  [SKIP] P1 新算子 GPU 对照（无 rvc_core.dll）")
        return True
    from runtime import nn as _nn  # noqa: PLC0415
    rng = _rng()

    # ── conv_transpose1d：vits dec 形状 K=4 s=2 p=1 op=1（x.size=3072≥1024 走 GPU）──
    B, Cin, L, Cout, K = 1, 192, 16, 384, 4
    x = rng.standard_normal((B, Cin, L)).astype(np.float32)
    w = rng.standard_normal((Cin, Cout, K)).astype(np.float32)
    b = rng.standard_normal(Cout).astype(np.float32)
    want = _nn._conv_transpose1d_numpy(x, w, b, 2, 1, 1, 1)
    got = vulkan_ops.conv_transpose1d(x, w, b, stride=2, padding=1, output_padding=1)
    ok &= _check(
        "vulkan conv_transpose1d K=4 s=2 p=1 op=1 (vits dec)",
        got.shape == want.shape and rel_err(got, want) < 1e-4,
        f"shape={got.shape} rel_err={rel_err(got, want):.3e}",
    )
    # 无 bias（b=None -> b=0 路径）
    want = _nn._conv_transpose1d_numpy(x, w, None, 2, 1, 1, 1)
    got = vulkan_ops.conv_transpose1d(x, w, None, stride=2, padding=1, output_padding=1)
    ok &= _check(
        "vulkan conv_transpose1d 无 bias",
        rel_err(got, want) < 1e-4,
        f"rel_err={rel_err(got, want):.3e}",
    )
    # 大核 + dilation：K=16 dil=2 s=4 p=3
    B, Cin, L, Cout, K = 1, 8, 12, 8, 16
    x = rng.standard_normal((B, Cin, L)).astype(np.float32)
    w = rng.standard_normal((Cin, Cout, K)).astype(np.float32)
    want = _nn._conv_transpose1d_numpy(x, w, None, 4, 3, 0, 2)
    got = vulkan_ops.conv_transpose1d(x, w, None, stride=4, padding=3, dilation=2)
    ok &= _check(
        "vulkan conv_transpose1d K=16 dil=2 s=4",
        got.shape == want.shape and rel_err(got, want) < 1e-4,
        f"shape={got.shape} rel_err={rel_err(got, want):.3e}",
    )
    # 常驻权重 buffer 复用（vits dec 权重常驻收益最大）
    if _vulkan.has_dll:
        ctx = vulkan_ops.get_context()
        pb_w = ctx.persistent_upload(w)
        pb_b = ctx.persistent_upload(np.zeros(Cout, dtype=np.float32))
        try:
            got2 = vulkan_ops.conv_transpose1d(
                x, w, None, stride=4, padding=3, dilation=2, buf_w=pb_w
            )
            got3 = vulkan_ops.conv_transpose1d(
                x, w, np.zeros(Cout, dtype=np.float32), stride=4, padding=3,
                dilation=2, buf_w=pb_w, buf_b=pb_b
            )
            ok &= _check(
                "vulkan conv_transpose1d 常驻 buf_w 复用",
                rel_err(got2, want) < 1e-4 and rel_err(got3, want) < 1e-4,
                f"rel_err={rel_err(got2, want):.3e}/{rel_err(got3, want):.3e}",
            )
        finally:
            pb_w.free()
            pb_b.free()
    # 小张量精确一致
    xs = rng.standard_normal((2, 3, 11)).astype(np.float32)
    ws = rng.standard_normal((3, 4, 3)).astype(np.float32)
    bs = rng.standard_normal(4).astype(np.float32)
    ok &= _check(
        "小张量 conv_transpose1d 精确一致",
        np.array_equal(
            vulkan_ops.conv_transpose1d(xs, ws, bs, stride=2, padding=1),
            _nn._conv_transpose1d_numpy(xs, ws, bs, 2, 1, 0, 1),
        ),
    )

    # ── conv2d：K=3 s=(2,1) p=1（x.size=432<1024 走 numpy 精确路径；再放大走 GPU）──
    B, C, H, W, Co = 2, 3, 8, 9, 4
    x = rng.standard_normal((B, C, H, W)).astype(np.float32)
    w = rng.standard_normal((Co, C, 3, 3)).astype(np.float32)
    b = rng.standard_normal(Co).astype(np.float32)
    want = _nn._conv2d_numpy(x, w, b, (2, 1), 1, 1)
    got = vulkan_ops.conv2d(x, w, b, stride=(2, 1), padding=1)
    ok &= _check(
        "小张量 conv2d 精确一致",
        np.array_equal(got, want.astype(np.float32)),
    )
    # 大张量走 GPU：B=2,C=16,H=32,W=32（x.size=32768≥1024）
    B, C, H, W, Co = 2, 16, 32, 32, 8
    x = rng.standard_normal((B, C, H, W)).astype(np.float32)
    w = rng.standard_normal((Co, C, 3, 3)).astype(np.float32)
    b = rng.standard_normal(Co).astype(np.float32)
    want = _nn._conv2d_numpy(x, w, b, 1, 1, 1)
    got = vulkan_ops.conv2d(x, w, b, stride=1, padding=1)
    ok &= _check(
        "vulkan conv2d 3x3 s=1 p=1",
        got.shape == want.shape and rel_err(got, want) < 1e-4,
        f"shape={got.shape} rel_err={rel_err(got, want):.3e}",
    )

    # ── embedding：GPU gather + 小张量/越界回退 ──
    N, V, E = 512, 1000, 32  # ids.size=512<1024 走 numpy；大 N 走 GPU
    ids = rng.integers(0, V, size=(8, 64))
    tbl = rng.standard_normal((V, E)).astype(np.float32)
    got = vulkan_ops.embedding(ids, tbl)
    ok &= _check(
        "小张量 embedding 精确一致",
        np.array_equal(got, tbl[ids].astype(np.float32)),
    )
    ids_big = rng.integers(0, V, size=(64, 64))  # 4096≥1024 走 GPU
    got = vulkan_ops.embedding(ids_big, tbl)
    ok &= _check(
        "vulkan embedding gather",
        got.shape == (64, 64, E) and rel_err(got, tbl[ids_big]) < 1e-6,
        f"shape={got.shape} rel_err={rel_err(got, tbl[ids_big]):.3e}",
    )
    # 越界/负索引回退 numpy（保持 nn.embedding 语义）
    ids_neg = np.array([[2, -1]], dtype=np.int64)
    ok &= _check(
        "embedding 负索引回退 numpy",
        np.array_equal(vulkan_ops.embedding(ids_neg, tbl), _nn._embedding_numpy(ids_neg, tbl)),
    )
    ids_oob = np.array([[V + 5]], dtype=np.int64)
    try:
        vulkan_ops.embedding(ids_oob, tbl)
        oob_ok = False
    except IndexError:
        oob_ok = True  # numpy 越界抛 IndexError，与 nn.embedding 一致
    ok &= _check("embedding 越界 ids 抛 IndexError（与 numpy 一致）", oob_ok)

    # ── add_inplace / mul_inplace：GPU vs numpy；输入不被修改 ──
    u = rng.standard_normal(8192).astype(np.float32)
    v = rng.standard_normal(8192).astype(np.float32)
    u_copy = u.copy()
    got = vulkan_ops.add_inplace(u, v)
    ok &= _check(
        "vulkan add_inplace vs numpy",
        rel_err(got, u_copy + v) < 1e-6,
        f"rel_err={rel_err(got, u_copy + v):.3e}",
    )
    ok &= _check("add_inplace 输入数组保持不变", np.array_equal(u, u_copy))
    got = vulkan_ops.mul_inplace(u, v)
    ok &= _check(
        "vulkan mul_inplace vs numpy",
        rel_err(got, u_copy * v) < 1e-6,
        f"rel_err={rel_err(got, u_copy * v):.3e}",
    )
    us = rng.standard_normal(64).astype(np.float32)
    vs = rng.standard_normal(64).astype(np.float32)
    ok &= _check(
        "小张量 add_inplace 精确一致",
        np.array_equal(vulkan_ops.add_inplace(us, vs), (us + vs).astype(np.float32)),
    )

    # ── nn.py 分派：conv_transpose1d / conv2d / embedding 与 numpy 版一致 ──
    # （x.size=4096≥1024，确认 nn 层确实走到了 GPU 分派路径）
    xn = rng.standard_normal((1, 64, 64)).astype(np.float32)
    wn = rng.standard_normal((64, 32, 3)).astype(np.float32)
    bn = rng.standard_normal(32).astype(np.float32)
    want = _nn._conv_transpose1d_numpy(xn, wn, bn, 2, 1, 0, 1)
    got = _nn.conv_transpose1d(xn, wn, bn, stride=2, padding=1)
    ok &= _check(
        "nn.conv_transpose1d GPU 分派 vs numpy",
        rel_err(got, want) < 1e-4,
        f"rel_err={rel_err(got, want):.3e}",
    )
    # nn.conv2d（dilation=1 才分派；dilation=2 保持 numpy）
    x2n = rng.standard_normal((2, 8, 32, 32)).astype(np.float32)
    w2n = rng.standard_normal((6, 8, 3, 3)).astype(np.float32)
    b2n = rng.standard_normal(6).astype(np.float32)
    want2 = _nn._conv2d_numpy(x2n, w2n, b2n, 1, 1, 1)
    got2 = _nn.conv2d(x2n, w2n, b2n, stride=1, padding=1)
    ok &= _check(
        "nn.conv2d GPU 分派 vs numpy",
        rel_err(got2, want2) < 1e-4,
        f"rel_err={rel_err(got2, want2):.3e}",
    )
    got2d = _nn.conv2d(x2n, w2n, b2n, stride=1, padding=1, dilation=2)
    ok &= _check(
        "nn.conv2d dilation=2 保持 numpy",
        rel_err(got2d, _nn._conv2d_numpy(x2n, w2n, b2n, 1, 1, 2)) < 1e-6,
    )
    # nn.embedding（table f32 + ids int64 走分派；非 f32 table 保持 numpy）
    idsn = rng.integers(0, 100, size=(64, 32))
    tbln = rng.standard_normal((100, 16)).astype(np.float32)
    gotn = _nn.embedding(idsn, tbln)
    ok &= _check(
        "nn.embedding GPU 分派 vs numpy",
        np.array_equal(gotn, tbln[idsn]),
    )
    tbl_f64 = tbln.astype(np.float64)
    gotn2 = _nn.embedding(idsn, tbl_f64)
    ok &= _check(
        "nn.embedding f64 table 保持 numpy",
        gotn2.dtype == np.float64 and np.array_equal(gotn2, tbl_f64[idsn]),
    )
    return ok


# --------------------------------------------------------------------------
# BatchRunner：录制式批量提交（P1 深化）
# --------------------------------------------------------------------------
def test_batch_runner() -> bool:
    """BatchRunner 与逐次算子数值一致（<1e-4）；依赖链；常驻权重复用；
    性能：10 次 matmul 批次 vs 逐次（报告每次提交开销下降）。"""
    ok = True
    if not _vulkan.has_dll:
        RESULTS.append(("BatchRunner GPU 测试", "SKIP", "无 rvc_core.dll"))
        print("  [SKIP] BatchRunner GPU 测试（无 rvc_core.dll）")
        return True
    from runtime import nn as _nn  # noqa: PLC0415
    ctx = vulkan_ops.get_context()
    rng = np.random.default_rng(777)

    # ── 数值：matmul 独立 batch ──
    br = vulkan_ops.BatchRunner(ctx)
    M, K, N = 64, 96, 48
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)
    c = br.matmul(a, b)  # [M,N] GPU 句柄
    br.commit()
    got_mm = c.numpy()
    ref_mm = (a @ b).astype(np.float32)
    ok &= _check(
        "BatchRunner matmul vs numpy",
        got_mm.shape == ref_mm.shape and rel_err(got_mm, ref_mm) < 1e-4,
        f"rel_err={rel_err(got_mm, ref_mm):.3e}",
    )
    br.release()

    # ── 混合 batch：matmul + conv1d + add_inplace + mul_inplace 链 ──
    br = vulkan_ops.BatchRunner(ctx)
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)
    c = br.matmul(a, b)
    ref_mm2 = (a @ b).astype(np.float32)
    B, Ci, L, Co, Kk = 2, 8, 96, 16, 3
    x = rng.standard_normal((B, Ci, L)).astype(np.float32)
    w = rng.standard_normal((Co, Ci, Kk)).astype(np.float32)
    bias = rng.standard_normal(Co).astype(np.float32)
    o = br.conv1d(x, w, bias, stride=2, padding=1)
    d = rng.standard_normal((M, N)).astype(np.float32)
    e = rng.standard_normal((M, N)).astype(np.float32)
    br.add_inplace(c, d)
    br.mul_inplace(c, e)
    br.commit()

    oL = (L + 1 + 1 - 1 * (Kk - 1) - 1) // 2 + 1
    got_cv = o.numpy()
    ref_cv = _nn._conv1d_numpy(x, w, bias, 2, 1, 1)
    ok &= _check(
        "BatchRunner conv1d vs numpy",
        got_cv.shape == (B, Co, oL) and rel_err(got_cv, ref_cv) < 1e-4,
        f"rel_err={rel_err(got_cv, ref_cv):.3e}",
    )
    ok &= _check(
        "BatchRunner add_inplace+mul_inplace 链式",
        rel_err(c.numpy(), (ref_mm2 + d) * e) < 1e-4,
        f"rel_err={rel_err(c.numpy(), (ref_mm2 + d) * e):.3e}",
    )
    br.release()

    # ── 依赖链：matmul 输出 → add_inplace（batch 内 barrier）──
    br = vulkan_ops.BatchRunner(ctx)
    M, K, N = 48, 64, 32
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)
    d = rng.standard_normal((M, N)).astype(np.float32)
    c = br.matmul(a, b)
    br.add_inplace(c, d)
    br.commit()
    got = c.numpy()
    ref = (a @ b + d).astype(np.float32)
    ok &= _check(
        "BatchRunner 依赖链 matmul→add_inplace",
        rel_err(got, ref) < 1e-4,
        f"rel_err={rel_err(got, ref):.3e}",
    )
    br.release()

    # ── 常驻权重复用（conv1d buf_w / matmul buf_b）──
    pb_w = ctx.persistent_upload(w)
    pb_b = ctx.persistent_upload(bias)
    try:
        br = vulkan_ops.BatchRunner(ctx)
        o2 = br.conv1d(x, w, bias, stride=2, padding=1, buf_w=pb_w, buf_b=pb_b)
        br.commit()
        ok &= _check(
            "BatchRunner conv1d 常驻权重复用",
            rel_err(o2.numpy(), ref_cv) < 1e-4,
            f"rel_err={rel_err(o2.numpy(), ref_cv):.3e}",
        )
        br.release()
    finally:
        pb_w.free()
        pb_b.free()

    # ── conv_transpose1d（op=5）：与逐次 VulkanContext / numpy 对照 ──
    B, Ci, L, Co, Kk, s, pad, opad = 1, 192, 16, 384, 4, 2, 1, 1  # dec ups 形状
    xt = rng.standard_normal((B, Ci, L)).astype(np.float32)
    wt = rng.standard_normal((Ci, Co, Kk)).astype(np.float32)  # PyTorch [C_in,C_out,K]
    bt = rng.standard_normal(Co).astype(np.float32)
    ref_t = _nn._conv_transpose1d_numpy(xt, wt, bt, s, pad, opad, 1)
    pb_wt = ctx.persistent_upload(wt)
    pb_bt = ctx.persistent_upload(bt)
    try:
        br = vulkan_ops.BatchRunner(ctx)
        up = br.conv_transpose1d(xt, wt, bt, stride=s, padding=pad,
                                 output_padding=opad, buf_w=pb_wt, buf_b=pb_bt)
        br.commit()
        got_up = up.numpy()
        ok &= _check(
            "BatchRunner conv_transpose1d vs numpy（dec ups 形状）",
            got_up.shape == ref_t.shape and rel_err(got_up, ref_t) < 1e-4,
            f"rel_err={rel_err(got_up, ref_t):.3e}",
        )
        # 与逐次 VulkanContext.conv_transpose1d（同 kernel/push -> 位级一致）
        got_seq = ctx.conv_transpose1d(xt, wt, bt, stride=s, padding=pad,
                                       output_padding=opad, buf_w=pb_wt, buf_b=pb_bt)
        ok &= _check(
            "BatchRunner conv_transpose1d 与逐次调用一致",
            np.array_equal(got_up, got_seq),
            f"max|Δ|={np.abs(got_up - got_seq).max():.2e}",
        )
        br.release()

        # 依赖链：conv_t1d 输出 → add_inplace（up 不再被污染后独立验证）
        inside = rng.standard_normal(ref_t.shape).astype(np.float32)
        br = vulkan_ops.BatchRunner(ctx)
        up2 = br.conv_transpose1d(xt, wt, bt, stride=s, padding=pad,
                                  output_padding=opad, buf_w=pb_wt, buf_b=pb_bt)
        br.add_inplace(up2, inside)
        br.commit()
        ok &= _check(
            "BatchRunner conv_t1d→add_inplace 依赖链",
            rel_err(up2.numpy(), ref_t + inside) < 1e-4,
            f"rel_err={rel_err(up2.numpy(), ref_t + inside):.3e}",
        )
        br.release()

        # 无 bias + K=16 大核
        K16 = 16
        x16 = rng.standard_normal((1, 8, 16)).astype(np.float32)
        w16 = rng.standard_normal((8, 16, K16)).astype(np.float32)
        ref16 = _nn._conv_transpose1d_numpy(x16, w16, None, 4, 3, 0, 2)
        br = vulkan_ops.BatchRunner(ctx)
        o16 = br.conv_transpose1d(x16, w16, None, stride=4, padding=3, dilation=2)
        br.commit()
        ok &= _check(
            "BatchRunner conv_transpose1d K=16 dil=2 s=4（无 bias）",
            rel_err(o16.numpy(), ref16) < 1e-4,
            f"rel_err={rel_err(o16.numpy(), ref16):.3e}",
        )
        br.release()
    finally:
        pb_wt.free()
        pb_bt.free()

    # ── 自动提交路径（BUG-002：实现自 T-H7 起为"未 commit 自动 commit"）──
    br = vulkan_ops.BatchRunner(ctx)
    c = br.matmul(a, b)
    try:
        pre_arr = c.numpy()  # 未 commit → 应自动 commit 并下载成功
        ref = a @ b
        pre_ok = (pre_arr.shape == ref.shape) and \
            float(np.max(np.abs(pre_arr - ref))) < 1e-4
    except Exception:  # noqa: BLE001
        pre_ok = False
    ok &= _check("BatchTensor.numpy() commit 前自动 commit 且结果正确", pre_ok)
    br.release()

    br2 = vulkan_ops.BatchRunner(ctx)
    try:
        br2.add_inplace(c, a)  # 混用不同 runner 的 tensor
        mixed_ok = False
    except ValueError:
        mixed_ok = True
    ok &= _check("混用不同 BatchRunner 的 tensor 抛 ValueError", mixed_ok)
    br.discard()
    br.release()
    br2.release()
    try:
        c.numpy()  # release 后失效
        freed_ok = False
    except RuntimeError:
        freed_ok = True
    ok &= _check("release 后 tensor.numpy() 抛 RuntimeError", freed_ok)

    # ── 性能：10 次 matmul（128x256x128）批次 vs 逐次 ──
    M, K, N = 128, 256, 128
    a = rng.standard_normal((M, K)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)
    pb_a = ctx.persistent_upload(a)
    pb_b = ctx.persistent_upload(b)
    try:
        # 逐次：常驻权重（跳过 upload），每次含 submit+wait+download+free
        t0 = time.perf_counter()
        for _ in range(10):
            ctx.matmul(a, b, buf_a=pb_a, buf_b=pb_b)
        t_seq = time.perf_counter() - t0

        # 批次：录制 10 次 → 一次 commit → 下载
        br = vulkan_ops.BatchRunner(ctx)
        for _ in range(10):
            br.matmul(a, b, buf_a=pb_a, buf_b=pb_b)
        t0 = time.perf_counter()
        br.commit()
        t_batch = time.perf_counter() - t0
        outs = [t.numpy() for t in br._tensors]
        br.release()

        per_seq = t_seq / 10
        per_batch = t_batch / 10
        speedup = per_seq / per_batch if per_batch > 0 else float("inf")
        print(
            f"  10x matmul {M}x{K}x{N}: sequential={per_seq*1e3:.3f} ms/op "
            f"batch={per_batch*1e3:.3f} ms/op speedup={speedup:.1f}x"
        )
        ok &= _check(
            "BatchRunner 性能：批次显著快于逐次",
            per_batch < per_seq * 0.9,
            f"per-op {per_seq*1e3:.3f}ms -> {per_batch*1e3:.3f}ms ({speedup:.1f}x)",
        )
        # 数值抽查最后一个输出
        ok &= _check(
            "BatchRunner 性能批次数值一致",
            rel_err(outs[-1], (a @ b).astype(np.float32)) < 1e-4,
            f"rel_err={rel_err(outs[-1], (a @ b).astype(np.float32)):.3e}",
        )
    finally:
        pb_a.free()
        pb_b.free()

    # ── leaky_relu（op=6）：就地语义 + 与 numpy / 逐次对照 ──
    Ln = 30000
    xl = rng.standard_normal(Ln).astype(np.float32)
    for slope, label in [(0.1, "0.1"), (0.05, "0.05"), (-0.5, "-0.5")]:
        ref_l = np.where(xl >= 0, xl, slope * xl).astype(np.float32)
        br = vulkan_ops.BatchRunner(ctx)
        l = br.leaky_relu(xl, negative_slope=slope)
        br.commit()
        ok &= _check(
            f"BatchRunner leaky_relu slope={label} vs numpy",
            rel_err(l.numpy(), ref_l) < 1e-4,
            f"rel_err={rel_err(l.numpy(), ref_l):.3e}",
        )
        br.release()
    # 与逐次 VulkanContext.leaky_relu_inplace（同 kernel/push -> 位级一致）
    br = vulkan_ops.BatchRunner(ctx)
    l1 = br.leaky_relu(xl, negative_slope=0.1)
    br.commit()
    got_l = l1.numpy()
    br.release()
    got_seq = ctx.leaky_relu_inplace(xl, negative_slope=0.1)
    ok &= _check(
        "BatchRunner leaky_relu 与逐次调用位级一致",
        np.array_equal(got_l, got_seq),
        f"max|Δ|={np.abs(got_l - got_seq).max():.2e}",
    )

    # ── copy（op=7）：保留原值（残差前提）──
    xc = rng.standard_normal((2, 8, 256)).astype(np.float32)
    br = vulkan_ops.BatchRunner(ctx)
    orig = br.copy(xc)
    br.commit()
    ok &= _check(
        "BatchRunner copy 保留原值",
        np.array_equal(orig.numpy(), xc),
        f"max|Δ|={np.abs(orig.numpy() - xc).max():.2e}",
    )
    br.release()

    # ── ResBlock 残差模式（copy→lrelu→conv1→lrelu→conv2→add）──
    # 与 numpy 参考（nn._conv1d_numpy + where lrelu）对照，模拟 vits ResBlock。
    B, Ci, L, Co, Kk = 1, 64, 300, 64, 3
    xr = rng.standard_normal((B, Ci, L)).astype(np.float32)
    wr1 = rng.standard_normal((Co, Ci, Kk)).astype(np.float32)
    br1 = rng.standard_normal(Co).astype(np.float32)
    wr2 = rng.standard_normal((Co, Co, Kk)).astype(np.float32)
    br2 = rng.standard_normal(Co).astype(np.float32)
    ref = xr
    for _ in range(3):
        c1 = np.where(ref >= 0, ref, 0.1 * ref).astype(np.float32)
        c1 = _nn._conv1d_numpy(c1, wr1, br1, 1, 1, 1)
        c1 = np.where(c1 >= 0, c1, 0.1 * c1).astype(np.float32)
        c2 = _nn._conv1d_numpy(c1, wr2, br2, 1, 1, 1)
        ref = c2 + ref
    pb_w1 = ctx.persistent_upload(wr1)
    pb_b1 = ctx.persistent_upload(br1)
    pb_w2 = ctx.persistent_upload(wr2)
    pb_b2 = ctx.persistent_upload(br2)
    try:
        br = vulkan_ops.BatchRunner(ctx)
        cur = xr
        for _ in range(3):
            orig_t = br.copy(cur)
            c1 = br.leaky_relu(cur, 0.1)
            c1 = br.conv1d(c1, wr1, br1, padding=1,
                           buf_w=pb_w1, buf_b=pb_b1)
            c1 = br.leaky_relu(c1, 0.1)
            c2 = br.conv1d(c1, wr2, br2, padding=1,
                           buf_w=pb_w2, buf_b=pb_b2)
            br.add_inplace(c2, orig_t)
            cur = c2
        br.commit()
        got_rb = cur.numpy()
        ok &= _check(
            "BatchRunner ResBlock 残差模式（copy+lrelu+conv+add）",
            got_rb.shape == ref.shape and rel_err(got_rb, ref) < 1e-4,
            f"rel_err={rel_err(got_rb, ref):.3e}",
        )
        br.release()
    finally:
        pb_w1.free()
        pb_b1.free()
        pb_w2.free()
        pb_b2.free()

    # ── 重复使用：同一 runner 两批（commit 后懒重置）──
    br = vulkan_ops.BatchRunner(ctx)
    c1 = br.matmul(a, b)
    br.commit()
    c2 = br.matmul(a, b)
    br.commit()
    ok &= _check(
        "BatchRunner 同一实例两批独立提交",
        rel_err(c1.numpy(), (a @ b).astype(np.float32)) < 1e-4
        and rel_err(c2.numpy(), (a @ b).astype(np.float32)) < 1e-4,
    )
    br.release()
    return ok


# --------------------------------------------------------------------------
# P1-5：attention 中间件批量算子（BatchRunner.softmax/layer_norm/gelu/relu/
# bias_add/attn_qk/attn_sv/group_norm + reshape 视图）
# --------------------------------------------------------------------------
def test_attn_middleware_batch() -> bool:
    """P1-5 新增批量算子与 numpy / 逐次 GPU 对照（<1e-4 或位级一致）。"""
    ok = True
    if not _vulkan.has_dll:
        RESULTS.append(("BatchRunner attention 中间件（P1-5）", "SKIP", "无 rvc_core.dll"))
        print("  [SKIP] BatchRunner attention 中间件（无 rvc_core.dll）")
        return True
    ctx = vulkan_ops.get_context()
    rng = np.random.default_rng(2025)

    # ── 1. softmax（op8）：与 VulkanContext.softmax 逐次一致 ──
    br = vulkan_ops.BatchRunner(ctx)
    x = (rng.standard_normal((8, 64)).astype(np.float32) + 30.0)
    t = br.softmax(x, axis_len=64)
    br.commit()
    got = t.numpy()
    ref = ctx.softmax(x)
    ok &= _check(
        "BatchRunner.softmax vs 逐次 GPU softmax",
        rel_err(got, ref) < 1e-6,
        f"rel_err={rel_err(got, ref):.3e}",
    )
    br.release()

    # ── 2. layer_norm（op9）：与逐次 GPU layer_norm 一致 + 常驻 gamma/beta ──
    rows, cols, eps = 16, 128, 1e-5
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    gamma = rng.standard_normal(cols).astype(np.float32)
    beta = rng.standard_normal(cols).astype(np.float32)
    pbg = ctx.persistent_upload(gamma)
    pbb = ctx.persistent_upload(beta)
    try:
        br = vulkan_ops.BatchRunner(ctx)
        t = br.layer_norm(x, gamma, beta, eps=eps, buf_gamma=pbg, buf_beta=pbb)
        br.commit()
        got = t.numpy()
        ref = ctx.layer_norm(x, gamma, beta, eps=eps, buf_gamma=pbg, buf_beta=pbb)
        ok &= _check(
            "BatchRunner.layer_norm vs 逐次 GPU layer_norm",
            rel_err(got, ref) < 1e-6,
            f"rel_err={rel_err(got, ref):.3e}",
        )
        br.release()
    finally:
        pbg.free()
        pbb.free()

    # ── 3. group_norm（op15）：与 numpy 参考（512 组逐通道，hubert conv0 形态）──
    B_, C_, S_ = 1, 512, 37
    x = rng.standard_normal((B_, C_, S_)).astype(np.float32)
    gamma = rng.standard_normal(C_).astype(np.float32)
    beta = rng.standard_normal(C_).astype(np.float32)
    xr = x.reshape(B_, 512, 1, S_)
    mean = xr.mean(axis=(2, 3), keepdims=True)
    var = xr.var(axis=(2, 3), keepdims=True)
    ref_gn = ((xr - mean) / np.sqrt(var + 1e-5)
              * gamma.reshape(1, 512, 1, 1)
              + beta.reshape(1, 512, 1, 1)).reshape(x.shape)
    br = vulkan_ops.BatchRunner(ctx)
    t = br.group_norm(x, gamma, beta, num_groups=512, eps=1e-5)
    br.commit()
    got = t.numpy()
    ok &= _check(
        "BatchRunner.group_norm vs numpy（512 组逐通道）",
        rel_err(got, ref_gn) < 1e-4,
        f"rel_err={rel_err(got, ref_gn):.3e}",
    )
    br.release()

    # ── 4. gelu（op10）/ relu（op14）就地：与 numpy erf 参考 / max 对照 ──
    n = 5000
    g = rng.standard_normal(n).astype(np.float32)
    r = rng.standard_normal(n).astype(np.float32)
    br = vulkan_ops.BatchRunner(ctx)
    tg = br.gelu(g)
    tr = br.relu(r)
    br.commit()
    gg = tg.numpy()
    rr = tr.numpy()
    # numpy erf 参考（float64 高精度 A&S，同公式）
    u = g.astype(np.float64) / np.sqrt(2.0)
    ax = np.abs(u)
    t_ = 1.0 / (1.0 + 0.3275911 * ax)
    poly = ((((1.061405429 * t_ - 1.453152027) * t_ + 1.421413741)
             * t_ - 0.284496736) * t_ + 0.254829592) * t_
    erfv = 1.0 - poly * np.exp(-ax * ax)
    erfv = np.where(u < 0, -erfv, erfv)
    ref_gelu = (0.5 * g.astype(np.float64) * (1.0 + erfv)).astype(np.float32)
    ok &= _check(
        "BatchRunner.gelu vs numpy erf 参考",
        rel_err(gg, ref_gelu) < 1e-4,
        f"rel_err={rel_err(gg, ref_gelu):.3e}",
    )
    ok &= _check(
        "BatchRunner.relu vs numpy",
        rel_err(rr, np.maximum(r, 0.0).astype(np.float32)) < 1e-6,
        f"rel_err={rel_err(rr, np.maximum(r, 0.0)):.3e}",
    )
    br.release()

    # ── 5. bias_add（op11）+ reshape 视图：线性层语义 ──
    M_, N_ = 32, 64
    a = rng.standard_normal((M_, N_)).astype(np.float32)
    bias = rng.standard_normal(N_).astype(np.float32)
    br = vulkan_ops.BatchRunner(ctx)
    t = br.bias_add(a, bias)
    br.commit()
    ok &= _check(
        "BatchRunner.bias_add vs numpy 行广播",
        rel_err(t.numpy(), (a + bias).astype(np.float32)) < 1e-6,
        f"rel_err={rel_err(t.numpy(), a + bias):.3e}",
    )
    br.release()

    # ── 6. attn_qk → softmax → attn_sv 端到端（op12/8/13）：与 numpy einsum ──
    T_, H_, D_, C_ = 29, 4, 16, 64
    q = rng.standard_normal((T_, C_)).astype(np.float32)
    k = rng.standard_normal((T_, C_)).astype(np.float32)
    v = rng.standard_normal((T_, C_)).astype(np.float32)
    qh = q.reshape(T_, H_, D_).transpose(1, 0, 2)
    kh = k.reshape(T_, H_, D_).transpose(1, 0, 2)
    vh = v.reshape(T_, H_, D_).transpose(1, 0, 2)
    scores_ref = np.einsum("htd,hsd->hts", qh, kh)
    m_ = scores_ref.max(-1, keepdims=True)
    e_ = np.exp(scores_ref - m_)
    aw_ref = e_ / e_.sum(-1, keepdims=True)
    ctx_ref = np.einsum("hts,hsd->htd", aw_ref, vh).transpose(1, 0, 2)
    ctx_ref = ctx_ref.reshape(T_, C_)
    br = vulkan_ops.BatchRunner(ctx)
    sc = br.attn_qk(q, k, H_, T_, D_, C_)
    aw = br.softmax(sc, axis_len=T_)
    ct = br.attn_sv(aw, v, H_, T_, D_, C_)
    br.commit()
    got_sc = sc.numpy()
    got_aw = aw.numpy()
    got_ct = ct.numpy()
    ok &= _check(
        "BatchRunner.attn_qk vs numpy einsum",
        rel_err(got_sc, scores_ref) < 1e-4,
        f"rel_err={rel_err(got_sc, scores_ref):.3e}",
    )
    ok &= _check(
        "BatchRunner softmax(attn_qk) vs numpy",
        rel_err(got_aw, aw_ref) < 1e-4,
        f"rel_err={rel_err(got_aw, aw_ref):.3e}",
    )
    ok &= _check(
        "BatchRunner.attn_sv vs numpy einsum",
        rel_err(got_ct, ctx_ref) < 1e-4,
        f"rel_err={rel_err(got_ct, ctx_ref):.3e}",
    )
    br.release()

    # ── 7. reshape 视图：同 buffer、形状簿记 ──
    br = vulkan_ops.BatchRunner(ctx)
    m_ = rng.standard_normal((3, 7)).astype(np.float32)
    t = br.matmul(m_, np.eye(7, dtype=np.float32))  # [3,7]
    t2 = t.reshape(21)
    t3 = t2.reshape(-1, 7)
    br.commit()
    ok &= _check(
        "BatchTensor.reshape 视图（同 buffer 形状簿记）",
        t3.shape == (3, 7) and rel_err(t.numpy(), t3.numpy()) < 1e-6,
        f"shape={t3.shape} rel_err={rel_err(t.numpy(), t3.numpy()):.3e}",
    )
    br.release()
    return ok


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 64)
    print("runtime backend / vulkan_ops / _vulkan 集成测试")
    print(
        f"  dll: {'可用 ' + (_vulkan.dll_path or '') if _vulkan.has_dll else '未找到'}"
    )
    if _vulkan.dll_load_error:
        print(f"  dll_load_error: {_vulkan.dll_load_error.splitlines()[0]}")
    print(f"  RVC_BACKEND={os.environ.get('RVC_BACKEND', '')!r}（强制 numpy 时跳过 vulkan 探测断言）")
    print("=" * 64)

    tests = [
        test_ops_parity,
        test_small_tensor_path,
        test_vulkan_direct,
        test_backend_probe,
        test_perf,
        test_errors,
        test_new_ops_gpu,
        test_new_ops_perf,
        test_new_ops_p1_gpu,
        test_batch_runner,
        test_attn_middleware_batch,
    ]
    for fn in tests:
        t0 = time.time()
        fn()
        print(f"  (elapsed {time.time() - t0:.2f}s)")

    print("\n" + "=" * 64)
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    for name, status, detail in RESULTS:
        print(f"  {name:<44} {status}")
    print("=" * 64)
    print(f"总计: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())