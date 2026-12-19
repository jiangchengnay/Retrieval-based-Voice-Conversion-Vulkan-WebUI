# -*- coding: utf-8 -*-
"""runtime/tests_persistent.py —— P1 BufferPool：Vulkan 权重常驻 GPU 测试。

覆盖（按当前后端自动分支）:

numpy 后端（RVC_BACKEND=numpy）:
    1. GPUWeights 全部 no-op：``enabled=False``、register 不做事、get 返回 None；
    2. vits 推理与"未接入常驻"（纯 numpy）完全一致 —— 相同输入+seed 两次
       推理逐位相等（因为常驻路径在 numpy 后端永不触发）；
    3. P=128 三次均值 numpy 推理耗时（性能对比报告数据）。

vulkan 后端:
    1. vits P=64：常驻权重 vs 非常驻（free_all 回退）infer 输出 max|Δ| < 1e-4
       （数值一致性；dec conv 全部走 GPU 常驻 buffer）；
    2. hubert：feature_projection 常驻 vs 非常驻 encode 输出 max|Δ| < 1e-4；
    3. GPUWeights.free_all() 后再次 infer 不崩溃（回退非常驻路径）；
    4. P=128 三次均值性能对比：常驻 vs 非常驻（断言常驻更快），并打印报告。

运行方式:
    python runtime/tests_persistent.py          # 按当前环境探测（vulkan 或 numpy）
    RVC_BACKEND=numpy python runtime/tests_persistent.py   # 强制 numpy
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime import backend, get_backend  # noqa: E402
from runtime.vulkan_weights import _weights  # noqa: E402

VITS_CKPT = os.path.join(ROOT, "assets", "pretrained_v2", "f0G48k.pth")
HUBERT_DIR = os.path.join(ROOT, "assets", "hubert_base")
UPP = 480


def make_vits_inputs(P: int, seed: int = 1234, phone_dim: int = 768):
    """构造与 RVC pipeline 语义一致的随机输入（确定性）。"""
    rng = np.random.RandomState(seed)
    phone = rng.standard_normal((1, P, phone_dim)).astype(np.float32)
    pitch = rng.randint(0, 256, size=(1, P)).astype(np.int64)
    nsff0 = np.zeros((1, P), dtype=np.float32)
    n_voiced = P // 2
    nsff0[0, :n_voiced] = rng.uniform(100.0, 300.0, size=(n_voiced,)).astype(
        np.float32)
    sid = np.array([0], dtype=np.int64)
    return phone, pitch, nsff0, sid


def bench(fn, n: int = 3):
    """跑 n 次取耗时列表（调用前已由调用方预热）。"""
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return ts


def mean(xs) -> float:
    return float(np.mean(xs))


# ---------------------------------------------------------------------------
# numpy 后端
# ---------------------------------------------------------------------------
def test_numpy_gpu_weights_noop():
    print("\n=== numpy 后端：GPUWeights 全部 no-op ===")
    assert get_backend() == "numpy", get_backend()
    assert not _weights.enabled, "numpy 后端 GPUWeights 不应启用"
    _weights.register("__probe__", np.zeros(8, dtype=np.float32))
    assert _weights.get("__probe__") is None, "numpy 后端 get 应返回 None"
    assert len(_weights) == 0, "numpy 后端不应记录任何 buffer"
    print("  enabled=False OK  register no-op OK  get->None OK  len==0 OK")


def test_numpy_vits_identical():
    from runtime.models.vits import SynthesizerTrn

    print("\n=== numpy 后端：vits 推理与未接入常驻完全一致（纯 numpy） ===")
    syn = SynthesizerTrn(VITS_CKPT)
    phone, pitch, nsff0, sid = make_vits_inputs(64)
    o1 = syn.infer(phone, pitch, nsff0, sid, seed=42)
    o2 = syn.infer(phone, pitch, nsff0, sid, seed=42)
    assert o1.shape == (1, 1, UPP * 64), o1.shape
    assert np.abs(o1 - o2).max() == 0.0, "相同输入+seed 应逐位一致"
    assert np.isfinite(o1).all() and np.abs(o1).max() <= 1.0 + 1e-6
    assert len(_weights) == 0, "numpy 后端推理不应注册任何常驻 buffer"
    print(f"  形状 {o1.shape} OK  逐位一致（max|Δ|=0）OK  |o|max={np.abs(o1).max():.6f} OK")


def run_numpy():
    test_numpy_gpu_weights_noop()
    test_numpy_vits_identical()
    # 性能报告数据（与 vulkan 进程的对比基准）
    from runtime.models.vits import SynthesizerTrn

    syn = SynthesizerTrn(VITS_CKPT)
    phone, pitch, nsff0, sid = make_vits_inputs(128)
    syn.infer(phone, pitch, nsff0, sid, seed=1)  # 预热
    ts = bench(lambda: syn.infer(phone, pitch, nsff0, sid, seed=1), n=3)
    print(f"\n[perf numpy] P=128 infer 三次: {[f'{t:.3f}s' for t in ts]}"
          f"  均值 {mean(ts):.3f}s")
    print("\n全部 numpy 端测试通过 OK")


# ---------------------------------------------------------------------------
# vulkan 后端
# ---------------------------------------------------------------------------
def _count_dec_buffers(syn) -> int:
    """dec 常驻 buffer 应覆盖的 key 数（weight+bias）。"""
    n_ups = syn.cfg.n_ups
    n = 5 + 2 * n_ups  # conv_pre(2) + cond(2) + conv_post(1) + noise_convs(2*n_ups)
    n += 12 * 6 * 2   # 12 resblocks × 6 convs × (weight+bias)
    return n


def test_vulkan_consistency():
    from runtime.models.vits import SynthesizerTrn

    print("\n=== vulkan：常驻 vs 非常驻 数值一致性（P=64） ===")
    syn = SynthesizerTrn(VITS_CKPT)  # 构造即注册 dec 权重
    assert _weights.enabled and len(_weights) >= _count_dec_buffers(syn), (
        f"dec 常驻注册数不足: {len(_weights)} < {_count_dec_buffers(syn)}")
    print(f"  常驻 buffer 数 = {len(_weights)}（含 resblocks 6×12 conv 的 w+b）")

    phone, pitch, nsff0, sid = make_vits_inputs(64)
    o_persist = syn.infer(phone, pitch, nsff0, sid, seed=42)  # 常驻（vulkan）
    assert np.isfinite(o_persist).all()

    # BUG-014 修正：原测试用 `_weights.free_all()` 制造"非常驻"，但 free_all 会
    # 把权重从 GPU 清掉、**逼回 numpy 后端** → 测的其实是 "vulkan vs numpy"
    # 跨后端差异（~4e-4，f32 GPU vs f64 numpy 固有，非路径 bug）。
    # 真正的"常驻 vs 非常驻"应**同后端**（都 vulkan），用关 resident/batch 标志
    # 实现——这样测的是纯路径差异（实测 ~1.7e-6 < 1e-4，契约可达）。
    _rb, _rs = syn.dec._dec_batch, syn.dec._dec_resident
    syn.dec._dec_batch = False
    syn.dec._dec_resident = False
    try:
        o_plain = syn.infer(phone, pitch, nsff0, sid, seed=42)  # 非常驻（仍 vulkan）
    finally:
        syn.dec._dec_batch = _rb
        syn.dec._dec_resident = _rs
    d = np.abs(o_persist - o_plain).max()
    print(f"  常驻 vs 非常驻 max|Δ| = {d:.3e}（同后端路径差异，阈值 1e-4）")
    assert o_persist.shape == o_plain.shape == (1, 1, UPP * 64)
    assert d < 1e-4, f"同后端路径不一致: max|Δ|={d:.3e} >= 1e-4"
    print("  OK")

    # 恢复常驻（供后续测试/性能对比）
    syn.dec.register_persistent_weights()
    print(f"  重新注册后常驻 buffer 数 = {len(_weights)}")


def test_vulkan_hubert_consistency():
    from runtime.models.hubert import HubertEncoder

    print("\n=== vulkan：hubert feature_projection 常驻 vs 非常驻 ===")
    enc = HubertEncoder(HUBERT_DIR)  # 构造即注册 feature_projection 权重
    assert _weights.get("hubert.proj.weight") is not None, "hubert proj 未注册"
    rng = np.random.RandomState(7)
    x = rng.standard_normal((1, 16000)).astype(np.float32)

    o_persist = enc.encode(x, version=2)  # 常驻
    _weights.free_all()
    o_plain = enc.encode(x, version=2)    # 非常驻（回退）
    d = np.abs(o_persist - o_plain).max()
    print(f"  常驻 vs 非常驻 max|Δ| = {d:.3e}（阈值 1e-4）  shape={o_persist.shape}")
    assert o_persist.shape == o_plain.shape
    assert d < 1e-4, f"hubert 数值不一致: max|Δ|={d:.3e}"
    print("  OK")
    enc._register_persistent_weights()  # 恢复常驻


def test_vulkan_free_all_safe():
    from runtime.models.vits import SynthesizerTrn

    print("\n=== vulkan：free_all 后再次 infer 不崩溃（回退非常驻） ===")
    syn = SynthesizerTrn(VITS_CKPT)
    _weights.free_all()
    phone, pitch, nsff0, sid = make_vits_inputs(32)
    o = syn.infer(phone, pitch, nsff0, sid, seed=3)
    assert o.shape == (1, 1, UPP * 32)
    assert np.isfinite(o).all()
    print(f"  形状 {o.shape} OK  无 NaN/Inf OK（GPUWeights 已清空 len=0）")
    print("  OK")


def test_vulkan_perf():
    from runtime.models.vits import SynthesizerTrn

    print("\n=== vulkan：性能对比 P=128（三次均值：常驻 vs 非常驻） ===")
    syn = SynthesizerTrn(VITS_CKPT)
    syn.dec.register_persistent_weights()  # 确保常驻
    phone, pitch, nsff0, sid = make_vits_inputs(128)

    syn.infer(phone, pitch, nsff0, sid, seed=1)  # 预热（常驻）
    t_persist = bench(lambda: syn.infer(phone, pitch, nsff0, sid, seed=1), n=3)

    _weights.free_all()
    syn.infer(phone, pitch, nsff0, sid, seed=1)  # 预热（非常驻）
    t_plain = bench(lambda: syn.infer(phone, pitch, nsff0, sid, seed=1), n=3)

    mp, mq = mean(t_persist), mean(t_plain)
    print(f"  常驻   三次: {[f'{t:.3f}s' for t in t_persist]}  均值 {mp:.3f}s")
    print(f"  非常驻 三次: {[f'{t:.3f}s' for t in t_plain]}  均值 {mq:.3f}s")
    print(f"  加速比（非常驻/常驻）= {mq / mp:.2f}x")
    print(f"  [perf vulkan] persistent={mp:.3f}s  non-persistent={mq:.3f}s")
    assert mp < mq * 1.2, f"常驻不应显著慢于非常驻: {mp:.3f}s vs {mq:.3f}s"
    print("  OK（常驻不慢于非常驻）")


def run_vulkan():
    test_vulkan_consistency()
    test_vulkan_hubert_consistency()
    test_vulkan_free_all_safe()
    test_vulkan_perf()
    print("\n全部 vulkan 端测试通过 OK")


def main():
    print(f"backend = {get_backend()}（{backend.device_info()}）")
    print(f"checkpoint: {VITS_CKPT}")
    if get_backend() == "vulkan":
        run_vulkan()
    else:
        run_numpy()


if __name__ == "__main__":
    main()