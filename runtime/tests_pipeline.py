# -*- coding: utf-8 -*-
"""T34 pipeline 移植自测（runtime/tests_pipeline.py）。

运行：``python runtime/tests_pipeline.py``（工作目录 projects/rvc-vulkan）
模型资产：assets/hubert_base、assets/rmvpe/rmvpe.pt、assets/pretrained_v2/f0G48k.pth
音频：_tmp_test_speech16k.wav（3s@16k 合成语音）

用例：
    1. 单块 vc()：hubert v2 特征 + 临时 FeatureIndex（特征本身+轻微扰动）
       + index_rate=0.75 + protect=0.33 → 输出形状正确、有限、|o|<2
    2. 全流程 pipeline()：rmvpe + index_rate=0.0 + rms_mix_rate=0.75
       → (48000, int16)，样本数 ≈ 输入样本 × 3，峰值 ≤ 32767
    3. 索引混合：index_rate=0.75 + FeatureIndex → 输出与 0 不同但均有限
    4. 长音频切分：15×3s 拼接 ≈ 45s（> t_max=41s）→ 正常分块不报错
    5. 性能：3s 全流程（rmvpe）< 40s
    6. P2 多块并行：固定 vits 随机源后，并行（RVC_BATCH_PARALLEL=4）
       与串行整段输出**逐位一致**（块间独立，并行=同一代码多线程）
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.audio import load_audio  # noqa: E402
from runtime.models.hubert import load_hubert_model  # noqa: E402
from runtime.models.rmvpe import load_rmvpe  # noqa: E402
from runtime.models.vits import SynthesizerTrn, load_synthesizer  # noqa: E402
from runtime.native_config import Config  # noqa: E402
from runtime.pipeline import Pipeline  # noqa: E402
from runtime.retrieval import FeatureIndex  # noqa: E402

ASSETS = ROOT / "assets"
# BUG-006：确保测试音频存在（自包含；缺失则即时合成）
from runtime._test_assets import ensure_speech16k  # noqa: E402
AUDIO_PATH = ensure_speech16k()
HUBERT_DIR = ASSETS / "hubert_base"
RMVPE_PATH = ASSETS / "rmvpe" / "rmvpe.pt"
VITS_PATH = ASSETS / "pretrained_v2" / "f0G48k.pth"

TGT_SR = 48000
RESAMPLE_SR = 48000


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """对齐 vc_single：峰值归一化到 0.95（audio_max = max/0.95，>1 才除）。"""
    audio = np.asarray(audio, dtype=np.float32).copy()
    audio_max = np.abs(audio).max() / 0.95
    if audio_max > 1:
        audio /= audio_max
    return audio


def build_tmp_index(hubert, audio16k, seed=7):
    """用整段（t_pad reflect 后）hubert v2 特征 + 轻微扰动构建 FeatureIndex。"""
    from runtime.pipeline import _normalize_for_hubert

    audio_pad = np.pad(audio16k, (16000, 16000), mode="reflect")
    feats = hubert.encode(_normalize_for_hubert(audio_pad)[None, :], version=2)[0]
    rng = np.random.RandomState(seed)
    db = feats + 0.01 * rng.standard_normal(feats.shape).astype(np.float32)
    idx = FeatureIndex(dim=feats.shape[1])
    idx.add(db)
    return idx


def test1_single_vc(pipe, hubert, vits, audio16k, index):
    """单块 vc()：pm f0 + 检索混合 + protect 掩码。"""
    print("\n=== 1. 单块 vc()（hubert v2 + FeatureIndex 混合 + protect=0.33）===")
    t0 = time.perf_counter()
    audio_pad = np.pad(audio16k, (pipe.t_pad, pipe.t_pad), mode="reflect")
    p_len = audio_pad.shape[0] // pipe.window
    pitch, pitchf = pipe.get_f0(audio_pad, p_len, 0, "pm")
    pitch = pitch[:p_len][None, :]
    pitchf = pitchf[:p_len].astype(np.float32)[None, :]
    assert pitch.shape[1] == p_len and pitchf.shape[1] == p_len

    times = [0.0, 0.0, 0.0]
    iv = index.reconstruct_n(0, index.ntotal)
    out = pipe.vc(
        hubert, vits, 0, audio_pad, pitch, pitchf, times, index, iv,
        0.75, 2, 0.33,
    )
    dt = time.perf_counter() - t0
    print("  vc out: %s (%.2fs@48k), times=%s, %.2fs" % (
        out.shape, len(out) / TGT_SR, [round(x, 2) for x in times], dt))
    assert out.ndim == 1 and out.size > 0
    # 输出长度 = 480 * 特征帧数（P_len = min(500, 2L)）
    assert out.shape[0] % 160 == 0
    assert np.isfinite(out).all(), "vc 输出含 NaN/Inf"
    assert np.abs(out).max() < 2.0, f"|o| 超界: {np.abs(out).max()}"
    assert out.dtype == np.float32
    assert times[0] > 0 and times[2] > 0
    print("  [PASS] 单块 vc 输出形状/有限性/|o|<2 通过")
    return out


def test2_full_pipeline(pipe, hubert, rmvpe, vits, audio16k, index=None,
                        index_rate=0.0):
    """全流程 pipeline()：rmvpe f0，可带/不带索引。"""
    tag = "rmvpe+no-idx" if index_rate == 0.0 else "rmvpe+idx0.75"
    print(f"\n=== 2. 全流程 pipeline()（{tag}）===")
    times = [0.0, 0.0, 0.0]
    t0 = time.perf_counter()
    tgt_sr, out = pipe.pipeline(
        hubert, vits, 0, audio16k, times,
        f0_up_key=0, f0_method="rmvpe",
        file_index=index if index_rate else None,
        index_rate=index_rate, if_f0=True, version=2, protect=0.33,
        tgt_sr=TGT_SR, resample_sr=RESAMPLE_SR, rms_mix_rate=0.75,
    )
    dt = time.perf_counter() - t0
    print("  out: sr=%d shape=%s (%.2fs@48k), times=%s, 全流程 %.2fs" % (
        tgt_sr, out.shape, len(out) / tgt_sr,
        [round(x, 2) for x in times], dt))
    assert tgt_sr == TGT_SR
    assert out.dtype == np.int16
    assert out.ndim == 1 and out.size > 0
    assert np.isfinite(out).all()
    assert np.abs(out).max() <= 32767, f"int16 峰值越界: {np.abs(out).max()}"
    # 样本数 ≈ 输入样本 × 3（单块裁剪 pad 后；允许卷积帧对齐误差 ~1s）
    expect = len(audio16k) * 3
    assert abs(len(out) - expect) <= 48000 * 2, (
        f"输出样本数 {len(out)} 偏离预期 {expect} 过大"
    )
    # 非静音（能量存在）
    assert float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) > 1.0
    return tgt_sr, out, dt


def test3_index_blend(pipe, hubert, rmvpe, vits, audio16k, index, out_no_idx):
    """索引混合对比：index_rate=0.75 与 0 输出应不同但均有限。"""
    print("\n=== 3. 索引混合（index_rate=0.75）===")
    tgt_sr, out_idx, dt = test2_full_pipeline(
        pipe, hubert, rmvpe, vits, audio16k, index=index, index_rate=0.75
    )
    assert np.isfinite(out_idx).all()
    assert np.abs(out_idx).max() <= 32767
    assert not np.array_equal(out_idx, out_no_idx), "索引混合输出与无索引相同"
    diff = np.abs(out_idx.astype(np.int32) - out_no_idx.astype(np.int32)).mean()
    print("  与无索引输出平均 |Δ| = %.2f（int16 域）" % diff)
    assert diff > 0
    print("  [PASS] 索引混合输出正常且与无索引不同")


def test4_long_audio_split(pipe, hubert, vits, audio16k):
    """45s 拼接音频（> t_max=41s）触发切分，验证分块逻辑。"""
    print("\n=== 4. 长音频切分（15×3s 拼接 = 45s > t_max）===")
    audio_long = np.concatenate([audio16k] * 15)
    print("  input: %d 样本（%.2fs，t_max=%d）" % (
        len(audio_long), len(audio_long) / 16000, pipe.t_max))
    assert len(audio_long) + 160 > pipe.t_max, "测试音频未超过切分阈值"

    times = [0.0, 0.0, 0.0]
    t0 = time.perf_counter()
    tgt_sr, out = pipe.pipeline(
        hubert, vits, 0, audio_long, times,
        f0_up_key=0, f0_method="pm",
        file_index=None, index_rate=0.0, if_f0=True, version=2, protect=0.33,
        tgt_sr=TGT_SR, resample_sr=RESAMPLE_SR, rms_mix_rate=0.75,
    )
    dt = time.perf_counter() - t0
    print("  out: %s (%.2fs@48k)，耗时 %.1fs，times=%s" % (
        out.shape, len(out) / tgt_sr, dt, [round(x, 1) for x in times]))
    assert tgt_sr == TGT_SR and out.dtype == np.int16
    assert np.isfinite(out).all() and np.abs(out).max() <= 32767
    expect = len(audio_long) * 3
    assert abs(len(out) - expect) <= 48000 * 2, (
        f"切分拼接样本数 {len(out)} 偏离 {expect}"
    )
    print("  [PASS] 45s 长音频分块处理正常，输出拼接长度合理")
    return out, dt


def test5_perf(dt_3s: float):
    """性能：3s 音频 rmvpe 全流程 < 40s。"""
    print("\n=== 5. 性能（3s rmvpe 全流程 < 40s）===")
    print("  3s 全流程耗时: %.2fs" % dt_3s)
    assert dt_3s < 40.0, f"3s 全流程 {dt_3s:.2f}s 超过 40s 预算"
    print("  [PASS] 性能达标")


def test6_parallel_bitwise(pipe, hubert, vits, audio_long, out_serial, dt_serial):
    """P2：多块并行（RVC_BATCH_PARALLEL=4，默认关闭、显式开启）与串行逐位一致。

    前提：随机源（vits z_p/SineGen 噪声）已在 main() 固定为同一 seed——
    块间完全独立、并行 = 同一代码路径多线程，故整段输出应与串行完全
    相同。并行默认关闭（150s 实测 GPU 批次提交锁争用使其不如串行），
    本用例显式开启验证“并行启用时无数值差异”。
    """
    print("\n=== 6. 多块并行（RVC_BATCH_PARALLEL=4）与串行逐位一致 ===")
    os.environ["RVC_BATCH_PARALLEL"] = "4"
    try:
        times = [0.0, 0.0, 0.0]
        t0 = time.perf_counter()
        tgt_sr, out_par = pipe.pipeline(
            hubert, vits, 0, audio_long, times,
            f0_up_key=0, f0_method="pm",
            file_index=None, index_rate=0.0, if_f0=True, version=2,
            protect=0.33, tgt_sr=TGT_SR, resample_sr=RESAMPLE_SR,
            rms_mix_rate=0.75,
        )
    finally:
        os.environ.pop("RVC_BATCH_PARALLEL", None)
    dt = time.perf_counter() - t0
    same = np.array_equal(out_serial, out_par)
    print("  并行 out %s（%.1fs），串行 %.1fs，逐位一致: %s" % (
        out_par.shape, dt, dt_serial, same))
    assert tgt_sr == TGT_SR and out_par.dtype == np.int16
    assert np.isfinite(out_par).all()
    assert same, "并行输出与串行逐位不一致（块间应完全独立）"
    print("  [PASS] 并行输出与串行逐位一致（%d 样本）" % len(out_par))
    return out_par


def test7_batch_prefetch_bitwise(pipe, hubert, vits, audio_long,
                                 out_serial, dt_serial):
    """P2：多块 hubert 批量预取（encode_batch）与逐块串行整段逐位一致。

    前提：vits 随机源已固定（main 中 seed=123）；batch 路径与逐块 encode
    同 kernel 同参数（maxdiff=0）→ 后续检索/插值/dec 确定性 → 整段输出
    应**逐位一致**。
    """
    print("\n=== 7. P2 多块批量预取（encode_batch）vs 逐块串行整段逐位一致 ===")
    import runtime.pipeline as _rp

    orig = _rp._hubert_batch_ok
    _rp._hubert_batch_ok = lambda: True  # 强制批量预取路径
    try:
        times = [0.0, 0.0, 0.0]
        t0 = time.perf_counter()
        tgt_sr, out_batch = pipe.pipeline(
            hubert, vits, 0, audio_long, times,
            f0_up_key=0, f0_method="pm",
            file_index=None, index_rate=0.0, if_f0=True, version=2,
            protect=0.33, tgt_sr=TGT_SR, resample_sr=RESAMPLE_SR,
            rms_mix_rate=0.75,
        )
    finally:
        _rp._hubert_batch_ok = orig
    dt = time.perf_counter() - t0
    same = np.array_equal(out_serial, out_batch)
    print("  batch out %s（%.1fs），逐块串行 %.1fs，逐位一致: %s" % (
        out_batch.shape, dt, dt_serial, same))
    assert tgt_sr == TGT_SR and out_batch.dtype == np.int16
    assert np.isfinite(out_batch).all()
    assert same, "批量预取输出与逐块串行不一致"
    print("  [PASS] 批量预取输出与逐块串行逐位一致（%d 样本）" % len(out_batch))
    return out_batch


def test8_dec_batch_bitwise(pipe, hubert, vits, audio_long,
                            out_serial, dt_serial):
    """P2：dec 多块批量（RVC_DEC_BATCH_N）与逐块串行整段逐位一致。

    前提：vits 随机源已固定（main seed=123）；批量 dec 的各块输入（z 段/
    相位预推进/噪声）与逐块 infer 逐位相同、GPU 同 kernel 同参数 → 整段
    输出应**逐位一致**。开关强制启用（_dec_batch_ok→True），并关闭 hubert
    批量预取（专注 dec 批量路径；hubert 批量由 test7 覆盖）。
    """
    print("\n=== 8. P2 dec 多块批量（decode_batch）vs 逐块串行整段逐位一致 ===")
    import runtime.pipeline as _rp

    orig_dec = _rp._dec_batch_ok
    orig_hub = _rp._hubert_batch_ok
    _rp._dec_batch_ok = lambda: True
    _rp._hubert_batch_ok = lambda: False
    os.environ["RVC_DEC_BATCH_N"] = "99"  # 全部块一批
    try:
        times = [0.0, 0.0, 0.0]
        t0 = time.perf_counter()
        tgt_sr, out_db = pipe.pipeline(
            hubert, vits, 0, audio_long, times,
            f0_up_key=0, f0_method="pm",
            file_index=None, index_rate=0.0, if_f0=True, version=2,
            protect=0.33, tgt_sr=TGT_SR, resample_sr=RESAMPLE_SR,
            rms_mix_rate=0.75,
        )
    finally:
        _rp._dec_batch_ok = orig_dec
        _rp._hubert_batch_ok = orig_hub
        os.environ.pop("RVC_DEC_BATCH_N", None)
    dt = time.perf_counter() - t0
    same = np.array_equal(out_serial, out_db)
    print("  dec-batch out %s（%.1fs），逐块串行 %.1fs，逐位一致: %s" % (
        out_db.shape, dt, dt_serial, same))
    assert tgt_sr == TGT_SR and out_db.dtype == np.int16
    assert np.isfinite(out_db).all()
    assert same, "dec 批量输出与逐块串行不一致"
    print("  [PASS] dec 批量输出与逐块串行逐位一致（%d 样本）" % len(out_db))
    return out_db


def main():
    print("=== runtime/tests_pipeline.py（T34 pipeline 移植）===")
    for p in (AUDIO_PATH, HUBERT_DIR / "pytorch_model.bin", RMVPE_PATH, VITS_PATH):
        assert os.path.exists(p), f"缺少资产/输入: {p}"

    t0 = time.perf_counter()
    cfg = Config()
    pipe = Pipeline(TGT_SR, cfg)
    assert pipe.t_pad == 16000 and pipe.t_pad_tgt == 48000
    assert pipe.t_max == 656000
    audio16k = normalize_audio(load_audio(str(AUDIO_PATH), 16000))

    hubert = load_hubert_model(str(HUBERT_DIR))
    rmvpe = load_rmvpe(str(RMVPE_PATH))
    vits = load_synthesizer(str(VITS_PATH))
    print("模型加载: %.1fs" % (time.perf_counter() - t0))

    # P2：固定 vits 随机源（z_p/SineGen 噪声 seed=123）——串行/并行对应块
    # 噪声一致，使“并行输出与串行逐位一致”成为可断言的性质（并行本身
    # 不引入任何数值差异，块间独立）。
    _orig_make_noise = SynthesizerTrn._make_noise

    def _fixed_make_noise(self, phone, seed):
        return _orig_make_noise(self, phone, 123)

    SynthesizerTrn._make_noise = _fixed_make_noise

    index = build_tmp_index(hubert, audio16k)

    test1_single_vc(pipe, hubert, vits, audio16k, index)
    _, out_no_idx, dt3s = test2_full_pipeline(
        pipe, hubert, rmvpe, vits, audio16k, index_rate=0.0
    )
    test3_index_blend(
        pipe, hubert, rmvpe, vits, audio16k, index, out_no_idx
    )
    # P2：先强制关闭批量预取（逐块 encode）跑 45s 长音频，得到"真串行"
    # 参考输出；随后恢复批量预取并断言整段逐位一致（test7）。
    import runtime.pipeline as _rp

    _orig_batch_ok = _rp._hubert_batch_ok
    _rp._hubert_batch_ok = lambda: False
    try:
        out_long, dt_long = test4_long_audio_split(pipe, hubert, vits, audio16k)
    finally:
        _rp._hubert_batch_ok = _orig_batch_ok
    audio_long = np.concatenate([audio16k] * 15)  # 与 test4 相同输入
    test6_parallel_bitwise(pipe, hubert, vits, audio_long, out_long, dt_long)
    test7_batch_prefetch_bitwise(
        pipe, hubert, vits, audio_long, out_long, dt_long
    )
    test8_dec_batch_bitwise(pipe, hubert, vits, audio_long, out_long, dt_long)
    test5_perf(dt3s)

    print("\n=== tests_pipeline PASS ===")
    print("总耗时: %.1fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()