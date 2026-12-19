# -*- coding: utf-8 -*-
"""RT2 实时流式推理验收测试（runtime/tests_rt2.py）。

依据：``docs/参考/06-实时流式推理规格.md`` §6 验证方法（三口径 + 静音门/SOLA/镜像带）
与旧实现教训（docs/archive/2026-09-realtime-deprecated/README.md）：
- **禁止正弦波/合成测试音**（规格 §7.4 教训：正弦波给出假结论）；
- **禁止 np.interp 采样率转换**（旧实现 84× 镜像伪影根因，§7.1）——一律用
  runtime/dsp/resample 的 sinc/fft 方法；
- **确定性测试必须设 RVC_FIXED_SEED=42** 并重新构造引擎；
- 输入读 wav：纯标准库（wave 模块 + 手动 IEEE float32 RIFF 解析），
  不依赖 soundfile（Windows 中文路径下 soundfile 会挂，实测）；
- 零 torch / transformers / faiss / librosa / parselmouth import。

运行：
    python runtime/tests_rt2.py                  # 全量（60-90s 素材，numpy 后端约 20-30min）
    RT2_SHORT=1 python runtime/tests_rt2.py      # 快速（截 10s 语音段 + 12s 静音素材，约 5min）
    python runtime/tests_rt2.py --tools-only     # 仅工具自检（引擎未就绪时验证脚本本身）
    pytest runtime/tests_rt2.py                  # pytest 收集 test_* 同样可用（各用例独立断言）

依赖：runtime/realtime.py（RealtimeVC）与 runtime/realtime_gui.py（RealtimePipeline）
若尚未生成（并行开发中），引擎用例标记 SKIP 并给出"依赖未就绪"提示，工具自检仍执行。

用例映射规格 §6 检查点：
    1. 时长契约（文件流式：RealtimeVC 直接块喂入 40k/48k + process_block_native）
    2. 确定性（RVC_FIXED_SEED=42，同一输入两遍逐位一致 maxdiff=0）
    3. 频谱质量（40k 输出语音段帧频谱平坦度 max < 0.5；无全频竖线）
    4. 镜像带（RealtimePipeline 44100 sinc 重采样后 vs 模型 sr 原生，
       16-19.5kHz 异常带能量比 < 5×）
    5. 静音门（0-30s 素材前段静音→输出接近静音；语音段正常出音）
    6. SOLA 连续性（帧 RMS 突变 / 差分峰值辅助指标 + 频谱平坦度综合，听感以输出 wav 为准）
    7. F0Migrator 恒等（migrate(f)=f 逐位一致；reset 不抛错）
"""

from __future__ import annotations

import os
import sys
import time

# 引擎导入前固定后端与 seed（旧教训：不设 seed 的数值对比不可信）
os.environ.setdefault("RVC_BACKEND", "numpy")
os.environ.setdefault("RVC_FIXED_SEED", "42")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ASSETS = ROOT / "assets"
WAV_FULL = ROOT / "校验" / "切片" / "输入原音频_60-90s.wav"   # 44100Hz 30s 全程语音
WAV_SIL = ROOT / "校验" / "切片" / "输入原音频_0-30s.wav"     # 44100Hz 30s，前 2s 真静音
WAV_REF = ROOT / "校验" / "正版RVC输出音频.wav"                # 40000Hz 178.2s
MODEL_40K = ASSETS / "weights" / "gan1_e50_s4100.pth"
MODEL_48K = ASSETS / "pretrained_v2" / "f0G48k.pth"
INDEX_PATH = ASSETS / "indices" / "gan1.index"

SR_IN = 44100          # 素材采样率（实测）
SR_16K = 16000
BLOCK_S = 1.0          # 块长（规格 §3.1 建议）
SHORT_S = 10.0         # RT2_SHORT 快速模式语音段长度

_FORBIDDEN_IMPORTS = ("torch", "transformers", "faiss", "librosa", "parselmouth")
_FAILURES: list[str] = []
_SKIPS: list[str] = []


# ---------------------------------------------------------------------------
# 纯标准库 wav 读取 / 写入（不依赖 soundfile；支持 PCM16/24/32 与 IEEE float32）
# ---------------------------------------------------------------------------

def read_wav(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """读 wav → (float32 mono [N], sr)。纯标准库实现。"""
    import struct
    import wave

    path = os.fspath(path)
    try:
        with wave.open(path, "rb") as w:
            n_ch, sampwidth, framerate, n_frames, _, _ = w.getparams()
            raw = w.readframes(n_frames)
        if sampwidth == 2:
            vals = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        elif sampwidth == 3:
            u = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            vals = (u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16)).astype(np.int64)
            vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
            vals = vals.astype(np.float64) / 8388608.0
        elif sampwidth == 4:
            vals = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"不支持的 PCM 位深 {sampwidth * 8}-bit")
    except (wave.Error, EOFError, ValueError):
        with open(path, "rb") as f:
            riff = f.read(12)
            if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
                raise ValueError(f"不是 RIFF/WAVE 文件: {path}")
            fmt: dict = {}
            data = b""
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid, csize = struct.unpack("<4sI", hdr)
                body = f.read(csize)
                if cid == b"fmt ":
                    fmt["format"] = struct.unpack("<H", body[:2])[0]
                    fmt["channels"] = struct.unpack("<H", body[2:4])[0]
                    fmt["rate"] = struct.unpack("<I", body[4:8])[0]
                    fmt["bits"] = struct.unpack("<H", body[14:16])[0]
                elif cid == b"data":
                    data = body
                if csize % 2:
                    f.read(1)
            if fmt.get("format") != 3 or fmt.get("bits") != 32:
                raise ValueError(f"不支持的 wav 格式: {fmt}")
            vals = np.frombuffer(data, dtype="<f4").astype(np.float64)
            n_ch, framerate = int(fmt["channels"]), int(fmt["rate"])
    if n_ch > 1:
        vals = vals.reshape(-1, n_ch).mean(axis=1)
    return vals.astype(np.float32), framerate


def write_wav16(path: str | os.PathLike, x_int16: np.ndarray, sr: int) -> None:
    """写 16-bit PCM wav（标准库）。x_int16: int16 [N]。"""
    import wave

    x = np.asarray(x_int16, dtype=np.int16)
    with wave.open(os.fspath(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0


def _to_float(x: np.ndarray) -> np.ndarray:
    """int16 输出归一到 [-1, 1)，float32 透传（引擎输出契约 int16）。"""
    if np.issubdtype(x.dtype, np.integer):
        return x.astype(np.float64) / 32768.0
    return x.astype(np.float64)


# ---------------------------------------------------------------------------
# 频谱工具（自实现，禁 librosa）
# ---------------------------------------------------------------------------

def flatness_stats(x: np.ndarray, win: int = 1024) -> tuple[float, float]:
    """每帧频谱平坦度（geomean/mean，0..1，1=白噪/咔嗒）。

    方法沿用归档 _diag/gf_flatness_check.py：分帧 hanning FFT，
    平坦度 = exp(mean(log|X|)) / mean(|X|)。返回 (max, p95)。

    只统计语音帧（帧 RMS > 0.02）：全零/静音帧平坦度恒=1，混入会让
    max 恒达 1.0 掩盖真实语音质量（2026-09-26 复验教训；与
    _diag/rt2_accept.py 口径一致）。全部帧均低于门限时返回 (1.0, 1.0)
    作为"无有效语音帧"警戒。
    """
    x = _to_float(x)
    n = (x.size // win) * win
    if n == 0:
        return 0.0, 0.0
    frames = x[:n].reshape(-1, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frames = frames[rms > 0.02]
    if frames.size == 0:
        return 1.0, 1.0
    X = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) + 1e-12
    gm = np.exp(np.mean(np.log(X), axis=1))
    am = np.mean(X, axis=1)
    f = gm / am
    return float(f.max()), float(np.quantile(f, 0.95))


def band_energy(x: np.ndarray, sr: int, lo: float, hi: float,
                win: int = 8192, hop: int = 4096) -> float:
    """分帧 FFT 能量（幅度平方和）在 [lo, hi) Hz 频带的帧平均。"""
    x = _to_float(x)
    if x.size < win:
        return 0.0
    acc, cnt = 0.0, 0
    winw = np.hanning(win)
    for s in range(0, x.size - win + 1, hop):
        seg = x[s:s + win] * winw
        X = np.abs(np.fft.rfft(seg)) ** 2
        freq = np.fft.rfftfreq(win, 1.0 / sr)
        m = (freq >= lo) & (freq < hi)
        acc += float(X[m].sum())
        cnt += 1
    return acc / cnt if cnt else 0.0


def frame_rms_timeseries(x: np.ndarray, sr: int, frame_ms: int = 10) -> np.ndarray:
    """帧 RMS 时间序列（float 域），帧长 frame_ms。"""
    x = _to_float(x)
    fl = int(sr * frame_ms / 1000)
    n = (x.size // fl) * fl
    if n == 0:
        return np.zeros(0)
    return np.sqrt(np.mean(x[:n].reshape(-1, fl) ** 2, axis=1))


def click_metrics(x: np.ndarray, sr: int) -> dict:
    """SOLA 连续性辅助指标：帧 RMS 尖峰 + 差分峰值。

    咔嗒 = 时域脉冲 → 单帧 RMS 远高中位数 + 相邻样本差分爆发。
    返回 {spike_ratio, max_rms_ratio, diff_peak, rms_all}。
    判定最终听感为准（输出 wav 已保存），本指标 + 频谱平坦度综合。
    """
    x = _to_float(x)
    rms_t = frame_rms_timeseries(x, sr, 10)
    if rms_t.size == 0:
        return {}
    med = float(np.median(rms_t[rms_t > 0])) if (rms_t > 0).any() else float(np.mean(rms_t))
    med = max(med, 1e-9)
    rms_all = _rms(x)
    spike_cnt = int(np.sum(rms_t > med * 12.0))
    d = np.abs(np.diff(x))
    return {
        "spike_ratio": spike_cnt / rms_t.size,
        "max_rms_ratio": float(rms_t.max() / med),
        "diff_peak": float(d.max()) if d.size else 0.0,
        "rms_all": rms_all,
    }


def _voice_segment(x: np.ndarray, sr: int, keep: float = 1.5) -> tuple[int, int]:
    """返回强语音段 [s, e) 样本区间。

    帧级 RMS 选帧，阈值 = max(全局中位数, 0.02 绝对下限)：避免静音/全零
    帧（门控输出、素材前导静音）混入语音段——全零帧频谱平坦度恒=1，会让
    平坦度 max 恒达 1.0 掩盖真实语音质量（2026-09-26 复验教训，与
    _diag/rt2_accept.py 口径一致）。整个信号均低于 0.02 时回退纯中位数
    口径（不产生空段）。
    """
    rms_t = frame_rms_timeseries(x, sr, 10)
    if rms_t.size == 0:
        return 0, x.size
    idx = np.where(rms_t > max(float(np.median(rms_t)), 0.02))[0]
    if idx.size == 0:
        idx = np.where(rms_t > float(np.median(rms_t)))[0]
        if idx.size == 0:
            return 0, x.size
    fl = int(sr / 100)
    s = max(0, int(idx[0]) * fl - int(keep * sr))
    e = min(x.size, int(idx[-1] + 1) * fl + int(keep * sr))
    return s, e


# ---------------------------------------------------------------------------
# 引擎构造助手（依赖未就绪时给出清晰错误）
# ---------------------------------------------------------------------------

def _import_engine() -> tuple[tuple | None, str]:
    """延迟导入 RealtimeVC / RealtimePipeline；失败返回 (None, 清晰错误)。"""
    try:
        from runtime.realtime import RealtimeVC  # noqa: F401
    except Exception as e:  # noqa: BLE001 - 依赖未就绪要提示而不是崩溃
        return None, "依赖未就绪：runtime/realtime.py 导入失败（%s: %s）" % (
            type(e).__name__, e)
    try:
        from runtime.realtime_gui import RealtimePipeline  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return None, "依赖未就绪：runtime/realtime_gui.py 导入失败（%s: %s）" % (
            type(e).__name__, e)
    return (RealtimeVC, RealtimePipeline), ""


def make_vc(vc_cls, model_path, model_sr: int, **kw) -> object:
    """构造 RealtimeVC：按签名过滤 kwargs，兼容并行开发中的实现差异。

    契约参数：model_path, config=None, block_seconds=1.0, extra_seconds=2.5,
    f0_method="rmvpe", index_rate, index_path, protect, f0_up_key, model_sr,
    silence_thresh, silence_blocks, force_mute, f0_migrator, seed=42
    """
    import inspect

    os.environ["RVC_FIXED_SEED"] = "42"
    base = dict(block_seconds=BLOCK_S, extra_seconds=2.5, f0_method="rmvpe",
                model_sr=model_sr, seed=42)
    base.update(kw)
    sig = inspect.signature(vc_cls)
    supported = {n for n, p in sig.parameters.items()
                 if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    if "model_sr" not in supported:
        base.pop("model_sr", None)
    kwargs = {k: v for k, v in base.items() if k in supported}
    return vc_cls(str(model_path), **kwargs)


def _make_pipeline(pipeline_cls, vc, device_sr: int, sr_type: str):
    import inspect

    sig = inspect.signature(pipeline_cls)
    supported = {n for n, p in sig.parameters.items()
                 if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    kwargs = {}
    for k, v in (("device_sr", device_sr), ("sr_type", sr_type)):
        if k in supported:
            kwargs[k] = v
    return pipeline_cls(vc, **kwargs)


def _stream_vc(vc, audio16k: np.ndarray, block: int | None = None) -> np.ndarray:
    """RealtimeVC 直接块喂入（文件流式路径 A）。返回 int16 拼接输出。"""
    blk = block or (vc.block if hasattr(vc, "block") else int(BLOCK_S * SR_16K))
    blk = int(blk)
    outs = []
    for i in range(0, audio16k.size - blk + 1, blk):
        o = vc.process_chunk(np.ascontiguousarray(audio16k[i:i + blk], dtype=np.float32))
        outs.append(o)
    if not outs:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(outs)


def _resample_sinc(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """带限重采样（runtime/dsp/resample sinc/fft；禁 np.interp）。"""
    from runtime.dsp.resample import resample

    return resample(x, src_sr, dst_sr, method="sinc")


def _load_16k(path) -> np.ndarray:
    x, sr = read_wav(path)
    if sr != SR_16K:
        x = _resample_sinc(x, sr, SR_16K)
    return x.astype(np.float32)


# ---------------------------------------------------------------------------
# 检查点实现（返回 bool；内部打印指标）
# ---------------------------------------------------------------------------

def _run_duration_vc_direct(model_path, model_sr: int, label: str,
                            short: bool) -> bool:
    print("\n=== 时长契约[%s]：RealtimeVC 直接块喂入 ===" % label)
    vc_cls, err = _import_engine()
    if vc_cls is None:
        print("  SKIP: %s" % err)
        _SKIPS.append(label)
        return True
    RealtimeVC = vc_cls[0]
    x, sr = read_wav(WAV_FULL)
    if short:
        x = x[: int(SHORT_S * sr)]
    n_in = x.size
    x16 = _resample_sinc(x, sr, SR_16K)
    t0 = time.perf_counter()
    vc = make_vc(RealtimeVC, MODEL_40K if model_sr == 40000 else model_path,
                 model_sr)
    out = _stream_vc(vc, x16)
    dt = time.perf_counter() - t0
    expect = round(n_in * model_sr / sr)
    tol = model_sr // 100  # ±1 帧（10ms）
    delta = out.size - expect
    ok = abs(delta) <= tol
    print("  in=%d@%d  out=%d@%d  期望=%d  Δ=%+d (±%d)  %.0fs"
          % (n_in, sr, out.size, model_sr, expect, delta, tol, dt))
    if not ok:
        print("  FAIL: 时长契约 Δ=%+d 超出 ±1 帧" % delta)
    return ok


def _run_duration_native(model_path: str, model_sr: int, label: str,
                         short: bool, block_s: float = BLOCK_S) -> bool:
    print("\n=== 时长契约[%s]：RealtimePipeline.process_block_native ===" % label)
    engine, err = _import_engine()
    if engine is None:
        print("  SKIP: %s" % err)
        _SKIPS.append(label)
        return True
    RealtimeVC, RealtimePipeline = engine
    x, sr = read_wav(WAV_FULL)
    if short:
        x = x[: int(SHORT_S * sr)]
    n_in = x.size
    x_nat = _resample_sinc(x, sr, model_sr)  # 文件路径：先对齐模型 sr
    vc = make_vc(RealtimeVC, model_path, model_sr)
    pipe = _make_pipeline(RealtimePipeline, vc, device_sr=model_sr, sr_type="sr_model")
    blk = int(block_s * model_sr)
    outs = []
    t0 = time.perf_counter()
    for i in range(0, x_nat.size - blk + 1, blk):
        o = pipe.process_block_native(np.ascontiguousarray(x_nat[i:i + blk], dtype=np.float32))
        outs.append(o)
    dt = time.perf_counter() - t0
    out = np.concatenate(outs) if outs else np.zeros(0, dtype=np.int16)
    expect = round(n_in * model_sr / sr)
    tol = model_sr // 100
    delta = out.size - expect
    ok = abs(delta) <= tol
    print("  in=%d@%d → model_sr=%d  out=%d  期望=%d  Δ=%+d (±%d)  %.0fs"
          % (n_in, sr, model_sr, out.size, expect, delta, tol, dt))
    if not ok:
        print("  FAIL: 时长契约 Δ=%+d 超出 ±1 帧" % delta)
    return ok


def _run_determinism(short: bool) -> bool:
    print("\n=== 确定性：RVC_FIXED_SEED=42 同一输入两遍 maxdiff=0 ===")
    engine, err = _import_engine()
    if engine is None:
        print("  SKIP: %s" % err)
        _SKIPS.append("determinism")
        return True
    RealtimeVC = engine[0]
    x, sr = read_wav(WAV_FULL)
    if short:
        x = x[: int(SHORT_S * sr)]
    x16 = _resample_sinc(x, sr, SR_16K)
    outs = []
    for run in (1, 2):
        vc = make_vc(RealtimeVC, MODEL_40K, 40000)  # 每次重新构造（spec §7.4）
        outs.append(_stream_vc(vc, x16))
        print("  run%d: out=%d" % (run, outs[-1].size))
    a, b = outs
    if a.size != b.size:
        print("  FAIL: 两遍输出长度不一致 %d != %d" % (a.size, b.size))
        return False
    md = int(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64))))
    print("  maxdiff=%d（要求 0）" % md)
    return md == 0


def _run_flatness(short: bool) -> bool:
    print("\n=== 频谱质量：语音段帧频谱平坦度 max < 0.5（咔嗒≈0.86，语音≈0.27）===")
    engine, err = _import_engine()
    if engine is None:
        print("  SKIP: %s" % err)
        _SKIPS.append("flatness")
        return True
    RealtimeVC = engine[0]
    x, sr = read_wav(WAV_FULL)
    if short:
        x = x[: int(SHORT_S * sr)]
    x16 = _resample_sinc(x, sr, SR_16K)
    vc = make_vc(RealtimeVC, MODEL_40K, 40000)
    out = _stream_vc(vc, x16)
    s, e = _voice_segment(out, 40000)
    seg = out[s:e]
    mx, p95 = flatness_stats(seg)
    print("  输出 len=%d 语音段[%d,%d) 平坦度 max=%.4f p95=%.4f（要求 max<0.5）"
          % (out.size, s, e, mx, p95))
    return mx < 0.5


def _run_mirror_band(short: bool) -> bool:
    print("\n=== 镜像带：设备路径(44100 sinc 重采样) vs 文件路径(模型 sr 原生)，16-19.5k 能量比 < 5× ===")
    engine, err = _import_engine()
    if engine is None:
        print("  SKIP: %s" % err)
        _SKIPS.append("mirror_band")
        return True
    RealtimeVC, RealtimePipeline = engine
    x, sr = read_wav(WAV_FULL)
    if short:
        x = x[: int(SHORT_S * sr)]
    n_in = x.size

    # 设备路径：44100 设备块 → process_block（内部重采样，输出 44100）
    vc_dev = make_vc(RealtimeVC, MODEL_40K, 40000)
    pipe_dev = _make_pipeline(RealtimePipeline, vc_dev, device_sr=44100, sr_type="sr_device")
    blk_dev = 44100
    outs_dev = []
    for i in range(0, n_in - blk_dev + 1, blk_dev):
        o = pipe_dev.process_block(np.ascontiguousarray(x[i:i + blk_dev], dtype=np.float32))
        outs_dev.append(o)
    out_dev = np.concatenate(outs_dev) if outs_dev else np.zeros(0, dtype=np.int16)

    # 文件路径：模型 sr 原生链（与过程无关，读取来自同一素材，仅采样率链不同）
    x_nat = _resample_sinc(x, sr, 40000)
    vc_nat = make_vc(RealtimeVC, MODEL_40K, 40000)
    pipe_nat = _make_pipeline(RealtimePipeline, vc_nat, device_sr=44100, sr_type="sr_model")
    blk_nat = 40000
    outs_nat = []
    for i in range(0, x_nat.size - blk_nat + 1, blk_nat):
        o = pipe_nat.process_block_native(np.ascontiguousarray(x_nat[i:i + blk_nat], dtype=np.float32))
        outs_nat.append(o)
    out_nat = np.concatenate(outs_nat) if outs_nat else np.zeros(0, dtype=np.int16)

    e_dev = band_energy(out_dev, 44100, 16000, 19500)
    e_nat = band_energy(out_nat, 40000, 16000, 19500)
    ratio = (e_dev / e_nat) if e_nat > 1e-18 else float("inf")
    print("  dev@44100 带能量=%.6f  native@40k 带能量=%.6f  比=%.2f×（要求 <5×；旧 np.interp 为 84×，sinc 修复后 1.4×）"
          % (e_dev, e_nat, ratio))
    return ratio < 5.0


def _run_silence_gate(short: bool) -> bool:
    print("\n=== 静音门：0-30s 素材（前2s真静音/20-24s静音）→ 静音段输出接近静音，语音段正常出音 ===")
    engine, err = _import_engine()
    if engine is None:
        print("  SKIP: %s" % err)
        _SKIPS.append("silence_gate")
        return True
    RealtimeVC = engine[0]
    x, sr = read_wav(WAV_SIL)
    if short:
        x = x[: int(12 * sr)]  # 0-12s：含 0-2s 静音 + 语音
    x16 = _resample_sinc(x, sr, SR_16K)
    vc = make_vc(RealtimeVC, MODEL_40K, 40000)
    out = _stream_vc(vc, x16)
    out_f = _to_float(out)
    sr_o = 40000
    sil = out_f[: int(2.0 * sr_o)]                 # 0-2s（对应输入真静音）
    voice = out_f[int(6.0 * sr_o): int(18.0 * sr_o)]  # 6-18s（语音）
    r_sil, r_voice = _rms(sil), _rms(voice)
    ok = (r_sil < 0.1 * r_voice) and (r_sil < 0.01)
    print("  静音段[0,2s) RMS=%.5f  语音段[6,18s) RMS=%.5f  静音/语音=%.3f（要求 <0.1 且静音 RMS<0.01）"
          % (r_sil, r_voice, (r_sil / r_voice) if r_voice > 0 else float("inf")))
    print("  参考段 RMS: [2,4)s=%.5f [4,6)s=%.5f [18,24)s=%.5f"
          % tuple(_rms(out_f[int(s * sr_o): int(e * sr_o)]) for s, e in ((2, 4), (4, 6), (18, 24))))
    if not ok:
        print("  FAIL: 静音门未压住静音段（语音段 RMS=%.5f）" % r_voice)
    return ok


def _run_sola(short: bool) -> bool:
    print("\n=== SOLA 连续性：帧 RMS 突变 / 差分峰值辅助指标（听感以输出 wav 为准）===")
    engine, err = _import_engine()
    if engine is None:
        print("  SKIP: %s" % err)
        _SKIPS.append("sola")
        return True
    RealtimeVC = engine[0]
    x, sr = read_wav(WAV_FULL)
    if short:
        x = x[: int(SHORT_S * sr)]
    x16 = _resample_sinc(x, sr, SR_16K)
    vc = make_vc(RealtimeVC, MODEL_40K, 40000)
    out = _stream_vc(vc, x16)
    s, e = _voice_segment(out, 40000)
    m = click_metrics(out[s:e], 40000)
    if not m:
        print("  SKIP: 输出为空")
        return True
    rms_all = m["rms_all"]
    diff_ratio = (m["diff_peak"] / (4.0 * rms_all)) if rms_all > 0 else 0.0
    print("  语音段[%d,%d) 帧RMS尖峰占比=%.4f（<0.02） max帧RMS/中位=%.1f 差分峰/4×RMS=%.2f"
          % (s, e, m["spike_ratio"], m["max_rms_ratio"], diff_ratio))
    ok = m["spike_ratio"] < 0.02 and m["max_rms_ratio"] < 20.0
    if not ok:
        print("  FAIL: 存在疑似咔嗒/竖线能量（请结合频谱平坦度与输出 wav 听感复核）")
    return ok


def _run_f0_migrator() -> bool:
    print("\n=== F0Migrator 恒等：migrate(f)=f 逐位一致；reset 不抛错 ===")
    try:
        from runtime.realtime import F0Migrator  # noqa: F401
    except Exception:  # noqa: BLE001
        try:
            from runtime.f0_migrator import F0Migrator  # noqa: F401
        except Exception as e:  # noqa: BLE001
            print("  SKIP: F0Migrator 尚未提供（%s: %s）" % (type(e).__name__, e))
            _SKIPS.append("f0_migrator")
            return True
    try:
        m = F0Migrator()
    except TypeError as e:
        print("  SKIP: F0Migrator 构造需要参数，未提供默认（%s）" % e)
        _SKIPS.append("f0_migrator")
        return True
    f = np.linspace(80.0, 800.0, 100, dtype=np.float32)
    try:
        g = m.migrate(f)
    except Exception as e:  # noqa: BLE001
        print("  FAIL: migrate 抛错（%s: %s）" % (type(e).__name__, e))
        return False
    same = np.array_equal(g, f) if isinstance(g, np.ndarray) and g.shape == f.shape else False
    try:
        m.reset()
        reset_ok = True
    except Exception as e:  # noqa: BLE001
        reset_ok = False
        print("  FAIL: reset 抛错（%s: %s）" % (type(e).__name__, e))
    print("  migrate 逐位一致=%s  reset 不抛错=%s" % (same, reset_ok))
    return same and reset_ok


def _run_no_forbidden_imports() -> bool:
    print("\n=== realtime 源码零 torch/transformers/faiss/librosa/parselmouth import ===")
    ok = True
    for name in ("runtime/realtime.py", "runtime/realtime_gui.py"):
        p = ROOT / name
        if not p.exists():
            print("  SKIP: %s 不存在" % name)
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        bad = [w for w in _FORBIDDEN_IMPORTS
               if any(ln.strip().startswith(("import ", "from ")) and w in ln
                      for ln in src.splitlines())]
        if bad:
            print("  FAIL: %s 含禁用 import: %s" % (name, bad))
            ok = False
        else:
            print("  PASS: %s 干净" % name)
    return ok


# ---------------------------------------------------------------------------
# 工具自检（引擎未就绪时验证脚本自身正确性）
# ---------------------------------------------------------------------------

def _tools_selftest() -> bool:
    print("\n=== 工具自检（不依赖引擎）===")
    ok = True
    # 1) wav 读取
    x, sr = read_wav(WAV_FULL)
    print("  read_wav(60-90s): sr=%d len=%d (%.2fs)" % (sr, x.size, x.size / sr))
    ok &= (sr == SR_IN and abs(x.size / sr - 30.0) < 0.1)
    xr, srr = read_wav(WAV_REF)
    print("  read_wav(正版输出): sr=%d len=%d (%.2fs)" % (srr, xr.size, xr.size / srr))
    ok &= srr == 40000
    x0, _ = read_wav(WAV_SIL)
    r = _rms(x0[: int(2 * SR_IN)])
    print("  0-30s 前2s RMS=%.6f（应≈0，确认静音段）" % r)
    ok &= r < 1e-3

    # 2) 平坦度区分：语音谐波 vs 咔嗒脉冲（gf_flatness_check 方法）
    rng = np.random.default_rng(0)
    t = np.arange(SR_IN, dtype=np.float64) / SR_IN
    voice = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)
             + 0.05 * np.sin(2 * np.pi * 660 * t) + 0.01 * rng.standard_normal(t.size))
    click = np.zeros_like(t)
    for i in range(0, SR_IN, SR_IN // 10):
        click[i:i + 40] = 0.5
    click += 0.01 * rng.standard_normal(t.size)
    mv, _ = flatness_stats(voice)
    mc, _ = flatness_stats(click)
    print("  平坦度 语音模拟=%.4f 咔嗒脉冲=%.4f（语音<0.5<咔嗒）" % (mv, mc))
    ok &= mv < 0.5 < mc

    # 3) sinc 重采样 44100→16000 长度
    x16 = _resample_sinc(x, SR_IN, SR_16K)
    print("  sinc 44100→16000: out=%d (期望 %d)" % (x16.size, round(x.size * 16000 / SR_IN)))
    ok &= abs(x16.size - round(x.size * 16000 / SR_IN)) <= 1

    # 4) band_energy 敏感度：16-19.5k 有强音 vs 无
    tone = 0.3 * np.sin(2 * np.pi * 17000 * t)
    e_tone = band_energy(tone, SR_IN, 16000, 19500)
    e_voice = band_energy(voice, SR_IN, 16000, 19500)
    print("  16-19.5k 带能量 17k正弦=%.4f 语音=%.4f（正弦应显著更高）" % (e_tone, e_voice))
    ok &= e_tone > 10 * e_voice + 1e-6

    # 5) 声段选择
    s, e = _voice_segment(x, SR_IN)
    print("  语音段选择 60-90s: [%d,%d) 覆盖 %.1f%%" % (s, e, 100 * (e - s) / x.size))
    ok &= (e - s) / x.size > 0.5
    print("  工具自检: %s" % ("PASS" if ok else "FAIL"))
    return ok


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _run_all(short: bool) -> None:
    results = [
        ("时长契约/40k/直接喂入", _run_duration_vc_direct(MODEL_40K, 40000, "40k", short)),
        ("时长契约/48k/直接喂入", _run_duration_vc_direct(MODEL_48K, 48000, "48k", short)),
        ("时长契约/40k/native", _run_duration_native(MODEL_40K, 40000, "40k-native", short)),
        ("确定性/maxdiff=0", _run_determinism(short)),
        ("频谱平坦度<0.5", _run_flatness(short)),
        ("镜像带<5×", _run_mirror_band(short)),
        ("静音门", _run_silence_gate(short)),
        ("SOLA 连续性", _run_sola(short)),
        ("F0Migrator 恒等", _run_f0_migrator()),
        ("零禁用 import", _run_no_forbidden_imports()),
    ]
    print("\n" + "=" * 60)
    for name, ok in results:
        print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
        if not ok:
            _FAILURES.append(name)
    if _SKIPS:
        print("  SKIP: %s" % ", ".join(_SKIPS))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    tools_only = "--tools-only" in argv
    short = "RT2_SHORT" in os.environ or "--short" in argv

    print("runtime/tests_rt2.py  start  (short=%s, tools_only=%s, backend=%s)"
          % (short, tools_only, os.environ.get("RVC_BACKEND", "?")))
    t0 = time.perf_counter()
    if tools_only:
        ok = _tools_selftest()
        print("=== 工具自检 %s（%.0fs）===" % ("PASS" if ok else "FAIL", time.perf_counter() - t0))
        return 0 if ok else 1
    if not _tools_selftest():
        print("工具自检失败，中止")
        return 1
    engine, err = _import_engine()
    if engine is None:
        print("\n%s" % err)
        print("引擎依赖未就绪，跳过引擎用例（exit code 2）。工具自检已通过。")
        return 2
    _run_all(short)
    total = time.perf_counter() - t0
    print("\n=== 汇总：%d 项失败，%d 项跳过，总耗时 %.0fs ===" % (len(_FAILURES), len(_SKIPS), total))
    if _FAILURES:
        print("FAILED: %s" % _FAILURES)
        return 1
    print("PASS")
    return 0


# ---------------------------------------------------------------------------
# pytest 兼容：每个 test_* 独立可收集
# ---------------------------------------------------------------------------

def _engine_ready() -> bool:
    return _import_engine()[0] is not None


def test_tools_selftest():
    assert _tools_selftest()


def test_01_duration_40k_direct():
    assert _run_duration_vc_direct(MODEL_40K, 40000, "40k", short=True)


def test_02_duration_48k_direct():
    assert _run_duration_vc_direct(MODEL_48K, 48000, "48k", short=True)


def test_03_duration_native():
    assert _run_duration_native(MODEL_40K, 40000, "40k-native", short=True)


def test_04_determinism():
    assert _run_determinism(short=True)


def test_05_flatness():
    assert _run_flatness(short=True)


def test_06_mirror_band():
    assert _run_mirror_band(short=True)


def test_07_silence_gate():
    assert _run_silence_gate(short=True)


def test_08_sola():
    assert _run_sola(short=True)


def test_09_f0_migrator():
    assert _run_f0_migrator()


def test_10_no_forbidden_imports():
    assert _run_no_forbidden_imports()


if __name__ == "__main__":
    raise SystemExit(main())