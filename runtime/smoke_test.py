#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVC-Vulkan v0.7.0-prealpha smoke test.

L1 (no --model): device probe + DLL load + HuBERT load + RMVPE load +
    example-audio F0 extraction + feature extraction. Prints per-step
    timing and PASS/FAIL. Exit 0 only if all L1 steps pass.

L2 (--model path): full VC inference and wav output. If --model not given,
    prints "L2 skipped: pass --model path/to/model.pth" and exits 0
    (when L1 passed).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import wave
from pathlib import Path

# Support both locations: runtime/smoke_test.py (repo) and smoke_test.py (portable root).
_HERE = Path(__file__).resolve()
if (_HERE.parent / "runtime").is_dir() and (_HERE.parent / "engine").is_dir():
    ROOT = _HERE.parent
else:
    ROOT = _HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INPUT_WAV = Path(os.environ.get("RVC_SMOKE_INPUT", str(ROOT / "examples/minimal/input_5s.wav")))
OUT_WAV = Path(os.environ.get("RVC_SMOKE_OUT", str(ROOT / "outputs/smoke_l2_out.wav")))
SAMPLE_RATE = 16000
SECONDS = 5


def _find_rvc_core_dll() -> Path | None:
    candidates = [
        ROOT / "engine/zig-out/bin/rvc_core.dll",
        ROOT / "engine/zig-out/lib/librvc_core.dll",
        ROOT / "engine/zig-out/bin/librvc_core.dll",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _ensure_input_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 44:
        return path
    import math
    import struct
    n = SAMPLE_RATE * SECONDS
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        for i in range(n):
            v = int(0.2 * 32767 * math.sin(2 * math.pi * 440.0 * i / SAMPLE_RATE))
            wf.writeframes(struct.pack("<h", v))
    return path


def _load_wav_mono_16k(path: Path):
    import numpy as np
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        sw = wf.getsampwidth()
        ch = wf.getnchannels()
        data = wf.readframes(n)
    if sw == 2:
        arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
        arr = (arr - 128.0) / 128.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE:
        # simple linear resample to 16k for smoke
        x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=int(arr.shape[0] * SAMPLE_RATE / sr), endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
        sr = SAMPLE_RATE
    return arr.astype(np.float32), sr


def _run_step(name, fn, results):
    t0 = time.time()
    try:
        out = fn()
        dt = time.time() - t0
        results.append({"step": name, "ok": True, "sec": round(dt, 3), "detail": out})
        print(f"[PASS] {name} ({dt:.3f}s) :: {out}")
        return out
    except Exception as e:
        dt = time.time() - t0
        tb = traceback.format_exc(limit=8)
        results.append({"step": name, "ok": False, "sec": round(dt, 3), "error": f"{type(e).__name__}: {e}", "traceback": tb})
        print(f"[FAIL] {name} ({dt:.3f}s) :: {type(e).__name__}: {e}")
        print(tb)
        raise


def run_l1():
    results = []
    ctx = {}

    def step_device():
        from runtime import backend
        info = backend.device_info()
        ctx["device_info"] = info
        return info
    _run_step("L1.device_probe", step_device, results)

    def step_dll():
        dll = _find_rvc_core_dll()
        if not dll:
            raise FileNotFoundError("rvc_core.dll not found under engine/zig-out/bin")
        ctx["dll"] = str(dll)
        # also try loading via _vulkan
        from runtime import _vulkan
        if hasattr(_vulkan, "get_dll"):
            _vulkan.get_dll()
        elif hasattr(_vulkan, "load_dll"):
            _vulkan.load_dll()
        else:
            # fallback: ensure module import initializes/locates DLL
            _ = _vulkan.dll
        return str(dll)
    _run_step("L1.dll_load", step_dll, results)

    def step_hubert():
        from runtime.models.hubert import load_hubert_model
        model = load_hubert_model(str(ROOT / "assets" / "hubert_base"))
        ctx["hubert"] = model
        return f"loaded hubert from {ROOT / 'assets' / 'hubert_base'}"
    _run_step("L1.hubert_load", step_hubert, results)

    def step_rmvpe():
        from runtime.models.rmvpe import load_rmvpe
        model = load_rmvpe(str(ROOT / "assets" / "rmvpe" / "rmvpe.pt"))
        ctx["rmvpe"] = model
        return f"loaded rmvpe from {ROOT / 'assets' / 'rmvpe' / 'rmvpe.pt'}"
    _run_step("L1.rmvpe_load", step_rmvpe, results)

    def step_f0():
        inp = _ensure_input_wav(INPUT_WAV)
        audio, sr = _load_wav_mono_16k(inp)
        ctx["audio"] = audio
        f0 = ctx["rmvpe"].infer_from_audio(audio, thred=0.03)
        import numpy as np
        f0 = np.asarray(f0)
        ctx["f0"] = f0
        voiced = int((f0 > 0).sum())
        return f"f0_shape={tuple(f0.shape)} voiced={voiced} min={float(f0.min()):.3f} max={float(f0.max()):.3f}"
    _run_step("L1.f0_extract", step_f0, results)

    def step_feat():
        import numpy as np
        audio = ctx["audio"]
        # hubert expects [1,T] float32
        feats = ctx["hubert"].encode(audio[None, :].astype(np.float32), version=2)
        feats = np.asarray(feats)
        ctx["feats"] = feats
        return f"feats_shape={tuple(feats.shape)} dtype={feats.dtype}"
    _run_step("L1.feature_extract", step_feat, results)

    return results, ctx


def run_l2(model_path: str, ctx: dict):
    results = []
    def step_infer():
        inp = _ensure_input_wav(INPUT_WAV)
        from runtime.vc import VC
        from runtime.native_config import Config
        vc = VC(Config())
        load_info = vc.get_vc(str(model_path), 0.33, 0.5)
        if isinstance(load_info, dict) and load_info.get("error"):
            raise RuntimeError(f"get_vc failed: {load_info.get('error')}")
        info, (sr, audio) = vc.vc_single(
            sid=0,
            input_audio_path=str(inp),
            f0_up_key=0,
            f0_method="rmvpe",
            file_index="",
            index_rate=0.0,
            resample_sr=0,
            rms_mix_rate=0.25,
            protect=0.33,
        )
        OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
        try:
            import soundfile as sf
            sf.write(str(OUT_WAV), audio, sr)
        except Exception:
            import numpy as np
            arr = np.asarray(audio)
            if arr.dtype != np.int16:
                arr = (np.clip(arr, -1.0, 1.0) * 32767).astype(np.int16)
            with wave.open(str(OUT_WAV), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sr))
                wf.writeframes(arr.tobytes())
        # sound check
        import numpy as np
        arr = np.asarray(audio).astype(np.float32).flatten()
        if arr.size and arr.max() > 1.5:
            arr = arr / 32768.0
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        return f"info={info} sr={sr} out={OUT_WAV} peak={peak:.4f} rms={rms:.4f}"
    _run_step("L2.vc_infer", step_infer, results)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("RVC_SMOKE_MODEL", ""), help="model .pth path for L2 full inference")
    args = ap.parse_args()

    print("=== RVC-Vulkan smoke_test v0.7.0-prealpha ===")
    print(f"root: {ROOT}")
    t0 = time.time()
    try:
        l1_results, ctx = run_l1()
    except Exception:
        print(f"RESULT: L1 FAIL (see failed step above)")
        print(f"TOTAL_SEC: {round(time.time()-t0,3)}")
        return 2

    print("L1: PASS")
    model = (args.model or "").strip()
    if not model:
        print("L2 skipped: pass --model path/to/model.pth")
        print(f"TOTAL_SEC: {round(time.time()-t0,3)}")
        return 0

    model_path = Path(model)
    if not model_path.is_absolute():
        model_path = (ROOT / model_path).resolve()
    if not model_path.exists():
        print(f"[FAIL] L2.model: model not found: {model_path}")
        print("RESULT: L2 FAIL")
        print(f"TOTAL_SEC: {round(time.time()-t0,3)}")
        return 2

    try:
        run_l2(str(model_path), ctx)
    except Exception:
        print("RESULT: L2 FAIL (L1 PASS)")
        print(f"TOTAL_SEC: {round(time.time()-t0,3)}")
        return 2

    print("L2: PASS")
    print(f"TOTAL_SEC: {round(time.time()-t0,3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
