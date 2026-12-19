# -*- coding: utf-8 -*-
"""轻量实时音域适配（numpy-only，无 torch 依赖）。

用于推理时对 F0（Hz）做音域适配：保持音色链路不变，仅在 log2 域平移/限幅。
默认不启用（mode="off"）时不改变输入。
"""

from __future__ import annotations

import numpy as np


def _voiced_mask(f0: np.ndarray) -> np.ndarray:
    f0 = np.asarray(f0)
    return np.isfinite(f0) & (f0 > 0)


def _log2_shift_hz(f0: np.ndarray, semitones: float) -> np.ndarray:
    """对有声帧在 log2 域做半音平移，unvoiced(<=0/非有限)保持 0。"""
    out = np.asarray(f0, dtype=np.float64).copy()
    v = _voiced_mask(out)
    if not v.any():
        return out.astype(np.float32)
    shift = float(semitones)
    if shift == 0.0:
        return out.astype(np.float32)
    out[v] = out[v] * (2.0 ** (shift / 12.0))
    return out.astype(np.float32)


def parse_range_adapt_json(value):
    """解析 --range-adapt JSON 字符串。None/"" 返回 None；无效 JSON 抛 ValueError。"""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    text = str(value).strip()
    if not text:
        return None
    import json as _json

    try:
        obj = _json.loads(text)
    except Exception as e:
        raise ValueError(
            'Invalid --range-adapt JSON: %s. Example: \'{"mode":"median_align","target_median_hz":220}\'' % e
        ) from e
    if not isinstance(obj, dict):
        raise ValueError("--range-adapt must be a JSON object (dict)")
    return obj


def adapt_f0(
    f0_hz,
    *,
    semitone_shift: float = 0.0,
    mode: str = "off",
    target_median_hz: float | None = None,
    target_min_hz: float | None = None,
    target_max_hz: float | None = None,
    smooth_alpha: float | None = None,
    prev_state: dict | None = None,
    return_state: bool = False,
):
    """对 F0（Hz）做轻量音域适配。

    参数:
        f0_hz: 1D/ND numpy 数组，Hz；<=0 或非有限视为无声帧。
        semitone_shift: 额外半音平移（log2 域）。0 表示不平移。
        mode:
            - "off" / None / "": 不做音域适配（仍可应用 semitone_shift）。
            - "median_align": 将有声帧中位数对齐到 target_median_hz（log2 域平移）。
            - "clamp_range": 将有声帧限幅到 [target_min_hz, target_max_hz]（log2 域夹紧）。
        target_median_hz: median_align 目标中位数（Hz）。
        target_min_hz / target_max_hz: clamp_range 目标上下界（Hz）。
        smooth_alpha: 可选 EMA 平滑系数 (0<alpha<=1)。None/不传=不启用；越小越平滑。
            仅平滑有声帧的 log2 shift 量，不把无声帧拉成有声。
        prev_state: 可选流式状态 dict（上次返回的 next_state），用于跨段平滑。
        return_state: True 时返回 (out, next_state)；默认 False 仅返回 out（向后兼容）。

    返回:
        默认: float32 numpy 数组，形状与 f0_hz 相同；无声帧保持 0。
        return_state=True: (out, next_state)
    """
    f0 = np.asarray(f0_hz, dtype=np.float64).copy()
    orig_shape = f0.shape
    flat = f0.reshape(-1)
    if flat.size == 0:
        out0 = np.asarray(flat, dtype=np.float32).reshape(orig_shape)
        if return_state:
            st0 = dict(prev_state or {})
            return out0, st0
        return out0

    v = _voiced_mask(flat)
    # 无声帧强制为 0（含 NaN/inf/负值）
    out = flat.copy()
    out[~v] = 0.0

    mode_norm = (mode or "off").strip().lower()
    if mode_norm not in {"off", "shift", "median_align", "clamp_range"}:
        raise ValueError(f"Unsupported range adapt mode: {mode!r}")

    # 1) 显式半音平移（log2 域）
    if float(semitone_shift) != 0.0:
        out = _log2_shift_hz(out, float(semitone_shift)).astype(np.float64).reshape(-1)
        v = _voiced_mask(out)
        out[~v] = 0.0

    def _finalize(arr, state):
        arr = np.asarray(arr, dtype=np.float32).reshape(orig_shape)
        if return_state:
            return arr, (state if state is not None else dict(prev_state or {}))
        return arr

    # mode=off/shift：不做音域自适应；平滑仅用于音域适配的 shift 量，故保持原行为
    if mode_norm in {"off", "shift"} or not v.any():
        return _finalize(out, prev_state)

    voiced = out[v]
    desired = out.copy()

    if mode_norm == "median_align":
        if target_median_hz is None:
            return _finalize(out, prev_state)
        tgt = float(target_median_hz)
        if not np.isfinite(tgt) or tgt <= 0:
            raise ValueError("target_median_hz must be a positive finite Hz value")
        med = float(np.median(voiced))
        if med <= 0:
            return _finalize(out, prev_state)
        # log2 域平移：delta_semitones = 12 * log2(tgt/med)
        delta = 12.0 * np.log2(tgt / med)
        desired = _log2_shift_hz(out, delta).astype(np.float64).reshape(-1)
        desired[~_voiced_mask(desired)] = 0.0
    elif mode_norm == "clamp_range":
        lo = None if target_min_hz is None else float(target_min_hz)
        hi = None if target_max_hz is None else float(target_max_hz)
        if lo is not None and (not np.isfinite(lo) or lo <= 0):
            raise ValueError("target_min_hz must be a positive finite Hz value")
        if hi is not None and (not np.isfinite(hi) or hi <= 0):
            raise ValueError("target_max_hz must be a positive finite Hz value")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("target_min_hz must be <= target_max_hz")
        vv = out[v]
        logv = np.log2(vv)
        if lo is not None:
            logv = np.maximum(logv, np.log2(lo))
        if hi is not None:
            logv = np.minimum(logv, np.log2(hi))
        desired[v] = np.power(2.0, logv)
        desired[~_voiced_mask(desired)] = 0.0

    # 可选：对有声帧 shift 量做 EMA 平滑（实时防跳变）
    if smooth_alpha is None:
        return _finalize(desired, prev_state)
    alpha = float(smooth_alpha)
    if not np.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
        raise ValueError("smooth_alpha must be in (0, 1]")
    # alpha==1 等价无平滑
    if alpha >= 1.0:
        return _finalize(desired, prev_state)

    state = dict(prev_state or {})
    prev = state.get("shift_log2", None)
    prev = None if prev is None else float(prev)

    vv_mask = _voiced_mask(out) & _voiced_mask(desired)
    if not np.any(vv_mask):
        return _finalize(desired, prev_state)

    # 用代表性 shift（有声帧 log2 delta 的中位数）做平滑，再统一应用到有声帧。
    # 这样可避免 clamp_range 逐帧 delta 正负交替导致的过冲。
    deltas = np.log2(desired[vv_mask]) - np.log2(out[vv_mask])
    delta_log2 = float(np.median(deltas))
    if prev is None:
        prev = delta_log2
    else:
        prev = alpha * delta_log2 + (1.0 - alpha) * prev

    smoothed = out.copy()
    smoothed[vv_mask] = out[vv_mask] * (2.0 ** prev)
    smoothed[~_voiced_mask(flat)] = 0.0
    next_state = dict(state)
    next_state["shift_log2"] = float(prev)
    return _finalize(smoothed, next_state)
