# -*- coding: utf-8 -*-
"""P3 环境指纹 + 三层校准（用户清单第 13-14 项）。

三层模型：
  第一层：启动/首次推理时全量基准（按任务类型分存），保存环境指纹
          （GPU/CPU/驱动/显存/温度范围/负载范围）到磁盘 json。
  第二层：推理前轻量检查——若环境指纹与当前差异大，只重测 2-3 个关键
          算子并更新相关条目。
  第三层：推理中在线微调接口（host 预留：按实际耗时反馈调整 CPU/GPU
          分配比例——当前实现记录耗时供上层消费）。

设计原则：**不改变任何推理行为**（默认关闭 RVC_CALIBRATE=0，零开销）；
启用后只做"测量+记录+可选调整"，全部可回退。校准数据按任务类型分桶：
  大 matmul / 小 matmul / 逐元素 / 内存拷贝带宽。
"""

from __future__ import annotations

import json
import os
import platform
import time

_ENABLED = os.environ.get("RVC_CALIBRATE", "0").strip() in ("1", "true", "on")
_CACHE_PATH = os.environ.get("RVC_CALIBRATE_CACHE", "rvc_calibrate.json")


def enabled() -> bool:
    return _ENABLED


# --------------------------------------------------------------------------
# 环境指纹
# --------------------------------------------------------------------------
def collect_env() -> dict:
    """采集环境指纹（尽力而为，失败项置 None 不崩溃）。"""
    fp = {
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "os": platform.system(),
        "ts": time.time(),
        "gpu": None,
        "driver": None,
        "vram_mb": None,
    }
    try:
        from runtime import backend  # noqa: PLC0415

        fp["gpu"] = backend.device_info()
    except Exception:  # noqa: BLE001
        pass
    try:
        import subprocess

        out = subprocess.run(
            ["wmic", "path", "win32_VideoController", "get", "DriverVersion"],
            capture_output=True, text=True, timeout=10).stdout
        fp["driver"] = out.strip().splitlines()[1].strip() if len(
            out.strip().splitlines()) > 1 else None
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        fp["vram_mb"] = None  # 系统内存；显存需 GPU 侧查询
        fp["ram_gb"] = round(ms.ullTotalPhys / 2 ** 30, 1)
    except Exception:  # noqa: BLE001
        pass
    return fp


# --------------------------------------------------------------------------
# 基准（按任务类型分存）
# --------------------------------------------------------------------------
def bench_all() -> dict:
    """第一层全量基准：按任务类型分桶存 median 耗时（秒）。"""
    import numpy as np

    res = {}
    rng = np.random.RandomState(0)
    # 大 matmul
    a = rng.randn(512, 768).astype(np.float32)
    b = rng.randn(768, 768).astype(np.float32)
    res["matmul_big"] = _denoise(lambda: a @ b, 3)
    # 小 matmul
    a2 = rng.randn(64, 64).astype(np.float32)
    b2 = rng.randn(64, 64).astype(np.float32)
    res["matmul_small"] = _denoise(lambda: a2 @ b2, 5)
    # 逐元素 1M
    x = rng.randn(1 << 20).astype(np.float32)
    res["elementwise_1m"] = _denoise(lambda: np.maximum(x, 0.0), 3)
    # 内存拷贝带宽（1M f32 ≈ 8MB 往返）
    y = x.copy()
    res["copy_8mb"] = _denoise(lambda: y.copy(), 3)
    return res


def _denoise(fn, n=3):
    """min-of-n 去抖动。"""
    best = float("inf")
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def calibrate(full: bool = True) -> dict:
    """执行校准并返回（含缓存读取/写回）。"""
    data = {"env": collect_env()}
    if full:
        data["bench"] = bench_all()
    else:
        data["bench"] = {}
    try:
        with open(_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        pass
    return data


def load_fingerprint() -> dict | None:
    try:
        with open(_CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def light_recheck() -> dict:
    """第二层：推理前轻量复查——重测 2 个关键算子对比指纹，差异大则更新。"""
    fp = load_fingerprint()
    if not fp or "bench" not in fp:
        return {"changed": True, "reason": "no fingerprint, full calibrate needed"}
    import numpy as np

    rng = np.random.RandomState(1)
    x = rng.randn(1 << 20).astype(np.float32)
    now = _denoise(lambda: np.maximum(x, 0.0), 2)
    base = fp["bench"].get("elementwise_1m")
    changed = base is None or (now > base * 2.0 or now < base * 0.5)
    if changed:
        fp["bench"]["elementwise_1m"] = now
        try:
            with open(_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(fp, f, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            pass
    return {"changed": changed, "now": now, "base": base}


def live_adjust(report_us: float, bucket: str = "infer") -> None:
    """第三层：推理中在线微调接口（host 预留）。

    当前实现仅记录最终一次用时到指纹缓存（供外部策略消费）；未来可在此
    按实际耗时反馈调整 CPU/GPU 分配比例（如 RVC_BACKEND 切换阈值）。
    """
    if not _ENABLED:
        return
    fp = load_fingerprint() or {"env": collect_env(), "bench": {}}
    fp.setdefault("live", {})[bucket] = {"us": report_us, "ts": time.time()}
    try:
        with open(_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(fp, f, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        pass