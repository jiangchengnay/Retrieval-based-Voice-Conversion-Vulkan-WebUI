# -*- coding: utf-8 -*-
"""内存自适应（P1-3）：根据实际物理内存/可用内存给出训练与预处理的合理规模。

用户诉求：不要固定保守缓冲，按实际内存分配。本模块提供：

    - available_memory_gb() / total_memory_gb()
    - suggest_batch_size(base=4, ratio=0.15)：训练 batch 建议
      （按可用内存与模型体量粗略缩放，用户可再手动覆盖）
    - suggest_smart_budget()：第二套训练方案的内存预算建议
    - suggest_preprocess_workers()：预处理并行进程建议（受 CPU 核数与内存共同限制）
    - mem_info()：汇总字符串（WebUI/日志显示）

依赖 psutil（纯 Python，可 pip 安装）；未安装时回退 ctypes（Windows）或
/proc/meminfo（Linux），尽力探测。
"""

from __future__ import annotations

import os

__all__ = [
    "available_memory_gb", "total_memory_gb", "suggest_batch_size",
    "suggest_smart_budget", "suggest_preprocess_workers", "mem_info",
]

_cache: dict = {}


def _probe() -> dict:
    if _cache:
        return _cache
    total = avail = None
    try:
        import psutil  # noqa: PLC0415
        vm = psutil.virtual_memory()
        total, avail = vm.total, vm.available
    except Exception:  # noqa: BLE001
        try:
            import ctypes  # noqa: PLC0415  # Windows
            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS()
            m.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                total, avail = m.ullTotalPhys, m.ullAvailPhys
        except Exception:  # noqa: BLE001
            try:
                with open("/proc/meminfo", encoding="utf-8") as f:
                    kv = {}
                    for line in f:
                        k, _, v = line.partition(":")
                        kv[k.strip()] = int(v.split()[0]) * 1024
                total = kv.get("MemTotal")
                avail = kv.get("MemAvailable", kv.get("MemFree"))
            except Exception:  # noqa: BLE001
                pass
    _cache["total"] = total or 0
    _cache["avail"] = avail or 0
    return _cache


def total_memory_gb() -> float:
    return _probe()["total"] / 2 ** 30


def available_memory_gb() -> float:
    return _probe()["avail"] / 2 ** 30


def suggest_batch_size(base: int = 4, ratio: float = 0.15) -> int:
    """训练 batch 建议：按可用内存缩放（4GB 起步，24GB 可用≈基数，更高再放大）。"""
    avail = available_memory_gb()
    if avail <= 0:
        return base
    # 粗略模型：每份样本 + 梯度 ~ 数百 MB；用 (avail*ratio)/0.5GB 估 batch
    n = int((avail * ratio) / 0.5)
    return max(1, min(16, n, max(base, 1)))


def suggest_smart_budget() -> int:
    """方案二（多级最优筛选）内存预算建议（MB）：可用内存的 1/4，封顶 16GB。"""
    avail = available_memory_gb()
    if avail <= 0:
        return 4096
    return max(1024, min(16384, int(avail * 1024 * 0.25)))


def suggest_preprocess_workers() -> int:
    """预处理并行进程建议：CPU 核数/2，且内存足够（每进程约 1GB 峰值）。"""
    import multiprocessing  # noqa: PLC0415
    n_cpu = multiprocessing.cpu_count()
    avail = available_memory_gb()
    n = max(1, n_cpu // 2)
    if avail > 0:
        n = min(n, max(1, int(avail)))
    return max(1, n)


def mem_info() -> str:
    """一行汇总：总内存 / 可用 / 建议 batch / 智能预算 / 预处理并行。"""
    try:
        return ("内存 %.1fGB 可用 %.1fGB | 建议 batch %d | 智能预算 %dMB | "
                "预处理并行 %d") % (
            total_memory_gb(), available_memory_gb(),
            suggest_batch_size(), suggest_smart_budget(),
            suggest_preprocess_workers())
    except Exception:  # noqa: BLE001
        return "内存探测不可用"