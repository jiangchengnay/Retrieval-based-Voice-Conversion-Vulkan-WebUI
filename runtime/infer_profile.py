# -*- coding: utf-8 -*-
"""离线推理分段计时（RVC_INFER_PROFILE=1 开启，默认零开销）。

用法：
    RVC_INFER_PROFILE=1 python run.py --audio in.wav --model m.pth

开启后每段 with profile_stage("name"): 累加墙钟与调用次数，进程退出时
（atexit）把汇总表打到 stdout，按耗时倒序，并给出各段相对 pipeline 的占比。

设计：
- 未开启时 profile_stage 返回共享的空上下文对象，enter/exit 只做一次属性
  读取，不做计时、不加锁、不建字典（零开销）。
- 线程安全：多块并行（RVC_BATCH_PARALLEL）下用锁保护累加。
- 嵌套安全：父段包含子段（如 dec 包含 ups/ResBlock），表中同时给出
  total 与 calls；嵌套段的占比以 pipeline 总时间为分母，不重复解释。
"""

from __future__ import annotations

import atexit
import os
import threading
import time

_ENABLED = os.environ.get("RVC_INFER_PROFILE", "0").strip() in ("1", "true", "on")

_lock = threading.Lock()
# name -> [wall_sec, calls, cpu_sec]
# wall 含等 GPU fence/驱动的阻塞；cpu = time.process_time()（本进程真占 CPU 的时间），
# 两者之差即"阻塞等待"（AGENTS.md §8：脏环境里 process_time 是唯一可靠判据）。
_stats = {}
_local = threading.local()


def enabled() -> bool:
    return _ENABLED


class _Noop:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NOOP = _Noop()


class _Stage:
    __slots__ = ("name", "t0", "c0")

    def __init__(self, name: str):
        self.name = name
        self.t0 = 0.0
        self.c0 = 0.0

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.c0 = time.process_time()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        dc = time.process_time() - self.c0
        with _lock:
            s = _stats.setdefault(self.name, [0.0, 0, 0.0])
            s[0] += dt
            s[1] += 1
            s[2] += dc
        return False


def profile_stage(name: str):
    """with profile_stage("rmvpe"): ...；RVC_INFER_PROFILE 未开启时零开销。"""
    if not _ENABLED:
        return _NOOP
    return _Stage(name)


def record(name: str, sec: float, calls: int = 1) -> None:
    """直接累加一段耗时（调用方已自行计时，如 pipeline 的 times[1]）。"""
    if not _ENABLED:
        return
    with _lock:
        s = _stats.setdefault(name, [0.0, 0, 0.0])
        s[0] += float(sec)
        s[1] += int(calls)


def reset() -> None:
    """清空已累计的分段（多次推理分别统计时用）。"""
    with _lock:
        _stats.clear()


def table() -> str:
    """返回汇总表文本（不打印）；供测试/脚本逐次取值。"""
    if not _stats:
        return "[infer-profile] 无数据"
    total = _stats.get("pipeline", [0.0])[0]
    rows = sorted(_stats.items(), key=lambda kv: -kv[1][0])
    lines = ["%-30s %8s %10s %10s %10s %7s"
             % ("stage", "calls", "per/ms", "wall/s", "cpu/s", "%wall"),
             "-" * 82]
    for name, (sec, n, cpu) in rows:
        pct = (sec / total * 100.0) if total else 0.0
        lines.append("%-30s %8d %10.1f %10.3f %10.3f %6.1f%%"
                     % (name, n, sec * 1000.0 / n if n else 0.0, sec, cpu, pct))
    if total:
        lines.append("-" * 82)
        lines.append("pipeline total: %.3fs" % total)
    return "\n".join(lines)


def _report():
    if not _ENABLED or not _stats:
        return
    total = _stats.get("pipeline", [0.0])[0]
    rows = sorted(_stats.items(), key=lambda kv: -kv[1][0])
    lines = ["", "[infer-profile] 分段耗时（RVC_INFER_PROFILE=1）",
             "%-30s %8s %10s %10s %10s %7s"
             % ("stage", "calls", "per/ms", "wall/s", "cpu/s", "%wall"),
             "-" * 82]
    for name, (sec, n, cpu) in rows:
        pct = (sec / total * 100.0) if total else 0.0
        lines.append("%-30s %8d %10.1f %10.3f %10.3f %6.1f%%"
                     % (name, n, sec * 1000.0 / n if n else 0.0, sec, cpu, pct))
    if total:
        lines.append("-" * 82)
        lines.append("pipeline total: %.3fs" % total)
    print("\n".join(lines), flush=True)


atexit.register(_report)
