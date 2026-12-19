# -*- coding: utf-8 -*-
"""训练 bench 的跨进程互斥锁（带陈旧锁自动清理）。

历史问题（2026-11-07 修）：旧版 bench 脚本在 ``try/finally`` **之外**
创建 ``workspaces/.train_lock``，紧接着才 ``import numpy``。一旦 import 失败
（用错解释器、缺依赖），进程退出但锁留在磁盘上，后续 bench 会在
``while os.path.exists(LOCK)`` 里白等 3600 秒，表现为「跑了 5 分钟毫无输出」。

本模块提供：
  - ``acquire()``：锁存在时检查持有者 pid 是否存活；已退出则清理陈旧锁。
  - ``release()``：只释放自己持有的锁，避免误删别的进程刚建的锁。

用法：
    from _bench_lock import acquire, release
    LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
    if not acquire(LOCK):
        sys.exit(2)
    try:
        ...  # 包括所有 import 和训练代码
    finally:
        release(LOCK)
"""
import ctypes
import os
import time


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        k32.CloseHandle(h)
        return True
    except Exception:
        # 非 Windows / 查询失败：保守认为存活，交由超时处理
        return True


def _read_pid(path: str) -> int:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return int((f.read() or "0").strip())
    except Exception:
        return 0


def acquire(lock_path: str, timeout: float = 3600.0, poll: float = 5.0) -> bool:
    """获取锁；返回 False 表示超时。"""
    deadline = time.time() + timeout
    while os.path.exists(lock_path):
        holder = _read_pid(lock_path)
        if not _pid_alive(holder):
            print("[lock] 清理陈旧锁 (持有 pid=%d 已退出)" % holder, flush=True)
            try:
                os.remove(lock_path)
            except OSError:
                pass
            break
        if time.time() > deadline:
            print("[lock] timeout: pid=%d 仍持有 %s" % (holder, lock_path),
                  flush=True)
            return False
        if int(time.time() - (deadline - timeout)) % 30 < poll:
            print("[lock] 等待 pid=%d 释放锁..." % holder, flush=True)
        time.sleep(poll)
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    return True


def release(lock_path: str) -> None:
    """只释放本进程持有的锁。"""
    if not os.path.exists(lock_path):
        return
    holder = _read_pid(lock_path)
    if holder in (0, os.getpid()):
        try:
            os.remove(lock_path)
        except OSError:
            pass
