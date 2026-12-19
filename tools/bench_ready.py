# -*- coding: utf-8 -*-
"""跑 bench 前的快速环境验证：资源、锁、DLL、引擎创建。

用法:
    python tools/bench_ready.py

退出码:
    0 = 全部检查通过
    1 = 至少一项检查失败
"""
import ctypes
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLL_PATH = os.path.join(ROOT, "engine", "zig-out", "bin", "rvc_core.dll")
LOCK_PATH = os.path.join(ROOT, "workspaces", ".train_lock")
MIN_RAM_GB = 8.0
MIN_DISK_GB = 10.0
DLL_MAX_AGE_DAYS = 7
# 2026-11-07：只拦「会真抢 GPU/显存」的训练残留（已加载模型 → 常驻数 GB）。
# 旧判据「存在任意其它 python 进程」会把工具宿主 / py_compile / heredoc 解释器
# 这类短命低内存进程算进来，反复误报 FAIL。
MIN_COMPETING_MB = 512.0
I64 = ctypes.c_int64

results = []


def report(name, ok, detail):
    results.append((name, ok, detail))
    print("[%s] %s: %s" % ("OK  " if ok else "FAIL", name, detail))


def check_ram():
    try:
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        avail = stat.ullAvailPhys / (1024.0 ** 3)
    except Exception as exc:
        report("内存", False, "查询失败: %s" % exc)
        return
    report("内存", avail >= MIN_RAM_GB,
           "可用 %.1f GB (需要 >= %.0f GB)" % (avail, MIN_RAM_GB))


def check_disk():
    try:
        free = shutil.disk_usage(ROOT).free / (1024.0 ** 3)
    except Exception as exc:
        report("磁盘", False, "查询失败: %s" % exc)
        return
    report("磁盘", free >= MIN_DISK_GB,
           "可用 %.1f GB (需要 >= %.0f GB, 路径 %s)" % (free, MIN_DISK_GB, ROOT))


def _parse_mem_mb(s):
    """tasklist 内存列形如 '1,234,567 K' → MB。"""
    try:
        return float(s.replace(",", "").replace("K", "").strip()) / 1024.0
    except (ValueError, AttributeError):
        return 0.0


def _other_python_pids():
    """返回除自身外、内存 >= MIN_COMPETING_MB 的 python 进程 (pid, 名称, MB)。"""
    me = os.getpid()
    found = []
    try:
        import psutil
        for p in psutil.process_iter(["pid", "name", "memory_info"]):
            name = (p.info.get("name") or "").lower()
            pid = p.info.get("pid")
            mi = p.info.get("memory_info")
            mb = (mi.rss / (1024.0 ** 2)) if mi else 0.0
            if pid != me and name.startswith("python") and mb >= MIN_COMPETING_MB:
                found.append((pid, p.info.get("name"), mb))
        return found
    except ImportError:
        pass
    try:
        out = subprocess.check_output(["tasklist", "/FO", "CSV", "/NH"],
                                     stderr=subprocess.DEVNULL).decode("utf-8", "replace")
    except Exception:
        return None
    for line in out.splitlines():
        parts = [x.strip('"') for x in line.split('","')]
        if len(parts) < 2:
            continue
        name, pid = parts[0], parts[1]
        try:
            pid = int(pid)
        except ValueError:
            continue
        mb = _parse_mem_mb(parts[4]) if len(parts) >= 5 else 0.0
        if pid != me and name.lower().startswith("python") and mb >= MIN_COMPETING_MB:
            found.append((pid, name, mb))
    return found


def check_processes():
    procs = _other_python_pids()
    if procs is None:
        report("其他python进程", False, "无法枚举进程 (psutil 与 tasklist 均失败)")
        return
    if procs:
        desc = ", ".join("%s(pid=%d, %.0fMB)" % (n, p, mb)
                         for p, n, mb in procs)
        report("其他python进程", False, "发现 %d 个训练级 python 进程: %s"
               % (len(procs), desc))
    else:
        report("其他python进程", True,
               "无占用 >= %.0fMB 的其它 python 进程" % MIN_COMPETING_MB)


def check_lock():
    if os.path.exists(LOCK_PATH):
        try:
            holder = open(LOCK_PATH, "r", encoding="utf-8", errors="replace").read().strip()
        except Exception:
            holder = "?"
        report("train_lock", False, "%s 存在 (持有 pid=%s)" % (LOCK_PATH, holder))
    else:
        report("train_lock", True, "无 .train_lock")


def check_dll_file():
    if not os.path.isfile(DLL_PATH):
        report("DLL 文件", False, "不存在: %s" % DLL_PATH)
        return False
    age_days = (time.time() - os.path.getmtime(DLL_PATH)) / 86400.0
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(DLL_PATH)))
    if age_days > DLL_MAX_AGE_DAYS:
        report("DLL 文件", False,
               "编译于 %s，已 %.1f 天 (> %d 天)，请重新 zig build" % (mtime, age_days, DLL_MAX_AGE_DAYS))
        return False
    report("DLL 文件", True, "%s (编译于 %s, %.1f 天前)" % (DLL_PATH, mtime, age_days))
    return True


def check_engine():
    if not os.path.isfile(DLL_PATH):
        report("引擎创建", False, "跳过：DLL 不存在")
        return
    try:
        dll = ctypes.CDLL(DLL_PATH)
    except OSError as exc:
        report("引擎创建", False, "加载 DLL 失败: %s" % exc)
        return
    try:
        dll.rvc_engine_create.restype = I64
        dll.rvc_engine_create.argtypes = []
        dll.rvc_engine_destroy.restype = ctypes.c_int32
        dll.rvc_engine_destroy.argtypes = [I64]
        dll.rvc_last_error.restype = None
        dll.rvc_last_error.argtypes = [ctypes.c_char_p, I64]
    except AttributeError as exc:
        report("引擎创建", False, "DLL 缺少符号: %s" % exc)
        return

    h = int(dll.rvc_engine_create())
    if h == -1 or h <= 0:
        buf = ctypes.create_string_buffer(4096)
        try:
            dll.rvc_last_error(buf, len(buf))
            err = buf.value.decode("utf-8", "replace") or "unknown error"
        except Exception:
            err = "unknown error"
        report("引擎创建", False, "rvc_engine_create 返回 %d: %s" % (h, err))
        return
    rc = int(dll.rvc_engine_destroy(h))
    if rc != 0:
        report("引擎创建", False, "创建成功 (h=%d) 但 destroy 返回 %d" % (h, rc))
        return
    report("引擎创建", True, "rvc_engine_create -> h=%d，destroy rc=0" % h)


def main():
    print("bench 前置检查 (项目根: %s)" % ROOT)
    print("-" * 60)
    check_ram()
    check_disk()
    check_processes()
    check_lock()
    check_dll_file()
    check_engine()
    print("-" * 60)
    failed = [n for n, ok, _ in results if not ok]
    if failed:
        print("结果: FAIL (%d/%d 项失败: %s)" % (len(failed), len(results), ", ".join(failed)))
        return 1
    print("结果: OK (全部 %d 项通过)" % len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
