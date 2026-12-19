# -*- coding: utf-8 -*-
"""内存/显存水位守护：跑命令前检查可用物理内存，不足则拒绝。

用法（项目根）：
  python tools/bench/mem_gate.py --min-gb 10 -- cmd args...
  python tools/bench/mem_gate.py --check --min-gb 10
退出码：0 命令成功；1 资源不足拒绝运行；2 命令失败。
"""
import argparse
import ctypes
import subprocess
import sys
from ctypes import wintypes


class _MSX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def avail_gb() -> float:
    st = _MSX()
    st.dwLength = ctypes.sizeof(_MSX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / (1024 ** 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-gb", type=float, default=10.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    g = avail_gb()
    ok = g >= a.min_gb
    print("[mem_gate] 可用物理内存 %.1f GB（门槛 %.1f GB）%s"
          % (g, a.min_gb, "OK" if ok else "不足"), file=sys.stderr)
    if a.check:
        return 0 if ok else 1
    if not ok:
        return 1
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
