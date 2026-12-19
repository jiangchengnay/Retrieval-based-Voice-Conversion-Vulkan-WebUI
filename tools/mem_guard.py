"""内存/显存保护 wrapper：跑训练或 bench 前检查系统资源，不足则拒绝运行。

用法：
    python tools/mem_guard.py --min-ram 4 --min-disk 10 -- command args...
    python tools/mem_guard.py --check  # 只检查不跑

退出码：
    0 = 资源充足，命令跑完且退出码 0
    1 = 资源不足，拒绝运行
    2 = 命令本身失败
"""
import argparse
import os
import shutil
import subprocess
import sys


def get_available_ram_gb() -> float:
    """Windows 下用 GlobalMemoryStatusEx 拿可用物理内存。"""
    try:
        import ctypes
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
        return stat.ullAvailPhys / (1024 ** 3)
    except Exception:
        return 0.0


def get_free_disk_gb(path: str) -> float:
    try:
        usage = shutil.disk_usage(path)
        return usage.free / (1024 ** 3)
    except Exception:
        return 0.0


def check(min_ram_gb: float, min_disk_gb: float, disk_path: str) -> tuple[bool, str]:
    ram = get_available_ram_gb()
    disk = get_free_disk_gb(disk_path)
    msgs = []
    ok = True
    if ram < min_ram_gb:
        msgs.append(f"RAM 不足: {ram:.1f} GB < {min_ram_gb} GB")
        ok = False
    else:
        msgs.append(f"RAM OK: {ram:.1f} GB >= {min_ram_gb} GB")
    if disk < min_disk_gb:
        msgs.append(f"磁盘不足: {disk:.1f} GB < {min_disk_gb} GB ({disk_path})")
        ok = False
    else:
        msgs.append(f"磁盘 OK: {disk:.1f} GB >= {min_disk_gb} GB ({disk_path})")
    return ok, "\n".join(msgs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-ram", type=float, default=4.0, help="最小可用 RAM (GB)")
    parser.add_argument("--min-disk", type=float, default=10.0, help="最小可用磁盘 (GB)")
    parser.add_argument("--disk-path", default="D:\\", help="检查磁盘的路径")
    parser.add_argument("--check", action="store_true", help="只检查不跑命令")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    ok, msg = check(args.min_ram, args.min_disk, args.disk_path)
    print(msg, file=sys.stderr)
    if not ok:
        print("资源不足，拒绝运行", file=sys.stderr)
        return 1
    if args.check:
        return 0
    if not args.command:
        print("未提供命令", file=sys.stderr)
        return 2

    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    print(f"运行: {' '.join(cmd)}", file=sys.stderr)
    try:
        result = subprocess.run(cmd)
        return result.returncode
    except Exception as e:
        print(f"命令执行失败: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
