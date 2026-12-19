# -*- coding: utf-8 -*-
import ctypes, os, sys
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
m = MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(m)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
print("load=%d%% availPhys=%.0fMB availPageFile=%.0fMB availVirt=%.0fMB" % (
    m.dwMemoryLoad, m.ullAvailPhys/2**20, m.ullAvailPageFile/2**20, m.ullAvailVirtual/2**20))
try:
    import numpy as np
    print("numpy", np.__version__)
    for mb in (1, 10, 20, 50, 100, 256, 512, 1024, 2048):
        try:
            a = np.zeros(mb*1024*1024//4, dtype=np.float32)
            print("  alloc %5dMB OK" % mb)
            del a
        except MemoryError as e:
            print("  alloc %5dMB FAIL %s" % (mb, e))
except Exception as e:
    print("import fail", e)
