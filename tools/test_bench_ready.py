# -*- coding: utf-8 -*-
"""bench_ready.py 的快速端到端测试。

用法:
    python tools/test_bench_ready.py

覆盖:
    1. 可用内存不足   -> main() 返回 1
    2. .train_lock 存在 -> main() 返回 1
    3. DLL 不存在     -> main() 返回 1
"""
import ctypes
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import bench_ready  # noqa: E402


def _run_main():
    """静音跑一次 main()，返回 (退出码, 打印内容)。"""
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = bench_ready.main()
    return rc, buf.getvalue()


def _failed_names():
    return [n for n, ok, _ in bench_ready.results if not ok]


class BenchReadyTest(unittest.TestCase):
    def setUp(self):
        bench_ready.results.clear()

    def tearDown(self):
        bench_ready.results.clear()

    def test_low_ram_returns_1(self):
        """可用物理内存低于阈值时 main() 应返回 1。"""
        def fake_status(ptr):
            # ptr 是 byref(MEMORYSTATUSEX)，_obj 即原结构体
            stat = ptr._obj
            stat.ullAvailPhys = 1 * (1024 ** 3)  # 假装只剩 1 GB
            return 1

        with mock.patch.object(ctypes.windll.kernel32,
                               "GlobalMemoryStatusEx", fake_status):
            rc, out = _run_main()

        self.assertEqual(rc, 1, "内存不足时应返回 1\n" + out)
        self.assertIn("内存", _failed_names(), out)

    def test_lock_present_returns_1(self):
        """.train_lock 存在时 main() 应返回 1。"""
        with tempfile.TemporaryDirectory() as d:
            lock = os.path.join(d, ".train_lock")
            with open(lock, "w", encoding="utf-8") as f:
                f.write("12345")
            with mock.patch.object(bench_ready, "LOCK_PATH", lock):
                rc, out = _run_main()

        self.assertEqual(rc, 1, "存在 .train_lock 时应返回 1\n" + out)
        self.assertIn("train_lock", _failed_names(), out)

    def test_missing_dll_returns_1(self):
        """DLL 文件不存在时 main() 应返回 1。"""
        missing = os.path.join(ROOT, "engine", "zig-out", "bin", "_no_such_.dll")
        with mock.patch.object(bench_ready, "DLL_PATH", missing):
            rc, out = _run_main()

        self.assertEqual(rc, 1, "DLL 不存在时应返回 1\n" + out)
        self.assertIn("DLL 文件", _failed_names(), out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
