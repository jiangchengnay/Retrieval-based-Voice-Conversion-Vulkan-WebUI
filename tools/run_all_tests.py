# -*- coding: utf-8 -*-
"""RVC-Vulkan 全量回归测试入口（T57/T59）。

用法：python tools/run_all_tests.py [--skip-slow]
跑全部测试套件并汇总 PASS/FAIL。--skip-slow 跳过耗时套件
（pipeline/vc/vits_train，涉及完整模型推理）。
"""

from __future__ import annotations

import subprocess
import sys
import time

ROOT = None


def run(name: str, cmd: list, cwd: str, timeout: int = 1800) -> bool:
    t0 = time.time()
    print("\n=== %s ===" % name)
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           timeout=timeout)
        tail = (r.stdout or "")[-400:]
        for line in tail.splitlines()[-6:]:
            print("  ", line)
        ok = r.returncode == 0
        print("  [%s] %.0fs  rc=%d" % ("PASS" if ok else "FAIL", time.time() - t0, r.returncode))
        return ok
    except subprocess.TimeoutExpired:
        print("  [TIMEOUT] %.0fs" % (time.time() - t0))
        return False


def main():
    global ROOT
    ROOT = r"E:\valkyr-api-python\projects\rvc-vulkan"
    skip_slow = "--skip-slow" in sys.argv
    py = sys.executable

    suites = [
        ("DSP", [py, "-m", "runtime.dsp.tests_smoke"]),
        ("nn", [py, "runtime/tests_nn.py"]),
        ("nn_backward", [py, "runtime/tests_nn_backward.py"]),
        ("backend(vulkan)", [py, "runtime/tests_backend.py"]),
        ("faiss_reader", [py, "runtime/tests_faiss_reader.py"]),
        ("mel+index", [py, "runtime/train/tests_mel_index.py"]),
        ("process_ckpt", [py, "runtime/train/tests_process_ckpt.py"]),
    ]
    if not skip_slow:
        suites += [
            ("pipeline", [py, "runtime/tests_pipeline.py"]),
            ("vc/cli", [py, "runtime/tests_vc.py"]),
            ("vits_train", [py, "runtime/tests_vits_train.py"]),
        ]
    results = {}
    for name, cmd in suites:
        results[name] = run(name, cmd, ROOT)
    print("\n" + "=" * 50)
    print("汇总：%d 套件" % len(results))
    for name, ok in results.items():
        print("  %-16s %s" % (name, "PASS" if ok else "FAIL"))
    all_ok = all(results.values())
    print("总体：%s" % ("ALL PASS" if all_ok else "有失败"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())