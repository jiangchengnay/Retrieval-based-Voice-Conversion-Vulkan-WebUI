# -*- coding: utf-8 -*-
"""提交税探针：量化「181 次 submit」本身的固定开销，以及合并提交的上限收益。

背景（2026-11-08）：
  * 硬件时间戳实测每步 181 次提交、主机侧占 75~82%、GPU 真忙 18~25%
    （docs/14 §5、K-93）。
  * 逐算子把 bp 录进共享 BatchRunner（FULLGPU）实测 **+52% 变慢**
    （B=1 full 4.980s → fullgpu 7.577s）——说明「逐算子合并」无效。
  * 由此推论「必须整段图化」，但整段图化能省多少一直缺一个直接测量。
    本探针只测提交机制本身，不含模型计算：

    A 逐 op 提交：begin/add/commit/wait × N
    B 整段提交  ：begin + N×add + commit + wait
    C 分 9 段    ：1 段 20 op（模拟显存受限下无法一次录完的现实）

  同一 buffer 同一 op（op57 exp），N=181、元素数可调。三档的 GPU 计算量完全相同，
  时间差就是纯粹的提交/fence 开销。

用法：
    .venv/Scripts/python.exe tools/bench/submit_tax_probe.py [N] [n_elem] [reps]
默认 N=181、n_elem=1000000、reps=5（取中位）。
"""
import os
import statistics
import sys
import time

ROOT = r'E:\valkyr-api-python\projects\rvc-vulkan'
sys.path.insert(0, ROOT)
os.environ.setdefault(
    'RVC_CORE_DLL', os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

N = int(sys.argv[1]) if len(sys.argv) > 1 else 181
N_ELEM = int(sys.argv[2]) if len(sys.argv) > 2 else 1000000
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
OP = 57            # exp：逐元素，两 buffer（a=x, c=out），p0=n
CHUNK = 20         # C 档每段 op 数

from runtime.vulkan_ops import get_context  # noqa: E402
from runtime import _vulkan  # noqa: E402

ctx = get_context()
dll = _vulkan.dll
h = ctx._handle
x = ctx._alloc_output(N_ELEM)
o = ctx._alloc_output(N_ELEM)
PS = (N_ELEM,) + (0,) * 8 + (o,) + (0,)  # p0=n，p9=out（op57 输出在 p9）


def _check(rc, what):
    _vulkan._check(rc, what)


def _submit_one(i):
    _check(dll.rvc_batch_add(h, OP, x, 0, o, *PS), 'add')


def run_per_op():
    t0 = time.perf_counter()
    for _ in range(N):
        _check(dll.rvc_batch_begin(h), 'begin')
        _submit_one(0)
        _check(dll.rvc_batch_commit(h), 'commit')
        _check(dll.rvc_batch_wait(h), 'wait')
    return time.perf_counter() - t0


def run_merged(chunk):
    t0 = time.perf_counter()
    done = 0
    while done < N:
        k = min(chunk, N - done)
        _check(dll.rvc_batch_begin(h), 'begin')
        for _ in range(k):
            _submit_one(0)
        _check(dll.rvc_batch_commit(h), 'commit')
        _check(dll.rvc_batch_wait(h), 'wait')
        done += k
    return time.perf_counter() - t0


def measure(fn, *a):
    fn(*a)          # 预热（首个 commit 含 pipeline 绑定）
    xs = [fn(*a) for _ in range(REPS)]
    return statistics.median(xs), min(xs), max(xs)


print('PROBE N=%d n_elem=%d reps=%d op=%d chunk=%d' % (N, N_ELEM, REPS, OP, CHUNK))
a_med, a_min, a_max = measure(run_per_op)
b_med, b_min, b_max = measure(run_merged, N)
c_med, c_min, c_max = measure(run_merged, CHUNK)

print('A 逐op提交(%4d 次)  med=%.3fs  [%.3f..%.3f]  %.2f ms/submit'
      % (N, a_med, a_min, a_max, a_med / N * 1000))
print('B 整段提交(%4d 次录完) med=%.3fs  [%.3f..%.3f]  省 %.1f%%'
      % (1, b_med, b_min, b_max, (a_med - b_med) / a_med * 100))
nseg = (N + CHUNK - 1) // CHUNK
print('C 分 %d 段(%d op/段)   med=%.3fs  [%.3f..%.3f]  省 %.1f%%'
      % (nseg, CHUNK, c_med, c_min, c_max, (a_med - c_med) / a_med * 100))
print('--- GPU 计算本身（同 buffer 同 op，三档等价，已含在上述时间内）---')
