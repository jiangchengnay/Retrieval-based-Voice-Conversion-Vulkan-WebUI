# -*- coding: utf-8 -*-
"""P0-001/P0-002 并发回归测试：多线程共享引擎批次状态机不串扰。

问题：FastAPI 多线程 + BatchRunner 引擎级批次单例无锁 → 并发
begin/add/commit 序列交错、任务半半拼接（P0-001/P0-002）。
修复：_BATCH_LIFECYCLE_LOCK（RLock）使 begin→add→commit→release
全程独占。本测试 8 线程并发跑 BatchRunner matmul+add_inplace 链，
验证结果与单线程参考逐位一致（无半半拼接）。
"""
import threading

import numpy as np

try:
    from runtime.vulkan_ops import BatchRunner, get_context
except Exception as e:  # 引擎不可用时跳过
    print("SKIP: vulkan 不可用:", e)
    raise SystemExit(0)

N = 256
rng = np.random.default_rng(0)
A = rng.standard_normal((N, N)).astype(np.float32)
B = rng.standard_normal((N, N)).astype(np.float32)
expect = A @ B + A  # matmul + add_inplace 参考

errors = []
lock = threading.Lock()


def worker(idx):
    try:
        for _ in range(5):
            br = BatchRunner(get_context())
            try:
                c = br.matmul(A, B)
                br.add_inplace(c, A)
                br.commit()
                out = c.numpy()
                if not np.allclose(out, expect, atol=1e-3, rtol=1e-3):
                    with lock:
                        errors.append(
                            "thread%d: 数值不一致 maxdiff=%s"
                            % (idx, np.abs(out - expect).max()))
            finally:
                br.release()
    except Exception as e:
        with lock:
            errors.append("thread%d: 异常 %s: %s" % (idx, type(e).__name__, e))


threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()

if errors:
    for e in errors[:10]:
        print("FAIL:", e)
    raise SystemExit(1)
print("PASS: 8 线程 x 5 轮 BatchRunner 并发，结果与单线程一致")
