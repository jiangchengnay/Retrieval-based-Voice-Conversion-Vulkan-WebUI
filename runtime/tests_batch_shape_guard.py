# -*- coding: utf-8 -*-
"""P1-001 回归测试：BatchRunner 录制前置 shape 校验。

问题：dispatch 超上限的输出 shape 无前置校验，直接下发 Vulkan 越界
损坏计算（不抛错）。修复：BatchRunner._record 统一入口在 rvc_batch_add
前检查输出点数，超 _GRID_POINTS_MAX 抛 vulkan_batch_too_large。
"""
import numpy as np

try:
    from runtime.vulkan_ops import BatchRunner, get_context, _GRID_POINTS_MAX
except Exception as e:
    print("SKIP: vulkan 不可用:", e)
    raise SystemExit(0)

# 1) 正常 shape 录制不受影响
A = np.random.default_rng(1).standard_normal((128, 64)).astype(np.float32)
B = np.random.default_rng(2).standard_normal((64, 32)).astype(np.float32)
br = BatchRunner(get_context())
try:
    c = br.matmul(A, B)
    br.commit()
    out = c.numpy()
    assert np.allclose(out, A @ B, atol=1e-3, rtol=1e-3), "正常 matmul 数值不一致"
    print("PASS: 正常 shape 录制/提交不受影响")
finally:
    br.release()

# 2) 超上限 shape 被拒绝（而不是静默下发）
br2 = BatchRunner(get_context())
try:
    try:
        # 构造超上限输出：M*N > _GRID_POINTS_MAX
        M = 1 << 16
        N = (_GRID_POINTS_MAX // M) + 1
        # 用假输入句柄绕过实际分配——校验发生在 _resolve 之后、
        # rvc_batch_add 之前，这里直接调用 _record 验证统一入口
        br2._record(1, 0, 0, 0, (M, 64, N), (M, N))
    except RuntimeError as e:
        assert "vulkan_batch_too_large" in str(e), f"错误信息不符: {e}"
        print("PASS: 超上限输出 shape 被前置拒绝:", str(e)[:80])
    else:
        raise AssertionError("超上限 shape 未被拒绝（P1-001 修复失效）")
finally:
    br2.release()
print("ALL PASS")
