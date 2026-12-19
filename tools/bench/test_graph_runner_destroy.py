# -*- coding: utf-8 -*-
"""EncGraph.destroy 的回归测试（纯 CPU，不需要 GPU / 权重）。

验证 2026-11-07 修复的三个问题：
  1. proj_out.gx_proj 与 gx_chain[0] 是同一个 buffer → 不能 free 两次；
  2. gy1_bufs 必须被释放（旧实现完全漏掉）；
  3. 所有 graph handle 都要 destroy 且状态要复位。

用法: .venv/Scripts/python.exe tools/bench/test_graph_runner_destroy.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault(
    "RVC_CORE_DLL",
    os.path.join(ROOT, "engine", "zig-out", "bin", "rvc_core.dll"))

from runtime.graph_runner import EncGraph  # noqa: E402


class FakeRunner:
    def __init__(self):
        self.freed = []
        self.destroyed = []

    def free(self, buf):
        self.freed.append(buf)

    def destroy(self, gh):
        self.destroyed.append(gh)


def main():
    g = FakeRunner()
    e = object.__new__(EncGraph)
    e.grunner = g
    e.ghs = {"fwd": 101}
    e.wslots = {"w": 1}
    e.slots = {"s": 2, "shared": 1}          # 与 wslots 重复
    e.outs = {"o": (3, (1,)), "dup": (1, (1,))}  # tuple + 再重复
    e.bwd_gh = 201
    e.bwd_go = None
    e.bwd_out = {
        "proj_out": {"gx_proj": 9},          # == gx_chain[0]（D2 根因）
        "stats_g": 10,
        "dense_a_ghs": [301],
        "dense_b_ghs": [302],
        "qkv_ghs": [303],
        "dense_a_out": [{"gx_y1": 9}],       # == gy1_bufs[0]
        "dense_b_out": [{"x": 11}],
        "qkv_out": [{"y": 12}],
        "gx_chain": [9, 13],
        "gy1_bufs": [9, 14],                 # 旧实现从未释放
    }
    e.bwd_built = True
    e.bwd_zero = []

    e.destroy()

    assert len(g.freed) == len(set(g.freed)), ("double free", g.freed)
    assert set(g.freed) == {1, 2, 3, 9, 10, 11, 12, 13, 14}, g.freed
    assert 9 in g.freed and 14 in g.freed, "proj/gy1 buffer 未释放"
    assert set(g.destroyed) == {101, 201, 301, 302, 303}, g.destroyed
    assert e.bwd_out is None and e.bwd_built is False, "状态未复位"
    print("DESTROY_TEST_OK freed=%d destroyed=%d" %
          (len(g.freed), len(g.destroyed)))


if __name__ == "__main__":
    main()
