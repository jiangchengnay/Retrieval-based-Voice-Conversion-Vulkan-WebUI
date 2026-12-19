# -*- coding: utf-8 -*-
"""诊断用 F1/F2/F3 开关（默认关闭，零回归）。

F1/F2：把 BatchTensor.numpy()/__array__() 换成 shape 零数组，
       跳过 commit/wait/download（保留图执行 + dispatch + AdamW）。
F3    ：跳过 AdamW.step 的权重更新。
每个配置带 skip 计数，可用 diag_flags.snapshot() 读取。
"""
import os

_COUNTS = {'F1': 0, 'F2': 0, 'F3': 0}
_ENABLED = {k: os.environ.get('RVC_DIAG_' + k, '0') == '1' for k in _COUNTS}


def enabled(k):
    return _ENABLED.get(k, False)


def bump(k):
    _COUNTS[k] = _COUNTS.get(k, 0) + 1


def snapshot():
    return dict(_COUNTS)


def reset():
    for k in _COUNTS:
        _COUNTS[k] = 0
