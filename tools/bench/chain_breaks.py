# -*- coding: utf-8 -*-
"""G 步断链点归因（栈级，修正版）：按调用者行号聚合次数与元素数。

不改生产代码：monkeypatch BatchTensor.__array__/numpy，用 sys._getframe 找到
第一个不是 vulkan_ops 的调用帧，按 file:line:func 聚合。
用法（项目根）：
  RVC_TRAIN_BATCH_SIZE=3 python tools/bench/chain_breaks.py 3 tag
"""
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
TAG = sys.argv[2] if len(sys.argv) > 2 else 'run'
EXP = os.environ.get('BF_EXP', os.path.join(ROOT, 'workspaces', 'gan2', 'gan2', 'exp'))

from _bench_lock import acquire, release  # noqa: E402
from runtime.train.train import SamplingConfig, train_main  # noqa: E402
from runtime import vulkan_ops as _vo  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

N = collections.Counter()
ELEMS = collections.Counter()
_SKIP = ('vulkan_ops.py', 'chain_breaks.py')


def _caller():
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename
        if not any(fn.endswith(s) for s in _SKIP):
            return '%s:%d:%s' % (os.path.basename(fn), f.f_lineno, f.f_code.co_name)
        f = f.f_back
    return '?'


def _n(t):
    n = 1
    for s in t.shape:
        n *= int(s)
    return n


_bt_arr = _vo.BatchTensor.__array__


def _arr(self, dtype=None):
    k = _caller()
    N[k] += 1
    ELEMS[k] += _n(self)
    return _bt_arr(self, dtype)


_bt_np = _vo.BatchTensor.numpy


def _np(self):
    k = _caller()
    N[k] += 1
    ELEMS[k] += _n(self)
    return _bt_np(self)


_vo.BatchTensor.__array__ = _arr
_vo.BatchTensor.numpy = _np

if not acquire(LOCK):
    sys.exit(2)
try:
    train_main(EXP, steps=STEPS, log_interval=99, save_every=STEPS + 1,
               out_dir=OUT, seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
               d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
               config=SamplingConfig())
finally:
    try:
        from runtime.models.vits_train import _release_graph_runner
        _release_graph_runner()
    except Exception:
        pass
    release(LOCK)

rows = [dict(site=k, n=N[k], n_per_step=round(N[k] / STEPS, 1),
             MB_per_step=round(ELEMS[k] * 4 / 1048576 / STEPS, 1))
        for k in N.most_common(25)]
out = dict(tag=TAG, batch=os.environ.get('RVC_TRAIN_BATCH_SIZE'), steps=STEPS,
           total_calls=sum(N.values()),
           calls_per_step=round(sum(N.values()) / STEPS, 1),
           MB_per_step=round(sum(ELEMS.values()) * 4 / 1048576 / STEPS, 1),
           top=rows)
path = os.path.join(OUT, 'chain_breaks_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('CHAIN_JSON ' + json.dumps(out, ensure_ascii=False))
