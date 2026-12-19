# -*- coding: utf-8 -*-
"""B=1 数值探针：同一 seed 跑 N 步，打印每步 loss 全字段（供 A/B 逐位比对）。

用法（项目根）：python tools/bench/loss_trace.py <steps> <tag> [env K=V ...]
输出：每步一行 LOSS_TRACE {...}；末行 TRACE_FILE <json 路径>。
"""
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
for kv in sys.argv[3:]:
    k, v = kv.split('=', 1)
    os.environ[k] = v
EXP = os.environ.get('BF_EXP', os.path.join(ROOT, 'workspaces', 'gan2', 'gan2', 'exp'))

from _bench_lock import acquire, release  # noqa: E402
from runtime.train import train as _tr  # noqa: E402
from runtime.models import vits_train as _vt  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

trace = []
_orig = _tr.train_step


def _wrapped(*a, **k):
    r = _orig(*a, **k)
    trace.append({kk: float(vv) for kk, vv in r.items()})
    print('LOSS_TRACE ' + json.dumps(trace[-1], sort_keys=True))
    return r


_tr.train_step = _wrapped

if not acquire(LOCK):
    sys.exit(2)
try:
    _tr.train_main(EXP, steps=STEPS, log_interval=99, save_every=STEPS + 1,
                   out_dir=OUT, seed=0, train_d=True,
                   g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
                   d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
                   config=_tr.SamplingConfig())
finally:
    try:
        _vt._release_graph_runner()
    except Exception:
        pass
    release(LOCK)

path = os.path.join(OUT, 'loss_trace_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(trace, f, indent=1)
print('TRACE_FILE ' + path)
