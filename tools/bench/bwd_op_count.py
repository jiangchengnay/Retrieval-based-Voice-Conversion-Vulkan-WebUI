# -*- coding: utf-8 -*-
"""反向结构探针：统计 G 步 tape 的反向 op 数、按 bp 代码行分桶的 op 数/耗时。

不改生产代码，只 monkeypatch AutogradTape.backward 做记账。
用法（项目根）：
  RVC_TRAIN_BATCH_SIZE=3 python tools/bench/bwd_op_count.py 3 tag
输出一行 `BWD_STRUCT_JSON {...}`。
"""
import collections
import json
import os
import sys
import time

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
from runtime.models import vits_train as _vt  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

REC = []
_orig = _vt.AutogradTape.backward


def _patched(self, seeds=None):
    n_ops = len(self.ops)
    counts = collections.Counter()
    for bp, out in self.ops:
        ln = getattr(getattr(bp, '__code__', None), 'co_firstlineno', -1)
        counts['L%d' % ln] += 1
    t0 = time.perf_counter()
    c0 = time.process_time()
    try:
        return _orig(self, seeds=seeds)
    finally:
        REC.append(dict(n_ops=n_ops,
                        wall=time.perf_counter() - t0,
                        cpu=time.process_time() - c0,
                        counts=dict(counts)))


_vt.AutogradTape.backward = _patched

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

agg = collections.Counter()
for r in REC:
    for k, v in r['counts'].items():
        agg[k] += v
out = dict(tag=TAG, batch=os.environ.get('RVC_TRAIN_BATCH_SIZE'),
           n_backward_calls=len(REC),
           n_ops_per_call=[r['n_ops'] for r in REC],
           wall_per_call=[round(r['wall'], 3) for r in REC],
           cpu_per_call=[round(r['cpu'], 3) for r in REC],
           top_bp_lines=agg.most_common(25))
path = os.path.join(OUT, 'bwd_struct_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('BWD_STRUCT_JSON ' + json.dumps(out, ensure_ascii=False))
print('BWD_STRUCT_FILE ' + path)
