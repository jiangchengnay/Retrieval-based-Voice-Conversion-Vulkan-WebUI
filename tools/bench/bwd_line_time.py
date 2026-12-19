# -*- coding: utf-8 -*-
"""反向热点探针：按 bp 代码行统计 op 数 / 累计耗时，并汇总每次 backward 的 wall/cpu。

不改生产代码：只 monkeypatch AutogradTape._push（包一层计时）与 backward（记账）。
用法（项目根）：
  RVC_TRAIN_BATCH_SIZE=3 python tools/bench/bwd_line_time.py 3 tag
输出一行 `BWD_LINE_JSON {...}`，完整数据写 _archive 下 json。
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

LINE_T = collections.Counter()
LINE_N = collections.Counter()
CALLS = []
_orig_push = _vt.AutogradTape._push


def _push(self, bp, out):
    ln = getattr(getattr(bp, '__code__', None), 'co_firstlineno', -1)
    key = 'L%d' % ln

    def _wrapped(go, _bp=bp, _k=key):
        t0 = time.perf_counter()
        try:
            return _bp(go)
        finally:
            LINE_T[_k] += time.perf_counter() - t0
            LINE_N[_k] += 1

    return _orig_push(self, _wrapped, out)


_vt.AutogradTape._push = _push

_orig_bwd = _vt.AutogradTape.backward


def _bwd(self, seeds=None):
    t0 = time.perf_counter()
    c0 = time.process_time()
    try:
        return _orig_bwd(self, seeds=seeds)
    finally:
        CALLS.append(dict(n_ops=len(self.ops), wall=time.perf_counter() - t0,
                          cpu=time.process_time() - c0))


_vt.AutogradTape.backward = _bwd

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

tot = sum(LINE_T.values())
lines = [dict(line=k, n=LINE_N[k], t=round(v, 3),
              pct=round(100.0 * v / tot, 1) if tot else 0.0)
         for k, v in LINE_T.most_common(30)]
out = dict(tag=TAG, batch=os.environ.get('RVC_TRAIN_BATCH_SIZE'),
           total_bp_time=round(tot, 3),
           n_calls=len(CALLS),
           wall_per_call=[round(c['wall'], 3) for c in CALLS],
           cpu_per_call=[round(c['cpu'], 3) for c in CALLS],
           top_lines=lines)
path = os.path.join(OUT, 'bwd_line_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('BWD_LINE_JSON ' + json.dumps(out, ensure_ascii=False))
print('BWD_LINE_FILE ' + path)
