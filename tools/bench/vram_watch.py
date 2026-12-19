# -*- coding: utf-8 -*-
"""显存水位探针：跑 N 步训练，每步前后打印 BatchRunner/持久 buffer 统计。

不改生产代码，只读 ctx.mem_stats() 与 wpers 计数。
用法（项目根）：python tools/bench/vram_watch.py 4 tag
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
EXP = os.environ.get('BF_EXP', os.path.join(ROOT, 'workspaces', 'gan2', 'gan2', 'exp'))

from _bench_lock import acquire, release  # noqa: E402
from runtime.train import train as _tr  # noqa: E402
from runtime import vulkan_ops as _vo  # noqa: E402
from runtime.models import vits_train as _vt  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

rows = []
_orig = _tr.train_step


def _wrapped(*a, **k):
    ctx = _vo.get_context()
    before = ctx.mem_stats()
    t0 = __import__('time').perf_counter()
    try:
        return _orig(*a, **k)
    finally:
        after = ctx.mem_stats()
        rows.append(dict(dt=round(__import__('time').perf_counter() - t0, 3),
                         before=before, after=after))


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

path = os.path.join(OUT, 'vram_watch_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=1)
for i, r in enumerate(rows):
    print('step %d dt=%.2f before=%s after=%s' % (
        i, r['dt'],
        {k: r['before'][k] for k in ('buf_count', 'buf_bytes', 'sub_total', 'staging_up', 'staging_dn')},
        {k: r['after'][k] for k in ('buf_count', 'buf_bytes', 'sub_total', 'staging_up', 'staging_dn')}))
print('VRAM_FILE ' + path)
