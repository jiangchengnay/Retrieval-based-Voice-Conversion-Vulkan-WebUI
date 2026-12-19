# -*- coding: utf-8 -*-
"""J11 STEP-PROF 分布采集：跑 N 步训练，抓 [STEP-PROF] 各段耗时并输出 JSON。

用法（项目根、MSYS bash）：
  RVC_TRAIN_STEP_PROFILE=1 BF_B=3 python tools/bench/step_profile_dist.py 8 mytag
输出：一行 `DIST_JSON {...}` 到 stdout（同时写 _archive 下的 json 文件）。
每段给 samples / median / min / max / stdev。只做测量，不改训练逻辑。
"""
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
TAG = sys.argv[2] if len(sys.argv) > 2 else 'run'
EXP = os.environ.get('BF_EXP', os.path.join(ROOT, 'workspaces', 'gan2', 'gan2', 'exp'))
WARM = int(os.environ.get('BF_WARM', '2'))

os.environ['RVC_TRAIN_STEP_PROFILE'] = '1'

from _bench_lock import acquire, release  # noqa: E402
from runtime.train.train import SamplingConfig, train_main  # noqa: E402
from runtime.models.vits_train import _release_graph_runner  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

if not acquire(LOCK):
    sys.exit(2)

seg_order = ['g_fwd', 'wave', 'prep', 'd_step', 'g_disc', 'kl', 'melcalc',
             'mel', 'g_bwd', 'opt_g', 'tail']
rows = []
wall_rows = []
buf = []
_orig_write = sys.stderr.write


class _Tee:
    def write(self, s):
        if '[STEP-PROF]' in s:
            buf.append(s.rstrip('\n'))
        return _orig_write(s)

    def flush(self):
        return sys.stderr.flush()


t0 = time.perf_counter()
try:
    sys.stderr = _Tee()
    train_main(EXP, steps=STEPS, log_interval=99, save_every=STEPS + 1,
               out_dir=OUT, seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
               d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
               config=SamplingConfig())
    total_wall = time.perf_counter() - t0
finally:
    sys.stderr = sys.__stderr__
    try:
        _release_graph_runner()
    except Exception:
        pass
    release(LOCK)

for line in buf:
    body = line.split('[STEP-PROF]', 1)[1].strip()
    d = {}
    for tok in body.split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            v = v.rstrip('s')
            try:
                d[k] = float(v)
            except ValueError:
                pass
    rows.append(d)


def _stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return dict(n=len(xs), median=statistics.median(xs), min=min(xs),
                max=max(xs), stdev=(statistics.stdev(xs) if len(xs) > 1 else 0.0))


steady = rows[WARM:]
out = {
    'tag': TAG,
    'steps': STEPS,
    'warmup_dropped': WARM,
    'batch': os.environ.get('RVC_TRAIN_BATCH_SIZE'),
    'total_wall_s': total_wall,
    'wall_per_step_s': total_wall / max(1, len(rows)),
    'steps_raw': rows,
}
for k in seg_order + ['sum']:
    out[k] = _stat([r.get(k) for r in steady])
out['sum_steady_median'] = out['sum']['median'] if out['sum'] else None

path = os.path.join(OUT, 'dist_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('DIST_JSON ' + json.dumps(
    {k: out[k] for k in seg_order + ['sum', 'wall_per_step_s', 'batch', 'tag']},
    ensure_ascii=False))
print('DIST_FILE ' + path)
