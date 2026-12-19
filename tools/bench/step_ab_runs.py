# -*- coding: utf-8 -*-
"""优化前后 A/B：同配置交替跑 N 轮 prof_steps 风格训练，按 loss 与 STEP-PROF 对比。

每轮是一个独立进程（避免同进程缓存/显存漂移），跑 steps 步，收集
[STEP-PROF] 的行，去掉前 warm 步后取中位数。
用法（项目根）：
  python tools/bench/step_ab_runs.py <rounds> <steps> <tag> [env K=V ...]
例：
  python tools/bench/step_ab_runs.py 3 6 ab_base
  python tools/bench/step_ab_runs.py 3 6 ab_opt RVC_TRAIN_J18_PARAMS_ONLY=0
"""
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
TAG = sys.argv[3] if len(sys.argv) > 3 else 'ab'
EXTRA = dict(a.split('=', 1) for a in sys.argv[4:])
WARM = int(os.environ.get('BF_WARM', '2'))
SEGS = ['g_fwd', 'wave', 'prep', 'd_step', 'g_disc', 'kl', 'melcalc', 'mel',
        'g_bwd', 'opt_g', 'tail', 'sum']

runs = []
for i in range(ROUNDS):
    env = dict(os.environ)
    env.update({'RVC_TRAIN_STEP_PROFILE': '1'})
    env.update(EXTRA)
    cmd = [PY, os.path.join(ROOT, 'tools', 'bench', 'step_profile_dist.py'),
           str(STEPS), '%s_r%d' % (TAG, i)]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                       errors='replace')
    line = [l for l in p.stdout.splitlines() if l.startswith('DIST_JSON')]
    losses = [l for l in (p.stdout + p.stderr).splitlines()
              if l.startswith('step')]
    if not line:
        print('ROUND %d FAILED rc=%d' % (i, p.returncode))
        print((p.stderr or p.stdout)[-2000:])
        continue
    d = json.loads(line[0][len('DIST_JSON'):])
    runs.append(d)
    print('ROUND %d batch=%s sum_med=%s g_bwd=%s d_step=%s' % (
        i, d.get('batch'), d.get('sum', {}).get('median'),
        d.get('g_bwd', {}).get('median'), d.get('d_step', {}).get('median')))

summary = {}
for k in SEGS:
    vals = [r[k]['median'] for r in runs if r.get(k)]
    if vals:
        summary[k] = dict(n=len(vals), median=round(statistics.median(vals), 3),
                          min=round(min(vals), 3), max=round(max(vals), 3),
                          stdev=round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0)
path = os.path.join(OUT, 'ab_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(dict(tag=TAG, rounds=ROUNDS, steps=STEPS, extra=EXTRA,
                   summary=summary, runs=runs), f, ensure_ascii=False, indent=1)
print('AB_JSON ' + json.dumps(summary, ensure_ascii=False))
print('AB_FILE ' + path)
