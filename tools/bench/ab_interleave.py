# -*- coding: utf-8 -*-
"""真交错 A/B：同一配置对（基线 vs 优化）交替跑 N 轮，比较 STEP-PROF 中位数
与 loss 轨迹逐位一致性。

每轮 = 一个独立进程（避免同进程缓存/碎片漂移），交替顺序 OFF/ON/ON/OFF/...
（正反顺序抵消漂移）。可用内存不足时子进程会 VkFailed，脚本会记为失败轮。
用法（项目根）：
  python tools/bench/ab_interleave.py <rounds> <steps> <tag> <BASE_ENV> <OPT_ENV>
例：
  python tools/bench/ab_interleave.py 3 8 j18 RVC_TRAIN_J18_PARAMS_ONLY=0 RVC_TRAIN_J18_PARAMS_ONLY=1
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
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
TAG = sys.argv[3] if len(sys.argv) > 3 else 'ab'
BASE = dict(a.split('=', 1) for a in sys.argv[4:5])
OPT = dict(a.split('=', 1) for a in sys.argv[5:6])
WARM = int(os.environ.get('BF_WARM', '3'))
SEGS = ['g_fwd', 'd_step', 'g_disc', 'mel', 'g_bwd', 'opt_g', 'sum']


def _run(env_extra, run_id):
    env = dict(os.environ)
    env['RVC_TRAIN_STEP_PROFILE'] = '1'
    env.update(env_extra)
    cmd = [PY, os.path.join(ROOT, 'tools', 'bench', 'step_profile_dist.py'),
           str(STEPS), run_id]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                       text=True, errors='replace')
    line = [l for l in p.stdout.splitlines() if l.startswith('DIST_JSON')]
    losses = [l.strip() for l in p.stdout.splitlines() if l.startswith('step')]
    if not line:
        err = (p.stderr or '').strip().splitlines()
        return None, (err[-1][:200] if err else 'rc=%d' % p.returncode), losses
    return json.loads(line[0][len('DIST_JSON'):]), None, losses


runs = {'base': [], 'opt': []}
losses = {'base': [], 'opt': []}
fails = []
for i in range(ROUNDS):
    order = [('base', BASE), ('opt', OPT)] if i % 2 == 0 else [('opt', OPT),
                                                              ('base', BASE)]
    for name, envx in order:
        d, err, ls = _run(envx, '%s_%s_r%d' % (TAG, name, i))
        if d is None:
            fails.append((i, name, err))
            print('ROUND %d %-4s FAILED  %s' % (i, name, err))
            continue
        runs[name].append(d)
        losses[name].append(ls)
        print('ROUND %d %-4s sum=%.2f g_bwd=%.2f d_step=%.2f g_fwd=%.2f mel=%.2f'
              % (i, name, d['sum']['median'], d['g_bwd']['median'],
                 d['d_step']['median'], d['g_fwd']['median'],
                 d['mel']['median']))

summary = {}
for name in ('base', 'opt'):
    rs = runs[name]
    if not rs:
        continue
    summary[name] = {}
    for k in SEGS:
        vals = [r[k]['median'] for r in rs if r.get(k)]
        if vals:
            summary[name][k] = dict(
                n=len(vals), median=round(statistics.median(vals), 3),
                min=round(min(vals), 3), max=round(max(vals), 3),
                stdev=round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0)
    summary[name]['wall_per_step'] = round(
        statistics.median([r['wall_per_step_s'] for r in rs]), 3)

if 'base' in summary and 'opt' in summary:
    delta = {}
    for k in SEGS + ['wall_per_step']:
        b = summary['base'].get(k)
        o = summary['opt'].get(k)
        if b and o:
            bv = b['median'] if isinstance(b, dict) else b
            ov = o['median'] if isinstance(o, dict) else o
            delta[k] = dict(base=bv, opt=ov,
                            pct=round(100.0 * (ov - bv) / bv, 1) if bv else 0.0)
    summary['delta'] = delta
# loss 轨迹逐位比较（每轮前 WARM 步丢弃）
parity = []
for (lb, lo) in zip(losses['base'], losses['opt']):
    for s in range(WARM, min(len(lb), len(lo))):
        parity.append(lb[s] == lo[s])
summary['loss_identical_steps'] = '%d/%d' % (sum(parity), len(parity))
summary['failures'] = fails

path = os.path.join(OUT, 'ab_interleave_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(dict(tag=TAG, rounds=ROUNDS, steps=STEPS, base=BASE, opt=OPT,
                   summary=summary), f, ensure_ascii=False, indent=1)
print('ABI_JSON ' + json.dumps({k: summary.get(k) for k in
                                ('delta', 'loss_identical_steps')},
                               ensure_ascii=False))
print('ABI_FILE ' + path)
