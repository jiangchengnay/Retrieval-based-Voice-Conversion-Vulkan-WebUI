# -*- coding: utf-8 -*-
"""AdamW numpy 15-pass vs zig 融合内核：真实参数、同一次调用内交错 + 逐位比对。

进程内强制 `RVC_TRAIN_ADAM_NATIVE=0`，使 `_adam_update_numpy` 保持 numpy 原实现；
hook 它在每次调用里先跑 numpy、再跑内核，分别计时并逐位比较 p/m/v（p 按 f16 位
模式比、m/v 按 f32 位模式比）。2026-11-09 实测：716.5 → 232.5ms/步，3948/3948
数组全等（K-120，`docs/14` §10.15）。

用法：
    BF_B=1 .venv/Scripts/python.exe tools/bench/adam_native_ab.py [steps]   # 默认 2 步
    P15_SINGLE=1 ...   # 逐个参数单独调内核（排查用）
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
B = os.environ.get('BF_B', '1')

BASE = {'RVC_ADAPTIVE_MODE': 'low4g', 'RVC_TRAIN_BATCH_SIZE': B,
        'RVC_TRAIN_IN_POOL': '0', 'RVC_OUT_NO_POOL': '1',
        'RVC_TRAIN_DISC_SINGLE_BUF': '1', 'RVC_TRAIN_SKIP_FM_ZEROS': '1',
        'RVC_TRAIN_ATTN_MATMUL': '1'}
SWITCH_KEYS = ('RVC_TRAIN_GRAPH', 'RVC_TRAIN_GRAPH_BWD',
               'RVC_TRAIN_GRAPH_DEC', 'RVC_TRAIN_GRAPH_DEC_BWD',
               'RVC_TRAIN_GRAPH_ENCQ', 'RVC_TRAIN_GRAPH_FLOW',
               'RVC_TRAIN_GRAPH_ENC', 'RVC_TRAIN_GRAPH_ENC_BWD',
               'RVC_TRAIN_BWD_ASYNC', 'RVC_TRAIN_GRAPH_ASYNC',
               'RVC_C2B3_ON', 'RVC_TRAIN_BWD_COMMIT_ASYNC',
               'RVC_TRAIN_ADAM_THREADS', 'RVC_TRAIN_GRAPH_OPT')
env = dict(BASE)
for k in SWITCH_KEYS:
    env[k] = '0'
env.update({'RVC_TRAIN_GRAPH': '1', 'RVC_TRAIN_GRAPH_BWD': '1',
            'RVC_TRAIN_GRAPH_DEC': '1', 'RVC_TRAIN_GRAPH_DEC_BWD': '1',
            'RVC_TRAIN_GRAPH_ENCQ': '1', 'RVC_TRAIN_GRAPH_FLOW': '1',
            'RVC_TRAIN_ADAM_NATIVE': '0'})
for k, v in env.items():
    os.environ[k] = v

import time  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

import runtime.train.train as T  # noqa: E402
from runtime.train import adamw_native as AN  # noqa: E402

if not AN.available():
    print("内核不可用：", AN.load_error())
    sys.exit(3)

MAX_CALLS = 2 * STEPS
SINGLE = os.environ.get('P15_SINGLE', '0') == '1'
PER_CALL = defaultdict(lambda: {'A': 0.0, 'B': 0.0, 'n': 0, 'ok': 0,
                                'cmp': 0, 'bad': 0, 'maxabs': 0.0})
DIFF = {'cmp': 0, 'bad': 0, 'maxabs': 0.0}
ELEM = defaultdict(int)
_orig = T.AdamW._adam_update_numpy


def _run_kernel(self, names, grads_dict, b1, b2, mdn, vdn):
    if not SINGLE:
        return AN.update(self.params, self.m, self.v, names, grads_dict,
                         self.lr, b1, b2, mdn, vdn, self.eps, self.wd)
    ok = True
    for nm in names:
        ok = AN.update(self.params, self.m, self.v, [nm], grads_dict,
                       self.lr, b1, b2, mdn, vdn, self.eps, self.wd) and ok
    return ok


def hooked(self, names, grads_dict, b1, b2, mdn, vdn):
    idx = PER_CALL
    key = len(idx) if len(idx) < MAX_CALLS else None
    if key is None:
        return _orig(self, names, grads_dict, b1, b2, mdn, vdn)
    rec = idx[key]

    names = [n for n in names if grads_dict.get(n) is not None]
    bak = {n: (self.params[n].copy(), self.m[n].copy(), self.v[n].copy())
           for n in names}
    t0 = time.perf_counter()
    _orig(self, names, grads_dict, b1, b2, mdn, vdn)
    rec['A'] += time.perf_counter() - t0
    snap = {n: (self.params[n].copy(), self.m[n].copy(), self.v[n].copy())
            for n in names}
    for n, (p0, m0, v0) in bak.items():
        self.params[n][...] = p0
        self.m[n][...] = m0
        self.v[n][...] = v0
    t0 = time.perf_counter()
    ok = _run_kernel(self, names, grads_dict, b1, b2, mdn, vdn)
    rec['B'] += time.perf_counter() - t0
    rec['ok'] = 1 if ok else 0
    if not ok:
        print(f"[P15] call{key} 内核拒收该批 → 回退 numpy")
    for n, (pa, ma, va) in snap.items():
        for got, want, tag in ((self.params[n], pa, 'p'), (self.m[n], ma, 'm'),
                               (self.v[n], va, 'v')):
            DIFF['cmp'] += 1
            rec['cmp'] += 1
            if got.dtype == np.float16:
                eq = (got.view(np.uint16) == want.view(np.uint16)).all()
            else:
                eq = (got.view(np.uint32) == want.view(np.uint32)).all()
            if not eq:
                DIFF['bad'] += 1
                rec['bad'] += 1
                g32 = got.astype(np.float32) - want.astype(np.float32)
                d = float(np.abs(g32).max())
                DIFF['maxabs'] = max(DIFF['maxabs'], d)
                rec['maxabs'] = max(rec['maxabs'], d)
                if DIFF['bad'] <= 6:
                    print(f"[P15] MISMATCH call{key} {tag} {n} "
                          f"{got.shape} {got.dtype} contig={got.flags.c_contiguous} "
                          f"maxabs={d:.3e}")
                    print(f"       got[:4]={got.reshape(-1)[:4]} "
                          f"want[:4]={want.reshape(-1)[:4]}")
        rec['n'] += 1
        ELEM[key] += int(pa.size)
        # 还原成 numpy 结果，训练继续按基线走
        self.params[n][...] = pa
        self.m[n][...] = ma
        self.v[n][...] = va
    return None


T.AdamW._adam_update_numpy = hooked

from _bench_lock import acquire, release  # noqa: E402
from runtime.train.train import SamplingConfig, train_main  # noqa: E402
from runtime.models.vits_train import _release_graph_runner  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
if not acquire(LOCK):
    sys.exit(2)
try:
    out = os.path.join(ROOT, '_archive', '2026-11-09-cleanup',
                       'bench_products_20261109', 'adam_native_ab_out')
    os.makedirs(out, exist_ok=True)
    train_main(os.path.join(ROOT, 'workspaces', '大肥鱼', '大肥鱼1', 'exp'),
               steps=STEPS, log_interval=99, save_every=STEPS + 1,
               out_dir=out, seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
               d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
               config=SamplingConfig())
finally:
    try:
        _release_graph_runner()
    except Exception:
        pass
    release(LOCK)

print("\n=== P15 真实参数：numpy vs 融合内核（同调用内交错）===")
print("call  元素(M)  numpy_ms  kernel_ms   ok   cmp    bad")
totA = totB = 0.0
for k in sorted(PER_CALL):
    r = PER_CALL[k]
    totA += r['A']
    totB += r['B']
    print(f"call{k:<3d} {ELEM[k]/1e6:8.1f} {r['A']*1000:9.1f} {r['B']*1000:10.1f}"
          f" {r['ok']:4d} {r['cmp']:5d} {r['bad']:6d}")
per_step = max(1, len(PER_CALL)) / 2.0
print(f"{'合计/步':10s} {'':10s} {totA/per_step*1000:10.1f} "
      f"{totB/per_step*1000:9.1f} {totB/totA*100:6.1f}%")
print(f"逐位比对：{DIFF['cmp']-DIFF['bad']}/{DIFF['cmp']} 个数组全等，"
      f"不等 {DIFF['bad']}，maxabs={DIFF['maxabs']:.3e}")
print("DONE")
