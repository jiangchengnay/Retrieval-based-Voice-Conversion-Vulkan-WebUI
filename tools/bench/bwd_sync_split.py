# -*- coding: utf-8 -*-
"""反向同步拆账：把 bp 的耗时拆成「GPU 同步/下载」与「其余(计算)」两部分。

不改生产代码：monkeypatch
  - AutogradTape._push  -> 给每个 bp 计时，并记录当前 bp 行号（栈顶）
  - BatchTensor.__array__ / BatchTensor.numpy -> 归因到栈顶 bp 行
  - BatchRunner.commit -> 统计 commit 次数与 wall
用法（项目根）：
  RVC_TRAIN_BATCH_SIZE=3 python tools/bench/bwd_sync_split.py 3 tag
输出一行 `BWD_SYNC_JSON {...}`。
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
from runtime import vulkan_ops as _vo  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

CUR = ['-']          # 当前 bp 行号（栈顶）
T = collections.Counter()      # bp 总时间
SYNC = collections.Counter()   # 其中 __array__/numpy 下载时间
N = collections.Counter()
COMMITS = [0]
COMMIT_T = [0.0]
CALLS = []


class _Ctx:
    def __enter__(self):
        CUR.append('-')

    def __exit__(self, *a):
        CUR.pop()


_orig_push = _vt.AutogradTape._push


def _push(self, bp, out):
    ln = 'L%d' % getattr(getattr(bp, '__code__', None), 'co_firstlineno', -1)

    def _wrapped(go, _bp=bp, _k=ln):
        CUR.append(_k)
        t0 = time.perf_counter()
        try:
            return _bp(go)
        finally:
            T[_k] += time.perf_counter() - t0
            N[_k] += 1
            CUR.pop()

    return _orig_push(self, _wrapped, out)


_vt.AutogradTape._push = _push

_bt_arr = _vo.BatchTensor.__array__
_bt_np = _vo.BatchTensor.numpy


def _arr(self, dtype=None):
    k = CUR[-1]
    t0 = time.perf_counter()
    try:
        return _bt_arr(self, dtype)
    finally:
        SYNC[k] += time.perf_counter() - t0


def _np(self):
    k = CUR[-1]
    t0 = time.perf_counter()
    try:
        return _bt_np(self)
    finally:
        SYNC[k] += time.perf_counter() - t0


_vo.BatchTensor.__array__ = _arr
_vo.BatchTensor.numpy = _np

_commit = _vo.BatchRunner.commit


def _commit_w(self, async_=False):
    t0 = time.perf_counter()
    try:
        return _commit(self, async_=async_)
    finally:
        COMMITS[0] += 1
        COMMIT_T[0] += time.perf_counter() - t0


_vo.BatchRunner.commit = _commit_w

_orig_bwd = _vt.AutogradTape.backward


def _bwd(self, seeds=None):
    t0 = time.perf_counter()
    try:
        return _orig_bwd(self, seeds=seeds)
    finally:
        CALLS.append(round(time.perf_counter() - t0, 3))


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

tot = sum(T.values())
sync_tot = sum(SYNC.values())
rows = []
for k, v in T.most_common(20):
    rows.append(dict(line=k, n=N[k], t=round(v, 3), sync=round(SYNC[k], 3),
                     pct=round(100 * v / tot, 1) if tot else 0,
                     sync_pct=round(100 * SYNC[k] / v, 1) if v else 0))
out = dict(tag=TAG, batch=os.environ.get('RVC_TRAIN_BATCH_SIZE'),
           total_bp=round(tot, 3), total_sync=round(sync_tot, 3),
           sync_share=round(100 * sync_tot / tot, 1) if tot else 0,
           commits=COMMITS[0], commit_wall=round(COMMIT_T[0], 3),
           bwd_calls=CALLS, top=rows)
path = os.path.join(OUT, 'bwd_sync_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('BWD_SYNC_JSON ' + json.dumps(out, ensure_ascii=False))
