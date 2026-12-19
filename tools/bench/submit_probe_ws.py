# -*- coding: utf-8 -*-
"""提交/GPU 忙碌计数探针（本工作区版）：RVC_TS=1 下统计每步 submits 与 busy。

口径同 tools/bench/submit_probe.py（硬件计数器，不看 wall），但路径/数据
指向本工作区，并可用环境变量覆盖数据目录。
用法（项目根）：
  BF_B=3 python tools/bench/submit_probe_ws.py <steps> [TAG]
输出：TS_DELTA_JSON {...}（每步 submits / busy_ms / busy_ratio / wall）。
注意：RVC_TS=1 有额外开销，其 wall 只作相对参考，不作性能结论。
"""
import ctypes
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
TAG = sys.argv[2] if len(sys.argv) > 2 else 'ts'
EXP = os.environ.get('BF_EXP', os.path.join(ROOT, 'workspaces', 'gan2', 'gan2', 'exp'))
os.environ['RVC_TS'] = '1'   # 必须在引擎创建前

import numpy as np  # noqa: E402

np.random.seed(0)
from _bench_lock import acquire, release  # noqa: E402
from runtime.train.train import SamplingConfig, train_main  # noqa: E402
import runtime.train.train as TT  # noqa: E402
import runtime._vulkan as vk  # noqa: E402
from runtime.models.vits_train import _release_graph_runner  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)


def _ts():
    from runtime.vulkan_ops import get_context
    h = int(get_context()._handle)
    busy = ctypes.c_int64(0)
    subs = ctypes.c_int64(0)
    rc = vk.get_dll().rvc_ts_stats(h, ctypes.byref(busy), ctypes.byref(subs))
    if rc != 0:
        raise RuntimeError('rvc_ts_stats rc=%d' % rc)
    return int(busy.value), int(subs.value)


walls = []
_os_step = TT.train_step


def _t(*a, **k):
    t0 = time.perf_counter()
    r = _os_step(*a, **k)
    walls.append(time.perf_counter() - t0)
    return r


TT.train_step = _t

if not acquire(LOCK):
    sys.exit(2)
rows = []
try:
    # 先建引擎再取基线计数：train_main 内部才创建上下文
    b0 = None

    def _probe(*a, **k):
        global b0
        if b0 is None:
            b0 = _ts()
            return _os_step(*a, **k)
        b_prev = _ts()
        r = _os_step(*a, **k)
        b_now = _ts()
        rows.append(dict(submits=b_now[1] - b_prev[1],
                         busy_ms=round((b_now[0] - b_prev[0]) / 1e6, 1)))
        return r

    TT.train_step = _probe
    train_main(EXP, steps=STEPS, log_interval=99, save_every=STEPS + 1,
               out_dir=OUT, seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
               d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
               config=SamplingConfig())
finally:
    try:
        _release_graph_runner()
    except Exception:
        pass
    release(LOCK)

for r, w in zip(rows, walls[1:]):
    r['wall'] = round(w, 3)
    r['busy_ratio'] = round(r['busy_ms'] / 1000.0 / w, 3) if w else 0
out = dict(tag=TAG, batch=os.environ.get('RVC_TRAIN_BATCH_SIZE'),
           steps=STEPS, rows=rows)
path = os.path.join(OUT, 'ts_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
print('TS_DELTA_JSON ' + json.dumps(out))
print('TS_FILE ' + path)
