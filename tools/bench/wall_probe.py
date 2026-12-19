# -*- coding: utf-8 -*-
"""P18: 不加 cProfile 的墙钟归因——按调用点累计真实耗时。

用法: BF_B=1 .venv/Scripts/python.exe tools/bench/wall_probe.py 20

配置与 bench_final.py 的 full 完全一致。只 monkeypatch 计时，不改语义。
"""
import os
import sys
import time

ROOT = r'E:\valkyr-api-python\projects\rvc-vulkan'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
B = os.environ.get('BF_B', '1')
BASE = {'RVC_ADAPTIVE_MODE': 'low4g', 'RVC_TRAIN_BATCH_SIZE': B,
        'RVC_TRAIN_IN_POOL': '0', 'RVC_OUT_NO_POOL': '1',
        'RVC_TRAIN_DISC_SINGLE_BUF': '1', 'RVC_TRAIN_SKIP_FM_ZEROS': '1',
        'RVC_TRAIN_ATTN_MATMUL': '1'}
SW = ('RVC_TRAIN_GRAPH', 'RVC_TRAIN_GRAPH_BWD', 'RVC_TRAIN_GRAPH_DEC',
      'RVC_TRAIN_GRAPH_DEC_BWD', 'RVC_TRAIN_GRAPH_ENCQ',
      'RVC_TRAIN_GRAPH_FLOW', 'RVC_TRAIN_GRAPH_ENC',
      'RVC_TRAIN_GRAPH_ENC_BWD', 'RVC_TRAIN_BWD_ASYNC',
      'RVC_TRAIN_GRAPH_ASYNC', 'RVC_C2B3_ON', 'RVC_TRAIN_BWD_COMMIT_ASYNC',
      'RVC_TRAIN_ADAM_THREADS', 'RVC_TRAIN_GRAPH_OPT',
      'RVC_TRAIN_BR_BWD_FULLGPU', 'RVC_TRAIN_GRAD_ADD_GPU')
env = dict(BASE)
for k in SW:
    env[k] = '0'
env.update({'RVC_TRAIN_GRAPH': '1', 'RVC_TRAIN_GRAPH_BWD': '1',
            'RVC_TRAIN_GRAPH_DEC': '1', 'RVC_TRAIN_GRAPH_DEC_BWD': '1',
            'RVC_TRAIN_GRAPH_ENCQ': '1', 'RVC_TRAIN_GRAPH_FLOW': '1'})
for k, v in env.items():
    os.environ[k] = v

import runtime.vulkan_ops as VO
import runtime.graph_runner as GR
import runtime.train.adamw_native as AN

ACC = {}


def wrap(owner, name, tag):
    orig = getattr(owner, name)
    rec = ACC.setdefault(tag, [0.0, 0])

    def f(*a, **kw):
        t0 = time.perf_counter()
        try:
            return orig(*a, **kw)
        finally:
            rec[0] += time.perf_counter() - t0
            rec[1] += 1
    setattr(owner, name, f)


wrap(VO.VulkanContext, 'download', 'download')
wrap(VO.VulkanContext, 'upload', 'upload')
wrap(VO.VulkanContext, '_batch_download', 'batch_download')
wrap(VO.VulkanContext, '_batch_upload_send', 'batch_upload_send')
wrap(VO.BatchRunner, 'commit', 'commit')
wrap(GR.GraphRunner, 'run', 'graph_run')
wrap(GR.GraphRunner, 'set_input', 'set_input')
if hasattr(AN, 'update'):
    wrap(AN, 'update', 'adamw_update')

from _bench_lock import acquire, release
from runtime.train.train import SamplingConfig, train_main
from runtime.models.vits_train import _release_graph_runner

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
if not acquire(LOCK):
    sys.exit(2)
out = os.path.join(ROOT, '_archive', '2026-11-11-cleanup', 'wall_out')
os.makedirs(out, exist_ok=True)
walls = []
import runtime.train.train as TT
_os = TT.train_step

def _t(*a, **k):
    t0 = time.perf_counter()
    r = _os(*a, **k)
    walls.append(time.perf_counter() - t0)
    return r
TT.train_step = _t
try:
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

import numpy as np
w = np.array(walls)
print('\nWALL steps=%d min=%.3f med=%.3f max=%.3f std=%.3f'
      % (len(w), w.min(), np.median(w), w.max(), w.std()))
tot = w.sum()
print('%-18s %9s %9s %10s %8s' % ('tag', 'sum/step', 'calls/step', 'us/call', 'of wall'))
for tag, (s, c) in sorted(ACC.items(), key=lambda kv: -kv[1][0]):
    print('%-18s %9.4f %9.1f %10.1f %7.1f%%'
          % (tag, s / STEPS, c / STEPS, s / max(1, c) * 1e6, s / tot * 100))
print('WALL_PROBE_DONE')