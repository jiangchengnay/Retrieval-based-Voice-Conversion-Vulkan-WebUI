# -*- coding: utf-8 -*-
"""提交计数探针：用引擎硬件时间戳统计「每步真实提交次数」与「GPU 忙碌占比」。

这是 `docs/14` 阶段 1（提交层重构）的**基线测量**。验收目标「反向提交 40→≤8」
必须先用本脚本量出真实值——此前文档里的"40 次"来自 BWD-PROF 的 bp 算子计数，
不是提交计数，口径不同，不可混用。

用法:
    .venv/Scripts/python.exe tools/bench/submit_probe.py [steps] [config]

环境:
    BF_B=1        指定 batch（默认 1）
    config        同 bench_final.py 的配置名（默认 full）

输出:
    TS_BEFORE / TS_AFTER / TS_DELTA per_step=... busy_ratio=...

注意:
    RVC_TS=1 会启用 timestamp query（measure-only），**有轻微额外开销**，
    因此本脚本的数字只用于「提交次数 / GPU 占比」这类计数口径，
    **不要拿它的 wall 当性能结论**（性能结论一律用 bench_final.py 不带 RVC_TS 跑）。
"""
import os
import sys
import time

ROOT = r'E:\valkyr-api-python\projects\rvc-vulkan'
sys.path.insert(0, ROOT)
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
CFG = sys.argv[2] if len(sys.argv) > 2 else 'full'
B = os.environ.get('BF_B', '1')

BASE = {'RVC_ADAPTIVE_MODE': 'low4g', 'RVC_TRAIN_BATCH_SIZE': B,
        'RVC_TRAIN_IN_POOL': '0', 'RVC_OUT_NO_POOL': '1',
        'RVC_TRAIN_DISC_SINGLE_BUF': '1', 'RVC_TRAIN_SKIP_FM_ZEROS': '1',
        'RVC_TRAIN_ATTN_MATMUL': '1'}
G_DISC = {'RVC_TRAIN_GRAPH': '1', 'RVC_TRAIN_GRAPH_BWD': '1'}
G_DEC = {'RVC_TRAIN_GRAPH_DEC': '1', 'RVC_TRAIN_GRAPH_DEC_BWD': '1'}
G_ENCQ = {'RVC_TRAIN_GRAPH_ENCQ': '1'}
G_FLOW = {'RVC_TRAIN_GRAPH_FLOW': '1'}
G_ENC = {'RVC_TRAIN_GRAPH_ENC': '1'}
G_ENC_BWD = {'RVC_TRAIN_GRAPH_ENC_BWD': '1'}
G_ADAM = {'RVC_TRAIN_ADAM_THREADS': '4'}
MATRIX = {
    'baseline': {},
    'full': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW},
    'fulladam': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW, **G_ADAM},
    'fullencbwd': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW, **G_ENC, **G_ENC_BWD},
    'fullgpu': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW, 'RVC_TRAIN_BR_BWD_FULLGPU': '1'},
}
SWITCH_KEYS = ('RVC_TRAIN_GRAPH', 'RVC_TRAIN_GRAPH_BWD',
               'RVC_TRAIN_GRAPH_DEC', 'RVC_TRAIN_GRAPH_DEC_BWD',
               'RVC_TRAIN_GRAPH_ENCQ', 'RVC_TRAIN_GRAPH_FLOW',
               'RVC_TRAIN_GRAPH_ENC', 'RVC_TRAIN_GRAPH_ENC_BWD',
               'RVC_TRAIN_BWD_ASYNC', 'RVC_TRAIN_GRAPH_ASYNC',
               'RVC_C2B3_ON', 'RVC_TRAIN_BWD_COMMIT_ASYNC',
               'RVC_TRAIN_ADAM_THREADS', 'RVC_TRAIN_GRAPH_OPT',
               'RVC_TRAIN_BR_BWD_FULLGPU')
if CFG not in MATRIX:
    print('未知配置 %r，可选: %s' % (CFG, ', '.join(MATRIX)))
    sys.exit(2)

env = dict(BASE)
for k in SWITCH_KEYS:
    env[k] = '0'
env.update(MATRIX[CFG])
if CFG == 'fullencbwd':
    env['RVC_TRAIN_BATCH_SIZE'] = '1'
env['RVC_TS'] = '1'          # 必须在引擎创建前生效
for k, v in env.items():
    os.environ[k] = v

print('TS_CFG %s B=%s steps=%d switches=%s' % (
    CFG, env['RVC_TRAIN_BATCH_SIZE'], STEPS,
    {k: v for k, v in env.items() if k in SWITCH_KEYS and v != '0'}))

from _bench_lock import acquire, release  # noqa: E402

OUTROOT = os.path.join(ROOT, '_archive', '2026-11-07-cleanup',
                       'bench_products_20261107')
os.makedirs(OUTROOT, exist_ok=True)
LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
if not acquire(LOCK):
    sys.exit(2)

try:
    import ctypes
    import numpy as np
    np.random.seed(0)
    from runtime.train.train import SamplingConfig, train_main
    from runtime.models.vits_train import _release_graph_runner, _graph_runner
    import runtime.train.train as TT
    import runtime._vulkan as vk

    def _ctx_handle():
        """定位训练实际使用的引擎句柄（VulkanContext._handle）。"""
        try:
            r = _graph_runner()
            if r is not None and getattr(r, 'ctx', None) is not None:
                return int(r.ctx._handle)
        except Exception:
            pass
        from runtime.vulkan_ops import get_context
        return int(get_context()._handle)

    def _ts(h):
        busy = ctypes.c_int64(0)
        subs = ctypes.c_int64(0)
        rc = vk.get_dll().rvc_ts_stats(int(h), ctypes.byref(busy), ctypes.byref(subs))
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
    exp = os.path.join(ROOT, 'workspaces', '大肥鱼', '大肥鱼1', 'exp')
    tag = CFG.replace('+', '')
    out = os.path.join(OUTROOT, 'bf_out_' + tag)
    os.makedirs(out, exist_ok=True)

    # 预热 1 步（建图 / alloc 不计入计数窗口）
    if STEPS < 2:
        print('steps 至少为 2（第 1 步预热不计）')
        sys.exit(2)

    train_main(exp, steps=1, log_interval=99, save_every=9999, out_dir=out,
               seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
               d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
               config=SamplingConfig())
    h = _ctx_handle()
    busy0, subs0 = _ts(h)
    walls.clear()
    print('TS_BEFORE busy_ms=%.1f submits=%d' % (busy0 / 1e6, subs0))

    train_main(exp, steps=STEPS, log_interval=99, save_every=9999, out_dir=out,
               seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
               d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
               config=SamplingConfig())

    busy1, subs1 = _ts(h)
    d_busy = busy1 - busy0
    d_subs = subs1 - subs0
    w = np.array(walls)
    n = max(len(w), 1)
    wall_total = float(w.sum())
    print('TS_AFTER  busy_ms=%.1f submits=%d' % (busy1 / 1e6, subs1))
    print('TS_DELTA  steps=%d submits=%d per_step=%.1f busy_ms=%.1f busy_per_step_ms=%.1f'
          % (n, d_subs, d_subs / n, d_busy / 1e6, d_busy / 1e6 / n))
    if wall_total > 0:
        print('TS_RATIO  gpu_busy_ratio=%.1f%% wall_s=%.3f wall_per_step_s=%.3f'
              % (100.0 * (d_busy / 1e9) / wall_total, wall_total, wall_total / n))
    print('TS_NOTE   RVC_TS=1 有额外开销，本输出只作提交次数/占比口径，不作性能结论')
finally:
    try:
        _release_graph_runner()
    except Exception:
        pass
    release(LOCK)
print('DONE')
