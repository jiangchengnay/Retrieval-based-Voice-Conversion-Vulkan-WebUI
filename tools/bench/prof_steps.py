# -*- coding: utf-8 -*-
"""P18: 干净环境稳态账——用 full 配置跑 N 步并 cProfile。

用法: BF_B=1 .venv/Scripts/python.exe tools/bench/prof_steps.py 10 prof10_clean.prof

与 bench_final.py 的 full 配置一致（同一组开关、同一份数据），
唯一差别是 cProfile 包裹 train_main。cProfile 会放大 Python 侧开销，
故只看相对占比与调用次数，绝对 ms 不作结论。
"""
import cProfile
import os
import sys

ROOT = r'E:\valkyr-api-python\projects\rvc-vulkan'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
PROF = sys.argv[2] if len(sys.argv) > 2 else 'prof%d_clean.prof' % STEPS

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
               'RVC_TRAIN_ADAM_THREADS', 'RVC_TRAIN_GRAPH_OPT',
               'RVC_TRAIN_BR_BWD_FULLGPU', 'RVC_TRAIN_GRAD_ADD_GPU')
env = dict(BASE)
for k in SWITCH_KEYS:
    env[k] = '0'
# 与 bench_final 的 'full' 完全一致
env.update({'RVC_TRAIN_GRAPH': '1', 'RVC_TRAIN_GRAPH_BWD': '1',
            'RVC_TRAIN_GRAPH_DEC': '1', 'RVC_TRAIN_GRAPH_DEC_BWD': '1',
            'RVC_TRAIN_GRAPH_ENCQ': '1', 'RVC_TRAIN_GRAPH_FLOW': '1'})
for k, v in env.items():
    os.environ[k] = v
print('PROF_CFG full B=%s steps=%d out=%s' % (B, STEPS, PROF))

from _bench_lock import acquire, release
from runtime.train.train import SamplingConfig, train_main
from runtime.models.vits_train import _release_graph_runner

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
if not acquire(LOCK):
    sys.exit(2)
out = os.path.join(ROOT, '_archive', '2026-11-11-cleanup', 'prof_out')
os.makedirs(out, exist_ok=True)
prof_path = os.path.join(ROOT, 'workspaces', PROF)
pr = cProfile.Profile()
try:
    pr.enable()
    train_main(os.path.join(ROOT, 'workspaces', '大肥鱼', '大肥鱼1', 'exp'),
               steps=STEPS, log_interval=99, save_every=STEPS + 1,
               out_dir=out, seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
               d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
               config=SamplingConfig())
finally:
    pr.disable()
    pr.dump_stats(prof_path)
    try:
        _release_graph_runner()
    except Exception:
        pass
    release(LOCK)
print('PROF_DONE %s' % prof_path)