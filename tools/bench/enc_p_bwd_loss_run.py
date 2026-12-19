# -*- coding: utf-8 -*-
"""enc_p 反向集成对比：跑 N 步，dump 每步 loss 序列 JSON。

用法: python tools/bench/enc_p_bwd_loss_run.py <tag> [steps]
环境由外部控制：BF_B / RVC_TRAIN_GRAPH_ENC_BWD。

门控链（2026-11-07 修正）：
  _encbwd 判定点在 EncP._forward_graph 内部，因此 **GRAPH_ENC=1 是
  ENC_BWD 生效的前置条件**；单设 ENC_BWD=1 会完全空转（旧版脚本的 bug）。
  A/B 两次运行固定 GRAPH_ENC=1（同为 graph 前向），只让
  RVC_TRAIN_GRAPH_ENC_BWD 在 0/1 之间变化，对照才干净：
    base   : GRAPH_ENC=1, ENC_BWD=0  -> 20 个逐 op tape bp
    encbwd : GRAPH_ENC=1, ENC_BWD=1  -> 单个 numpy 12 步反向 bp
  因此本脚本不再复用 bench_final.py 的 baseline（那个 baseline 走
  _forward_np，会把前向差异混进 A/B）。
"""
import os, sys, json, time

ROOT = r'E:\valkyr-api-python\projects\rvc-vulkan'
sys.path.insert(0, ROOT)
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))

TAG = sys.argv[1] if len(sys.argv) > 1 else 'base'
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
B = os.environ.get('BF_B', '1')
# GRAPH_ENC 必须固定为 1，否则 ENC_BWD 无可达路径。
# A/B 唯一差异留给 RVC_TRAIN_GRAPH_ENC_BWD（由外部决定，此处不覆盖）。
BASE = {'RVC_ADAPTIVE_MODE': 'low4g', 'RVC_TRAIN_BATCH_SIZE': B,
        'RVC_TRAIN_IN_POOL': '0', 'RVC_OUT_NO_POOL': '1',
        'RVC_TRAIN_DISC_SINGLE_BUF': '1', 'RVC_TRAIN_SKIP_FM_ZEROS': '1',
        'RVC_TRAIN_ATTN_MATMUL': '1', 'RVC_TRAIN_GRAPH_ENC': '1'}
for k, v in BASE.items():
    os.environ[k] = v
if os.environ.get('RVC_TRAIN_GRAPH_ENC_BWD', '0').strip() == '1':
    os.environ.pop('RVC_TRAIN_BR_FWD_ENC', None)
else:
    os.environ.pop('RVC_TRAIN_GRAPH_ENC_BWD', None)

from _bench_lock import acquire, release  # noqa: E402
LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
if not acquire(LOCK):
    sys.exit(2)
try:
    import numpy as np
    np.random.seed(0)
    from runtime.train.train import SamplingConfig, train_main
    from runtime.models.vits_train import _release_graph_runner

    exp = os.path.join(ROOT, 'workspaces', '大肥鱼', '大肥鱼1', 'exp')
    out = os.path.join(ROOT, '_archive', '2026-11-07-cleanup',
                       'bench_products_20261107', 'bf_out_loss_' + TAG)
    os.makedirs(out, exist_ok=True)
    r = train_main(
        exp, steps=STEPS, log_interval=1, save_every=STEPS + 1, out_dir=out,
        seed=0, train_d=True,
        g_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0G48k.pth'),
        d_ckpt=os.path.join(ROOT, 'assets', 'pretrained_v2', 'f0D48k.pth'),
        config=SamplingConfig())
    hist = r['history']
    rec = {'tag': TAG, 'steps': STEPS, 'B': B,
           'graphenc': os.environ.get('RVC_TRAIN_GRAPH_ENC', '0'),
           'attn_matmul': os.environ.get('RVC_TRAIN_ATTN_MATMUL', '0'),
           'encbwd': os.environ.get('RVC_TRAIN_GRAPH_ENC_BWD', '0'),
           'loss_total': [float(h['loss_total']) for h in hist],
           'loss_disc': [float(h['loss_disc']) for h in hist],
           'loss_gen': [float(h['loss_gen']) for h in hist],
           'loss_fm': [float(h['loss_fm']) for h in hist],
           'loss_mel': [float(h['loss_mel']) for h in hist],
           'loss_kl': [float(h['loss_kl']) for h in hist]}
    p = os.path.join(ROOT, '_diag', 'loss_' + TAG + '.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=2)
    print('WROTE ' + p)
    print(json.dumps(rec, indent=2))
finally:
    try:
        _release_graph_runner()
    except Exception:
        pass
    release(LOCK)
