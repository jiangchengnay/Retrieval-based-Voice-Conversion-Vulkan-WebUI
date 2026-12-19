# -*- coding: utf-8 -*-
"""process_time CPU judge (K-218) for enc dense graph A/B."""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
os.environ.setdefault('RVC_CORE_DLL', os.path.join(ROOT,'engine','zig-out','bin','rvc_core.dll'))
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
B = os.environ.get('BF_B','1')
BASE = {'RVC_ADAPTIVE_MODE':'low4g','RVC_TRAIN_BATCH_SIZE':B,
'RVC_TRAIN_IN_POOL':'0','RVC_OUT_NO_POOL':'1','RVC_TRAIN_DISC_SINGLE_BUF':'1',
'RVC_TRAIN_SKIP_FM_ZEROS':'1','RVC_TRAIN_ATTN_MATMUL':'1','RVC_TRAIN_GRAPH':'1',
'RVC_TRAIN_GRAPH_BWD':'1','RVC_TRAIN_GRAPH_DEC':'1','RVC_TRAIN_GRAPH_DEC_BWD':'1',
'RVC_TRAIN_GRAPH_ENCQ':'1','RVC_TRAIN_GRAPH_FLOW':'1','RVC_TRAIN_GRAPH_ENC':'1',
'RVC_TRAIN_GRAPH_ENC_BWD':'1'}
for k,v in BASE.items(): os.environ[k]=v
from _bench_lock import acquire, release
from runtime.train.train import SamplingConfig, train_main
from runtime.models.vits_train import _release_graph_runner
LOCK = os.path.join(ROOT,'workspaces','.train_lock')
if not acquire(LOCK): sys.exit(2)
tag = os.environ.get('RVC_TRAIN_ENC_DENSE_BWD_GRAPH','0')
out = os.path.join(ROOT,'_archive','2026-11-11-cleanup','bench_products_20261128','proc_'+tag)
os.makedirs(out, exist_ok=True)
cpu=[]; wall=[]; first=[True]
import runtime.train.train as TT
_orig = TT.train_step
def _t(*a, **k):
    t0=time.process_time(); w0=time.perf_counter()
    r=_orig(*a, **k)
    c=time.process_time()-t0; w=time.perf_counter()-w0
    if first[0]: first[0]=False
    else: cpu.append(c); wall.append(w)
    return r
TT.train_step=_t
try:
    train_main(os.path.join(ROOT,'workspaces','大肥鱼','大肥鱼1','exp'),
               steps=STEPS, log_interval=99, save_every=STEPS+1, out_dir=out,
               seed=0, train_d=True,
               g_ckpt=os.path.join(ROOT,'assets','pretrained_v2','f0G48k.pth'),
               d_ckpt=os.path.join(ROOT,'assets','pretrained_v2','f0D48k.pth'),
               config=SamplingConfig())
finally:
    try: _release_graph_runner()
    except Exception: pass
    release(LOCK)
import numpy as np
c=np.array(cpu); w=np.array(wall)
print('PROCPROBE tag=%s n=%d cpu_med=%.3f cpu_mean=%.3f wall_med=%.3f' % (
      tag, len(c), float(np.median(c)), float(np.mean(c)), float(np.median(w))))
