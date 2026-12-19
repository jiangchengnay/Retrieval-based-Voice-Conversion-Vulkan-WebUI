# -*- coding: utf-8 -*-
"""enc_p 反向对照：graph bwd (_forward_graph + bwd 图) vs tape bwd。
用法: python tools/bench/enc_p_bwd_ab.py <mode> <tag> [P]
  mode: graph -> RVC_TRAIN_GRAPH_ENC=1 + ENC_BWD=1
        tape  -> RVC_TRAIN_GRAPH_ENC=0 (默认 tape bp)
对同一 ckpt/输入跑 enc_p 前向+反向，把关键参数梯度存 _diag/encpbwd_<tag>.npz。
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# 2026-11-07：改用本仓刚 zig build 的 DLL，别再指向 D:/tmp_zig_build 的旧引擎
os.environ.setdefault('RVC_CORE_DLL',
                      os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))
for k, v in {'RVC_ADAPTIVE_MODE':'low4g','RVC_TRAIN_BATCH_SIZE':'1','RVC_TRAIN_IN_POOL':'0',
'RVC_OUT_NO_POOL':'1','RVC_TRAIN_GRAPH':'1','RVC_TRAIN_GRAPH_BWD':'1',
'RVC_TRAIN_DISC_SINGLE_BUF':'1','RVC_TRAIN_SKIP_FM_ZEROS':'1',
'RVC_TRAIN_GRAPH_FLOW':'1','RVC_TRAIN_GRAPH_ENCQ':'1','RVC_TRAIN_GRAPH_DEC':'1',
'RVC_TRAIN_ATTN_MATMUL':'1'}.items():
    os.environ[k] = v
os.environ.setdefault('RVC_TRAIN_BR_BWD_FULLGPU','1')
MODE = sys.argv[1] if len(sys.argv) > 1 else 'graph'
TAG = sys.argv[2] if len(sys.argv) > 2 else MODE
P = int(sys.argv[3]) if len(sys.argv) > 3 else 368
if MODE == 'graph':
    os.environ['RVC_TRAIN_GRAPH_ENC'] = '1'
    os.environ['RVC_TRAIN_GRAPH_ENC_BWD'] = '1'
    os.environ.pop('RVC_TRAIN_BR_FWD_ENC', None)
else:
    os.environ['RVC_TRAIN_GRAPH_ENC'] = '0'
    os.environ.pop('RVC_TRAIN_GRAPH_ENC_BWD', None)
    os.environ['RVC_TRAIN_BR_FWD_ENC'] = '1'
from _bench_lock import acquire, release  # noqa: E402
LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
if not acquire(LOCK):
    sys.exit(2)
try:
    import numpy as np
    np.random.seed(0)
    from runtime.train.train import SamplingConfig, build_pretrained
    from runtime.models.vits_train import AutogradTape, _release_graph_runner, _release_chain_br
    net_g, net_d = build_pretrained('assets/pretrained_v2/f0G48k.pth','assets/pretrained_v2/f0D48k.pth',SamplingConfig())
    enc = net_g.enc_p
    B = 1
    D = int(enc.emb_phone_w.shape[1]); n_pitch = int(enc.emb_pitch_w.shape[0])
    phone = np.random.randn(B, P, D).astype(np.float32)
    pitch = np.random.randint(0, n_pitch, (B, P)).astype(np.int64)
    x_mask = np.ones((1, 1, P), dtype=np.float32)
    tape = AutogradTape()
    if MODE == 'graph':
        m, logs = enc._forward_graph(tape, phone, pitch, x_mask)
    else:
        m, logs = enc._forward_br(tape, phone, pitch, x_mask)
    m_np = np.asarray(m).astype(np.float32); logs_np = np.asarray(logs).astype(np.float32)
    seeds = {}
    seeds[id(m)] = np.ones_like(m_np)
    seeds[id(logs)] = np.ones_like(logs_np)
    tape.backward(seeds=seeds)
    def grad(key):
        w = enc.w.get(key)
        if w is None: return None
        return tape.grads.get(id(np.asarray(w)))
    keys = ['enc_p.emb_phone.weight','enc_p.emb_phone.bias','enc_p.emb_pitch.weight',
            'enc_p.proj.weight','enc_p.proj.bias']
    for i in range(enc.n_layers):
        for s in ('conv_q','conv_k','conv_v','conv_o'):
            keys.append(f'enc_p.encoder.attn_layers.{i}.{s}.weight')
            keys.append(f'enc_p.encoder.attn_layers.{i}.{s}.bias')
        keys.append(f'enc_p.encoder.attn_layers.{i}.emb_rel_k')
        keys.append(f'enc_p.encoder.attn_layers.{i}.emb_rel_v')
        for s in ('gamma','beta'):
            keys.append(f'enc_p.encoder.norm_layers_1.{i}.{s}')
            keys.append(f'enc_p.encoder.norm_layers_2.{i}.{s}')
        for s in ('conv_1','conv_2'):
            keys.append(f'enc_p.encoder.ffn_layers.{i}.{s}.weight')
            keys.append(f'enc_p.encoder.ffn_layers.{i}.{s}.bias')
    out = {}
    for k in keys:
        g = grad(k)
        if g is not None:
            out[k.replace('.','_')] = np.asarray(g, np.float32)
    np.savez(os.path.join(ROOT,'_diag',f'encpbwd_{TAG}.npz'), **out)
    print('[ok] mode=%s saved %d grads -> encpbwd_%s.npz' % (MODE, len(out), TAG))
finally:
    try: _release_graph_runner()
    except Exception: pass
    try: _release_chain_br()
    except Exception: pass
    release(LOCK)
print('DONE')
