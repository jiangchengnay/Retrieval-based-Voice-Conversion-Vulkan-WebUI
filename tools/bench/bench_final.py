# -*- coding: utf-8 -*-
"""C 路线总账 bench：每配置 >=20 轮，输出完整分布。
用法: python tools/bench/bench_final.py <config> <steps>"""
import os, sys, time
ROOT = r'E:\valkyr-api-python\projects\rvc-vulkan'
sys.path.insert(0, ROOT)
os.environ.setdefault('RVC_CORE_DLL', os.path.join(ROOT, 'engine', 'zig-out', 'bin', 'rvc_core.dll'))
CFG = sys.argv[1] if len(sys.argv) > 1 else 'baseline'
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
B = os.environ.get('BF_B', '3')
BASE = {'RVC_ADAPTIVE_MODE': os.environ.get('BF_ADAPTIVE','low4g'),'RVC_TRAIN_BATCH_SIZE':B,'RVC_TRAIN_IN_POOL':'0',
        'RVC_OUT_NO_POOL':'1','RVC_TRAIN_DISC_SINGLE_BUF':'1','RVC_TRAIN_SKIP_FM_ZEROS':'1',
        'RVC_TRAIN_ATTN_MATMUL':'1'}
G_DISC = {'RVC_TRAIN_GRAPH':'1','RVC_TRAIN_GRAPH_BWD':'1'}
G_DEC  = {'RVC_TRAIN_GRAPH_DEC':'1','RVC_TRAIN_GRAPH_DEC_BWD':'1'}
G_ENCQ = {'RVC_TRAIN_GRAPH_ENCQ':'1'}
G_FLOW = {'RVC_TRAIN_GRAPH_FLOW':'1'}
G_ENC  = {'RVC_TRAIN_GRAPH_ENC':'1'}
G_ENC_BWD = {'RVC_TRAIN_GRAPH_ENC_BWD':'1'}
G_ASYNC = {'RVC_TRAIN_BWD_ASYNC':'1'}   # m4 分析：零代码、单项收益最高
# 2026-11-07 第二轮：三项「已实现但默认关」的传输/调度开关。
# 旧文档（09 §3.1）给的 -0.19s / -0.16s 是 2026-10-05 旧基线口径，
# 当前 full=5.0s/步 地板下必须重测，不得直接引用。
G_C2B3 = {'RVC_C2B3_ON':'1'}                       # disc bwd go/FM 上传批合并
G_CMT = {'RVC_TRAIN_BWD_COMMIT_ASYNC':'1'}         # chain br 异步提交
G_ADAM = {'RVC_TRAIN_ADAM_THREADS':'4'}            # 8 核机，留 4 给主线程/GPU
MATRIX = {
    'baseline': {},
    '+disc': G_DISC,
    '+dec': {**G_DISC, **G_DEC},
    '+encq': {**G_DISC, **G_ENCQ},
    '+flow': {**G_DISC, **G_FLOW},
    '+encp': {**G_DISC, **G_ENC},   # B=1 only，仅前向图化
    '+encbwd': {**G_DISC, **G_ENC, **G_ENC_BWD},  # B=1 only，前向+12步反向
    'full': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW},
    'fullencbwd': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                   **G_ENC, **G_ENC_BWD},
    '+async': {**G_DISC, **G_ASYNC},          # 只叠加判别器图化 + async
    'fullasync': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW, **G_ASYNC},
    # 2026-11-09：disc 图**异步提交**（RVC_TRAIN_GRAPH_ASYNC，注意与上面
    # fullasync 的 BWD_ASYNC 不是同一个开关）。目标：消 64 个 CPU-GPU 同步点（K-104）。
    'fullgasync': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                   'RVC_TRAIN_GRAPH_ASYNC':'1'},
    'fullasyncencbwd': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                        **G_ASYNC, **G_ENC, **G_ENC_BWD},
    # --- 2026-11-07 传输/调度侧 A/B（基线一律 full）---
    'fullc2b3': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW, **G_C2B3},
    'fullcmt': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW, **G_CMT},
    'fulladam': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW, **G_ADAM},
    'fulltune': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                 **G_C2B3, **G_CMT, **G_ADAM},
    'fullopt': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                'RVC_TRAIN_GRAPH_OPT':'1'},  # AdamW 图化（显存风险，独立评估）
    # 2026-11-08：bp 只产节点（不下载）——阶段 0 的主杠杆。
    # 旧判负作废（跑在非图化 hybrid 配置），此处一律在图化 full 上重测。
    'fullgpu': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                'RVC_TRAIN_BR_BWD_FULLGPU':'1'},
    # 2026-11-08：backward 共享梯度累加上 GPU（623 次/步的下载合批）。
    'fullgradadd': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                    'RVC_TRAIN_GRAD_ADD_GPU':'1'},   # 实测判负（K-101）
    # 2026-11-08：叶子梯度延迟下载**已默认开**（K-102），故 full 基线已含它；
    # 这里留一个显式关闭的对照配置用于复核。
    'fullnoleaf': {**G_DISC, **G_DEC, **G_ENCQ, **G_FLOW,
                   'RVC_TRAIN_LEAF_LAZY_GRAD':'0'},
}
# 显式归零所有图化开关：避免继承父进程残留 env 污染 baseline。
# 2026-11-07 修正：旧版只 update 不归零，外部设过 GRAPH_ENC_BWD=1 时
# 跑 baseline 会悄悄走 enc_p 反向，测出来的 -36% 口径不可信。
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
env.update(MATRIX[CFG])
# enc_p 图化路径只支持 B=1，涉及 ENC 的配置自动强制，避免默认 B=3 时崩溃
if CFG in ('+encp', '+encbwd', 'fullencbwd'):
    env['RVC_TRAIN_BATCH_SIZE'] = '1'
for k, v in env.items(): os.environ[k] = v
print('BF_CFG %s B=%s switches=%s' % (
    CFG, env.get('RVC_TRAIN_BATCH_SIZE', B),
    {k: v for k, v in env.items() if k in SWITCH_KEYS and v != '0'}))
from _bench_lock import acquire, release  # noqa: E402
# 2026-11-07：bench 运行时产物不再落 _diag/（AGENTS.md：_diag 只放结论性 md）。
# 锁放 workspaces/（已被 .gitignore 忽略），三个 bench 脚本共用同一把锁。
OUTROOT = os.path.join(ROOT, '_archive', '2026-11-07-cleanup',
                       'bench_products_20261107')
os.makedirs(OUTROOT, exist_ok=True)
LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
# 2026-11-07：改用带陈旧锁清理的互斥；import 也放进 try，避免异常残留锁
if not acquire(LOCK):
    sys.exit(2)
try:
    import json
    import numpy as np; np.random.seed(0)
    from runtime.train.train import SamplingConfig, train_main
    from runtime.models.vits_train import _release_graph_runner
    import runtime.train.train as TT
    walls=[]; losses_log=[]; _os=TT.train_step
    def _t(*a,**k):
        t0=time.perf_counter(); r=_os(*a,**k); walls.append(time.perf_counter()-t0)
        # 数值等价性证据：任何开关 A/B 都必须同时给出逐步 loss 对齐
        try:
            losses_log.append({str(_k): float(_v) for _k, _v in r.items()
                               if isinstance(_v, (int, float))})
        except Exception:
            pass
        return r
    TT.train_step=_t
    exp=os.path.join(ROOT,'workspaces','大肥鱼','大肥鱼1','exp')
    tag=CFG.replace('+','')
    out=os.path.join(OUTROOT,'bf_out_'+tag); os.makedirs(out,exist_ok=True)
    train_main(exp,steps=STEPS,log_interval=99,save_every=STEPS+1,out_dir=out,seed=0,train_d=True,
        g_ckpt=os.path.join(ROOT,'assets','pretrained_v2','f0G48k.pth'),
        d_ckpt=os.path.join(ROOT,'assets','pretrained_v2','f0D48k.pth'),config=SamplingConfig())
    with open(os.path.join(OUTROOT,'bf_steps_'+tag+'.txt'),'w') as f:
        f.write(' '.join('%.3f'%x for x in walls))
    with open(os.path.join(OUTROOT,'loss_'+tag+'.json'),'w',encoding='utf-8') as f:
        json.dump(losses_log, f, ensure_ascii=False)
    print('BF_LOSS_CFG %s first=%s last=%s' % (
        CFG, losses_log[0] if losses_log else {},
        losses_log[-1] if losses_log else {}))
    w=np.array(walls); tail=w[2:] if len(w)>2 else w
    print('BF %s n=%d B=%s'%(CFG,len(walls),env.get('RVC_TRAIN_BATCH_SIZE',B)))
    print('BF_ALL min=%.3f p25=%.3f med=%.3f p75=%.3f max=%.3f range=%.3f std=%.3f'%(
        w.min(),np.percentile(w,25),np.median(w),np.percentile(w,75),w.max(),w.max()-w.min(),w.std()))
    print('BF_TAIL med=%.3f range=%.3f std=%.3f'%(np.median(tail),tail.max()-tail.min(),tail.std()))
finally:
    try: _release_graph_runner()
    except Exception: pass
    release(LOCK)
print('DONE')
