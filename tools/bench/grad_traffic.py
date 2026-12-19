# -*- coding: utf-8 -*-
"""G 步 tape 梯度账：下载总量 / 单发次数 / 批量下载次数，按「是否参数」分。

不改生产代码：hook BatchTensor.__array__/numpy 与 VulkanContext._batch_download，
统计字节数与调用次数（用步数差分，前 1 步建图丢弃）。
用法（项目根）：
  RVC_TRAIN_BATCH_SIZE=3 python tools/bench/grad_traffic.py 3 tag
输出一行 `GRAD_TRAFFIC_JSON {...}`。
"""
import collections
import json
import os
import sys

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
from runtime import vulkan_ops as _vo  # noqa: E402

LOCK = os.path.join(ROOT, 'workspaces', '.train_lock')
OUT = os.path.join(ROOT, '_archive', '2026-12-13-cleanup', 'bench_products_20261213')
os.makedirs(OUT, exist_ok=True)

C = collections.Counter()
_IN_PARAM_IDS = set()
_orig_param = None


def _mark_param_ids(params):
    for _n, a in params.items():
        _IN_PARAM_IDS.add(id(a))


_bt_arr = _vo.BatchTensor.__array__


def _arr(self, dtype=None):
    C['single_calls'] += 1
    C['single_bytes'] += int(getattr(self, '_nbytes', lambda: 0)() if hasattr(self, '_nbytes') else 0)
    n = 1
    for s in self.shape:
        n *= int(s)
    C['single_elems'] += n
    return _bt_arr(self, dtype)


_bt_np = _vo.BatchTensor.numpy


def _np(self):
    n = 1
    for s in self.shape:
        n *= int(s)
    C['np_calls'] += 1
    C['np_elems'] += n
    return _bt_np(self)


_vo.BatchTensor.__array__ = _arr
_vo.BatchTensor.numpy = _np

_bdl = _vo.VulkanContext._batch_download


def _bdl_w(self, items, max_bytes=64 << 20):
    C['batch_calls'] += 1
    for _buf, sh in items:
        n = 1
        for s in sh:
            n *= int(s)
        C['batch_elems'] += n
    return _bdl(self, items, max_bytes=max_bytes)


_vo.VulkanContext._batch_download = _bdl_w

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

per_step = {k: round(v / max(1, STEPS), 2) for k, v in C.items()}
out = dict(tag=TAG, batch=os.environ.get('RVC_TRAIN_BATCH_SIZE'), steps=STEPS,
           raw=dict(C), per_step=per_step,
           per_step_MB=dict(
               single_MB=round(C['single_elems'] * 4 / 1048576 / max(1, STEPS), 2),
               batch_MB=round(C['batch_elems'] * 4 / 1048576 / max(1, STEPS), 2)))
path = os.path.join(OUT, 'grad_traffic_%s.json' % TAG)
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('GRAD_TRAFFIC_JSON ' + json.dumps(out, ensure_ascii=False))
