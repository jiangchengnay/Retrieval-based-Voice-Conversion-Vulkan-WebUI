# -*- coding: utf-8 -*-
"""enc_p attention 12 步反向：numpy 独立前向 + 有限差分 + 解析反向对比。

目标：验证 runtime/models/_enc_p_attn_bwd.py 的 12 步数学是否正确（不依赖 GPU/torch/tape）。

方法：
  1. numpy 复刻 torch 原版 MultiHeadAttention.attention 前向（见 attentions.py L220-388）。
  2. 固定随机 q/k/v（conv 输出）与 used_k/used_v，随机 g_attn_in；
     定义 loss = sum(attn_in * g_attn_in)。
  3. 有限差分（eps=1e-3, float64）算 d(loss)/d(q/k/v/used_k/used_v) 作为真值。
  4. 调用 attn_bwd_12_steps 算解析梯度，逐项 maxdiff。

约定：
  B=1, P=12（小），H=2，kc=6，hid=12，M=2P-1=23。
"""
from __future__ import annotations
import math
import sys

import numpy as np

RVC = r'E:\valkyr-api-python\projects\rvc-vulkan'
sys.path.insert(0, RVC)
from runtime.models._enc_p_attn_bwd import attn_bwd_12_steps  # noqa: E402

rng = np.random.default_rng(0)

B, P, H, kc = 1, 12, 2, 6
hid = H * kc
M = 2 * P - 1
inv_sqrt_kc = np.float32(1.0 / math.sqrt(kc))

# 随机输入（float64 做差分真值，float32 喂 12 步）
q0 = rng.standard_normal((B, hid, P)).astype(np.float64)
k0 = rng.standard_normal((B, hid, P)).astype(np.float64)
v0 = rng.standard_normal((B, hid, P)).astype(np.float64)
used_k0 = rng.standard_normal((1, M, kc)).astype(np.float64)
used_v0 = rng.standard_normal((1, M, kc)).astype(np.float64)
g_attn_in = rng.standard_normal((B, hid, P)).astype(np.float64)

# mask：大部分 valid，第一行前几个位置 masked
mask_arr = np.ones((P, P), np.float32)
neg_arr = np.zeros((P, P), np.float32)
mask_arr[0, 1:] = 0.0
neg_arr[0, 1:] = -1e4


# ---------------- numpy 前向（复刻 torch） ----------------
def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def abs_to_rel(x):
    """[B,H,P,M] -> [B,H,P,P]（_relative_position_to_absolute_position）"""
    B_, H_, P_, M_ = x.shape
    rp1 = np.zeros((B_, H_, P_, M_ + 1), x.dtype)
    rp1[:, :, :, :M_] = x
    rf1 = rp1.reshape(B_, H_, P_ * (M_ + 1))
    rp2 = np.zeros((B_, H_, P_ * (M_ + 1) + P_ - 1), x.dtype)
    rp2[:, :, :P_ * (M_ + 1)] = rf1
    rf2 = rp2.reshape(B_, H_, P_ + 1, M_)
    sl1 = rf2[:, :, :P_, :]
    return sl1[:, :, :, P_ - 1:]


def rel_to_abs(x):
    """[B,H,P,P] -> [B,H,P,M]（_absolute_position_to_relative_position）"""
    B_, H_, P_, _ = x.shape
    rp = np.zeros((B_, H_, P_, P_ + (P_ - 1)), x.dtype)
    rp[:, :, :, :P_] = x
    rp2 = rp.reshape(B_, H_, P_ * (2 * P_ - 1))
    rp3 = np.zeros((B_, H_, P_ * (2 * P_ - 1) + P_), x.dtype)
    rp3[:, :, P_:] = rp2
    rp4 = rp3.reshape(B_, H_, P_, 2 * P_)
    return rp4[:, :, :, 1:]


def unhead(x):
    return x.transpose(0, 1, 3, 2).reshape(B, hid, P)


def fwd_all(q_, k_, v_, used_k_, used_v_, dtype=np.float64):
    q4 = q_.reshape(B, H, kc, P).astype(dtype)
    qp = q4.transpose(0, 1, 3, 2)
    qs = qp * dtype(inv_sqrt_kc)
    k4 = k_.reshape(B, H, kc, P).astype(dtype)
    kp = k4.transpose(0, 1, 3, 2)
    v4 = v_.reshape(B, H, kc, P).astype(dtype)
    vp = v4.transpose(0, 1, 3, 2)

    scores = np.matmul(qs, kp.transpose(0, 1, 3, 2))  # [B,H,P,P]
    rel = np.matmul(qs, used_k_.transpose(0, 2, 1).astype(dtype))  # [B,H,P,M]
    rel_abs = abs_to_rel(rel)
    s_a = scores + rel_abs
    s_m = s_a * mask_arr.astype(dtype)
    s_n = s_m + neg_arr.astype(dtype)
    p_attn = softmax(s_n)

    o1 = np.matmul(p_attn, vp)
    rel_w = rel_to_abs(p_attn)
    o2 = np.matmul(rel_w, used_v_.astype(dtype))
    attn_out = o1 + o2
    attn_in = unhead(attn_out)

    return {
        "p_attn": p_attn, "rel_w": rel_w, "vp": vp, "kp": kp, "qs": qs,
        "used_k": used_k_.astype(dtype), "used_v": used_v_.astype(dtype),
        "attn_in": attn_in,
    }


def loss_of(q_, k_, v_, used_k_, used_v_):
    fwd = fwd_all(q_, k_, v_, used_k_, used_v_, dtype=np.float64)
    return float((fwd["attn_in"] * g_attn_in).sum()), fwd


def num_grad(param0, which, eps=1e-3):
    g = np.zeros_like(param0, dtype=np.float64)
    it = np.nditer(param0, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        old = param0[idx]
        param0[idx] = old + eps
        lp, _ = loss_of(*override(which, param0))
        param0[idx] = old - eps
        lm, _ = loss_of(*override(which, param0))
        param0[idx] = old
        g[idx] = (lp - lm) / (2 * eps)
        it.iternext()
    return g


def override(which, newval):
    if which == 'g_q':      return (newval, k0, v0, used_k0, used_v0)
    if which == 'g_k':      return (q0, newval, v0, used_k0, used_v0)
    if which == 'g_v':      return (q0, k0, newval, used_k0, used_v0)
    if which == 'g_used_k': return (q0, k0, v0, newval, used_v0)
    if which == 'g_used_v': return (q0, k0, v0, used_k0, newval)
    raise ValueError(which)


# ---------------- 解析梯度（调用 12 步） ----------------
_loss32, fwd32 = loss_of(q0, k0, v0, used_k0, used_v0)
fwd32 = {k: np.asarray(vv, np.float32) for k, vv in fwd32.items()}
g12 = attn_bwd_12_steps(
    fwd32, np.asarray(g_attn_in, np.float32),
    B, H, kc, P, hid, mask_arr, inv_sqrt_kc)


def cmp(name, ana, num):
    ana = np.asarray(ana, np.float64).reshape(num.shape)
    d = np.abs(ana - num)
    mx = float(d.max()) if d.size else 0.0
    rms = float(np.sqrt((d ** 2).mean())) if d.size else 0.0
    denom = float(np.abs(num).max()) if num.size else 1.0
    rel = mx / (denom + 1e-30)
    print(f'  [{name:8s}] maxdiff={mx:.3e}  rms={rms:.3e}  '
          f'rel={rel:.3e}  |num|max={denom:.3e}')
    return mx, rel


print('=== 有限差分 vs 12 步解析反向（loss=sum(attn_in*g_attn_in)）===')
thr_abs = 1e-3
thr_rel = 2e-4
results = {}
for name, ana_key, param0 in (
    ('g_q', 'g_q', q0), ('g_k', 'g_k', k0), ('g_v', 'g_v', v0),
    ('g_used_k', 'g_used_k', used_k0), ('g_used_v', 'g_used_v', used_v0),
):
    num = num_grad(param0.copy(), name)
    mx, rel = cmp(name, g12[ana_key], num)
    ok = (mx < thr_abs) and (rel < thr_rel)
    results[name] = (mx, rel, ok)

print()
print('=== 结论 ===')
all_ok = all(v[2] for v in results.values())
for name, (mx, rel, ok) in results.items():
    print(f'  {name:8s}: {"PASS" if ok else "FAIL"}  (maxdiff={mx:.3e}, rel={rel:.3e})')
print()
print('OVERALL:', 'PASS' if all_ok else 'FAIL')

# 额外：单独验证 step4_abs_to_rel_bp 和 step7_rel_to_abs_bp
print()

# 单独验证 rel/abs 位置变换的反向（对应前向 _relative_position_to_absolute_position
# 与 _absolute_position_to_relative_position）。
# 注意：脚本里 abs_to_rel(x) 实际做 [P,M]->[P,P]，rel_to_abs(x) 做 [P,P]->[P,M]，
# 名字按 12 步 step 的语义（"rel_w = abs_to_rel(p_attn)"）取的。
from runtime.models._enc_p_attn_bwd import (  # noqa: E402
    step4_abs_to_rel_bp, step7_rel_to_abs_bp)
print()
print('=== 单独验证 abs_to_rel / rel_to_abs 反向（有限差分）===')

# step7_rel_to_abs_bp 对应前向 rel_abs = abs_to_rel(rel)：
#   输入 g_rel_abs [B,H,P,P]，输出 g_rel [B,H,P,M]
x_rel = rng.standard_normal((B, H, P, M)).astype(np.float64)
g_rel_abs_in = rng.standard_normal((B, H, P, P)).astype(np.float64)
def f7(x_):
    return float((abs_to_rel(x_) * g_rel_abs_in).sum())
g_num7 = np.zeros_like(x_rel)
_eps = 1e-4
_it = np.nditer(x_rel, flags=['multi_index'])
while not _it.finished:
    _idx = _it.multi_index
    _old = x_rel[_idx]
    x_rel[_idx] = _old + _eps
    _lp = f7(x_rel)
    x_rel[_idx] = _old - _eps
    _lm = f7(x_rel)
    x_rel[_idx] = _old
    g_num7[_idx] = (_lp - _lm) / (2 * _eps)
    _it.iternext()
g_ana7 = step7_rel_to_abs_bp(g_rel_abs_in, B, H, P, M)
d7 = np.abs(g_ana7 - g_num7)
print(f'  [step7_rel_to_abs_bp] maxdiff={d7.max():.3e}')

# step4_abs_to_rel_bp 对应前向 rel_w = rel_to_abs(p_attn)：
#   输入 g_rel_w [B,H,P,M]，输出 g_p [B,H,P,P]
x_p = rng.standard_normal((B, H, P, P)).astype(np.float64)
g_rel_w_in = rng.standard_normal((B, H, P, M)).astype(np.float64)
def f4(x_):
    return float((rel_to_abs(x_) * g_rel_w_in).sum())
g_num4 = np.zeros_like(x_p)
_it = np.nditer(x_p, flags=['multi_index'])
while not _it.finished:
    _idx = _it.multi_index
    _old = x_p[_idx]
    x_p[_idx] = _old + _eps
    _lp = f4(x_p)
    x_p[_idx] = _old - _eps
    _lm = f4(x_p)
    x_p[_idx] = _old
    g_num4[_idx] = (_lp - _lm) / (2 * _eps)
    _it.iternext()
g_ana4 = step4_abs_to_rel_bp(g_rel_w_in, B, H, P, M)
d4 = np.abs(g_ana4 - g_num4)
print(f'  [step4_abs_to_rel_bp] maxdiff={d4.max():.3e}')

print()
print('位置变换反向：', 'PASS' if (d7.max() < 1e-3 and d4.max() < 1e-3) else 'FAIL')
