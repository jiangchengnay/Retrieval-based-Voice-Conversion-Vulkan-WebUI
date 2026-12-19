# -*- coding: utf-8 -*-
"""enc_p attention 反向 12 步（纯 numpy，供 vits_train._forward_graph_enc_bwd 用）。

形状：B=batch, H=heads, kc=k_channels, P=phoneme_len, M=2P-1, hid=H*kc。
所有函数只做数值计算，不碰 tape / GPU。
"""
from __future__ import annotations

import numpy as np


def step0_attn_in_bp(g_attn_in, B, H, kc, P):
    """attn_in = reshape(permute(attn_out)) bp。[B,hid,P] → [B,H,P,kc]"""
    g_attn_in = np.asarray(g_attn_in, np.float32)
    g_attn_in4 = g_attn_in.reshape(B, H, kc, P)
    return np.ascontiguousarray(g_attn_in4.transpose(0, 1, 3, 2))


def step1_attn_out_bp(g_attn_out):
    """attn_out = o1 + o2 bp（copy 两支同形）。"""
    return g_attn_out, g_attn_out


def step2_o1_bp(g_o1, p_attn, vp):
    """o1 = p_attn @ vp bp。返回 (g_p [B,H,P,P], g_vp [B,H,P,kc])。"""
    g_p = np.matmul(g_o1, vp.transpose(0, 1, 3, 2))
    g_vp = np.matmul(p_attn.transpose(0, 1, 3, 2), g_o1)
    return np.ascontiguousarray(g_p), np.ascontiguousarray(g_vp)


def step3_o2_bp(g_o2, rel_w, used_v):
    """o2 = rel_w @ used_v bp。返回 (g_rel_w [B,H,P,M], g_used_v [1,M,kc])。"""
    g_rel_w = np.matmul(g_o2, used_v.transpose(0, 2, 1))
    g_used_v_full = np.matmul(rel_w.transpose(0, 1, 3, 2), g_o2)
    g_used_v = g_used_v_full.sum(axis=(0, 1)).astype(np.float32)[None]
    return np.ascontiguousarray(g_rel_w), np.ascontiguousarray(g_used_v)


def step4_abs_to_rel_bp(g_rel_w, B, H, P, M):
    """abs_to_rel(p_attn) = rel_w bp（numpy pad/slice 链逆）。返回 g_p_from_rel。"""
    g_rel_w = np.asarray(g_rel_w, np.float32)
    g_rwf2 = np.zeros((B, H, P, 2 * P), np.float32)
    g_rwf2[:, :, :, 1:2 * P] = g_rel_w
    g_rw2 = g_rwf2.reshape(B, H, P * (2 * P))
    g_rwf1 = g_rw2[:, :, P:]
    g_rw1 = g_rwf1.reshape(B, H, P, 2 * P - 1)
    g_p_from_rel = np.ascontiguousarray(g_rw1[:, :, :, :P])
    return g_p_from_rel


def step4b_add(g_p_from_o1, g_p_from_rel):
    """p_attn 梯度累加（op3 add）。"""
    return np.ascontiguousarray(g_p_from_o1 + g_p_from_rel)


def step5_softmax_bp(g_p_total, p_attn):
    """softmax(s_n) = p_attn bp。返回 g_sn。"""
    sum_gy = (g_p_total * p_attn).sum(axis=-1, keepdims=True)
    return np.ascontiguousarray(p_attn * (g_p_total - sum_gy))


def step6a_add_neg_bp(g_sn):
    """s_n = s_m + neg bp（copy）。返回 g_sm。"""
    return g_sn


def step6b_mul_mask_bp(g_sm, mask_arr):
    """s_m = s_a * mask bp（numpy 广播乘）。返回 g_sa。"""
    return np.ascontiguousarray(g_sm * mask_arr)


def step6c_add_bp(g_sa):
    """s_a = scores + rel_abs bp（copy 两支）。"""
    return g_sa, g_sa


def step7_rel_to_abs_bp(g_rel_abs, B, H, P, M):
    """rel_to_abs(rel) = rel_abs bp。返回 g_rel [B,H,P,M]。"""
    g_rel_abs = np.asarray(g_rel_abs, np.float32)
    g_sl1 = np.zeros((B, H, P, 2 * P - 1), np.float32)
    g_sl1[:, :, :, P - 1:2 * P - 1] = g_rel_abs
    g_rf2 = np.zeros((B, H, P + 1, 2 * P - 1), np.float32)
    g_rf2[:, :, 0:P, :] = g_sl1
    g_rp2 = g_rf2.reshape(B, H, (P + 1) * (2 * P - 1))
    g_rf1 = g_rp2[:, :, :P * (2 * P)]
    g_rp1 = g_rf1.reshape(B, H, P, 2 * P)
    g_rel = np.ascontiguousarray(g_rp1[:, :, :, :M])
    return g_rel


def step8_scores_bp(g_scores, qs, kp):
    """scores = qs @ kp^T bp。返回 (g_qs [B,H,P,kc], g_kp [B,H,P,kc])。"""
    g_qs = np.matmul(g_scores, kp)
    g_kp = np.matmul(g_scores.transpose(0, 1, 3, 2), qs)
    return np.ascontiguousarray(g_qs), np.ascontiguousarray(g_kp)


def step9_rel_bp(g_rel, qs, used_k):
    """rel = qs @ used_k^T bp。返回 (g_qs [B,H,P,kc], g_used_k [1,M,kc])。"""
    g_qs = np.matmul(g_rel, used_k)
    g_used_k_full = np.matmul(qs.transpose(0, 1, 3, 2), g_rel)
    g_used_k = g_used_k_full.transpose(0, 1, 3, 2).sum(
        axis=(0, 1)).astype(np.float32)[None]
    return np.ascontiguousarray(g_qs), np.ascontiguousarray(g_used_k)


def step10_mul_const_bp(g_qs, inv_sqrt_kc):
    """qs = qp * inv_sqrt_kc bp（标量乘）。返回 g_qp。"""
    return np.ascontiguousarray(g_qs * np.float32(inv_sqrt_kc))


def step11_unhead_bp(g_qp, g_kp, g_vp, B, H, hid, P, kc):
    """分头逆组装（numpy 视图）。返回 (g_q, g_k, g_v) 均 [B,hid,P]。"""
    g_q = np.ascontiguousarray(
        g_qp.transpose(0, 1, 3, 2).reshape(B, hid, P))
    g_k = np.ascontiguousarray(
        g_kp.transpose(0, 1, 3, 2).reshape(B, hid, P))
    g_v = np.ascontiguousarray(
        g_vp.transpose(0, 1, 3, 2).reshape(B, hid, P))
    return g_q, g_k, g_v


def attn_bwd_12_steps(fwd, g_attn_in, B, H, kc, P, hid, mask_arr,
                      inv_sqrt_kc):
    """enc_p attention 反向 12 步（纯 numpy）。

    fwd 需含：p_attn [B,H,P,P]、rel_w [B,H,P,M]、vp/kp/qs [B,H,P,kc]、
             used_k/used_v [1,M,kc]。
    g_attn_in: [B,hid,P] numpy。
    返回 dict：g_q/g_k/g_v [B,hid,P]、g_used_k/g_used_v [1,M,kc]。
    """
    M = 2 * P - 1
    g_attn_out = step0_attn_in_bp(g_attn_in, B, H, kc, P)
    g_o1, g_o2 = step1_attn_out_bp(g_attn_out)
    g_p_from_o1, g_vp = step2_o1_bp(g_o1, fwd["p_attn"], fwd["vp"])
    g_rel_w, g_used_v = step3_o2_bp(g_o2, fwd["rel_w"], fwd["used_v"])
    g_p_from_rel = step4_abs_to_rel_bp(g_rel_w, B, H, P, M)
    g_p_total = step4b_add(g_p_from_o1, g_p_from_rel)
    g_sn = step5_softmax_bp(g_p_total, fwd["p_attn"])
    g_sm = step6a_add_neg_bp(g_sn)
    g_sa = step6b_mul_mask_bp(g_sm, mask_arr)
    g_scores, g_rel_abs = step6c_add_bp(g_sa)
    g_rel = step7_rel_to_abs_bp(g_rel_abs, B, H, P, M)
    g_qs_8, g_kp = step8_scores_bp(g_scores, fwd["qs"], fwd["kp"])
    g_qs_9, g_used_k = step9_rel_bp(g_rel, fwd["qs"], fwd["used_k"])
    g_qs = np.ascontiguousarray(g_qs_8 + g_qs_9)
    g_qp = step10_mul_const_bp(g_qs, inv_sqrt_kc)
    g_q, g_k, g_v = step11_unhead_bp(g_qp, g_kp, g_vp, B, H, hid, P, kc)
    return {
        "g_q": g_q, "g_k": g_k, "g_v": g_v,
        "g_used_k": g_used_k, "g_used_v": g_used_v,
    }
