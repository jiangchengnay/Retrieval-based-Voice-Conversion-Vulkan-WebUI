# -*- coding: utf-8 -*-
"""runtime/models/vits_train + runtime/train/train 测试（T45/T46）。

覆盖：
    1. PosteriorEncoder（enc_q）前向形状与有限性（真实 f0G48k.pth 权重）；
    2. KL 公式核对（kl_loss_np vs 手算，对应 train/losses.kl_loss）；
    3. MultiPeriodDiscriminator 前向（真实 f0D48k.pth，9 个判别器）形状；
    4. AutogradTape 端到端数值梯度（迷你 tape 网络，验证调度正确性）；
    5. 训练冒烟：单句过拟合（workspaces/_tests/_smoke_train，30 步，可调
       TRAIN_STEPS 环境变量），断言 loss 下降 / 无 NaN / checkpoint 落盘。

用法::

    python runtime/tests_vits_train.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch_compat  # noqa: E402
from runtime.models.vits_train import (  # noqa: E402
    AutogradTape,
    SynthesizerTrnTrain,
    MultiPeriodDiscriminator,
    PosteriorEncoder,
    load_g_weights,
    load_d_weights,
    kl_loss_np,
)
from runtime.models.vits import VitsConfig  # noqa: E402
from runtime import nn_backward as nb  # noqa: E402
from runtime.train.train import (  # noqa: E402
    AdamW,
    SamplingConfig,
    train_step,
    train_main,
    load_samples,
)

G_CKPT = ROOT / "assets" / "pretrained_v2" / "f0G48k.pth"
D_CKPT = ROOT / "assets" / "pretrained_v2" / "f0D48k.pth"
CFG_ARR = [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11],
           [[1, 3, 5], [1, 3, 5], [1, 3, 5]], [12, 10, 2, 2], 512,
           [24, 20, 4, 4], 109, 256, 48000]

RESULTS: list[tuple[str, bool]] = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        raise AssertionError(f"{name} 失败: {detail}")


def _rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# 1) PosteriorEncoder（enc_q）前向
# ---------------------------------------------------------------------------
def test_posterior_encoder():
    print("=== 1. PosteriorEncoder（enc_q）前向 ===")
    w = load_g_weights(torch_compat.load_pth(str(G_CKPT)))
    cfg = VitsConfig(w, CFG_ARR)
    enc_q = PosteriorEncoder(w, cfg)
    rng = _rng(1)
    F = 48
    spec = (np.abs(rng.standard_normal((1, cfg.spec_channels, F))) * 10
            ).astype(np.float32)
    x_mask = np.ones((1, 1, F), dtype=np.float32)
    g = rng.standard_normal((1, cfg.gin_channels, 1)).astype(np.float32)
    tape = AutogradTape()
    z, m, logs = enc_q.forward(tape, spec, x_mask, g)
    z = np.asarray(z)
    m = np.asarray(m)
    logs = np.asarray(logs)
    check("enc_q z 形状", z.shape == (1, 192, F), f"{z.shape}")
    check("enc_q m/logs 形状", m.shape == (1, 192, F) and
          logs.shape == (1, 192, F), f"{m.shape}/{logs.shape}")
    check("enc_q 输出有限", bool(np.isfinite(z).all()
          and np.isfinite(m).all() and np.isfinite(logs).all()))
    # z 与 m/logs 的关系（z = (m + exp(logs)*randn)*mask）
    check("enc_q z 数量级", float(np.abs(z).max()) < 50,
          f"max|z|={float(np.abs(z).max()):.2f}")


# ---------------------------------------------------------------------------
# 2) KL 公式核对
# ---------------------------------------------------------------------------
def test_kl_formula():
    print("=== 2. KL 公式核对（train/losses.kl_loss 仓库实现）===")
    rng = _rng(2)
    B, C, T = 1, 192, 40
    z_p = rng.standard_normal((B, C, T))
    logs_q = rng.standard_normal((B, C, T)) * 0.3 - 1
    m_p = rng.standard_normal((B, C, T)) * 0.5
    logs_p = rng.standard_normal((B, C, T)) * 0.3 - 1
    z_mask = np.ones((B, 1, T), dtype=np.float32)
    z_mask[..., -5:] = 0.0
    got = kl_loss_np(z_p, logs_q, m_p, logs_p, z_mask)
    # 手算（对应 losses.py 公式逐项）
    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * np.exp(-2.0 * logs_p)
    want = float(np.sum(kl * z_mask) / np.sum(z_mask))
    check("kl_loss_np == 手算", abs(got - want) < 1e-5,
          f"{got:.6f} vs {want:.6f}")
    print("  （说明：仓库用 z_p 重参数化版本；标准 VITS KL 见 "
          "infer.module.commons.kl_divergence，二者公式不同）")


# ---------------------------------------------------------------------------
# 3) 判别器前向
# ---------------------------------------------------------------------------
def test_discriminator():
    print("=== 3. MultiPeriodDiscriminator 前向 ===")
    d = load_d_weights(torch_compat.load_pth(str(D_CKPT)))
    mpd = MultiPeriodDiscriminator(d, version="v2")
    rng = _rng(3)
    wave = (rng.standard_normal((1, 1, 17280)) * 0.1).astype(np.float32)
    scores, fmaps = mpd.forward(None, wave)
    check("判别器数量（V2=9）", len(scores) == 9 and len(fmaps) == 9)
    ok = True
    for i, (s, fm) in enumerate(zip(scores, fmaps)):
        ok &= np.isfinite(s).all()
        # DiscriminatorS: 6 convs + post=7；DiscriminatorP: 5 convs + post=6
        ok &= len(fm) == (7 if i == 0 else 6)
    check("判别器输出有限且 fmap 层数（S=7/P=6）", ok)
    # periods 对应判别器 1..8 = [2,3,5,7,11,17,23,37]
    for i, per in enumerate([2, 3, 5, 7, 11, 17, 23, 37]):
        s = scores[i + 1]
        check(f"DiscriminatorP period={per} 输出形状", s.shape[0] == 1 and
              s.shape[1] == 1, f"{s.shape}")


# ---------------------------------------------------------------------------
# 4) AutogradTape 端到端数值梯度（迷你网络）
# ---------------------------------------------------------------------------
def test_tape_numeric():
    print("=== 4. AutogradTape 端到端数值梯度（迷你网络）===")
    rng = _rng(4)
    x = rng.standard_normal((2, 4, 9)).astype(np.float64)
    wc = rng.standard_normal((5, 4, 3)).astype(np.float64)
    bc = rng.standard_normal(5).astype(np.float64)
    wl = rng.standard_normal((6, 5)).astype(np.float64)
    bl = rng.standard_normal(6).astype(np.float64)
    mask = np.ones((1, 1, 9), dtype=np.float64)
    mask[..., -2:] = 0.3

    tape = AutogradTape()
    tape.mark_const(mask)
    h = tape.conv1d(x, wc, bc, padding=1)
    h = tape.gelu(h)
    h = tape.mul(h, mask)
    h = tape.transpose(h, (0, 2, 1))  # [2, 9, 5]
    h = tape.linear(h, wl, bl)  # [2, 9, 6]
    h = tape.tanh(h)
    out = tape.sum(h)

    def fwd(x_, wc_, bc_, wl_, bl_):
        t = AutogradTape()
        h = t.conv1d(x_, wc_, bc_, padding=1)
        h = t.gelu(h)
        h = t.mul(h, mask)
        h = t.transpose(h, (0, 2, 1))
        h = t.linear(h, wl_, bl_)
        h = t.tanh(h)
        return float(np.sum(np.asarray(t.sum(h))))

    tape.backward()
    args = (x, wc, bc, wl, bl)
    for idx, a in enumerate(args):
        num = nb.numerical_grad(
            lambda *aa: fwd(*aa), args, only={idx}, eps=1e-6)[idx]
        g = tape.grad_of(a)
        denom = float(np.abs(num).max()) + 1e-9
        rel = float(np.abs(g - num).max()) / denom
        check(f"tape 梯度 param#{idx}（形状 {a.shape}）", rel < 1e-4,
              f"rel={rel:.2e}")


# ---------------------------------------------------------------------------
# 5) 训练冒烟（单句过拟合）
# ---------------------------------------------------------------------------
def _build_smoke_data(exp_dir):
    """若目录不存在则构造最小数据集（1 句，sine 有音高）。"""
    # BUG-006：音频缺失则即时合成（自包含），不再因缺资产 SKIP
    from runtime._test_assets import ensure_sine16k  # noqa: PLC0415
    wav16 = ensure_sine16k()
    from runtime.dsp.audio_io import load_audio, write_audio
    from runtime.dsp.resample import resample
    from runtime.train.extract_f0 import FeatureInput

    for d in ("0_gt_wavs", "1_16k_wavs", "2a_f0", "2b-f0nsf",
              "3_feature768"):
        os.makedirs(os.path.join(exp_dir, d), exist_ok=True)
    out_gt = os.path.join(exp_dir, "0_gt_wavs", "s0_0.wav")
    if os.path.exists(out_gt):
        return True
    a16 = load_audio(str(wav16), sr=16000)
    a48 = resample(a16, 16000, 48000, method="fft").astype(np.float32)
    write_audio(out_gt, a48, 48000)
    write_audio(os.path.join(exp_dir, "1_16k_wavs", "s0_0.wav"),
                a16.astype(np.float32), 16000)
    fi = FeatureInput(sr=16000, hop=160)
    f0c, f0nsf = fi.get_f0(a16.astype(np.float32), "pm", f0_up_key=0.0)
    np.save(os.path.join(exp_dir, "2a_f0", "s0_0.wav.npy"),
            f0c.astype(np.int32), allow_pickle=False)
    np.save(os.path.join(exp_dir, "2b-f0nsf", "s0_0.wav.npy"),
            f0nsf.astype(np.float32), allow_pickle=False)
    T = len(a16) // 320
    feat = np.random.default_rng(0).standard_normal((T, 768)).astype(
        np.float32)
    np.save(os.path.join(exp_dir, "3_feature768", "s0_0.npy"), feat,
            allow_pickle=False)
    return True


def test_train_smoke():
    print("=== 5. 训练冒烟（单句过拟合）===")
    exp_dir = str(ROOT / "workspaces" / "_tests" / "_smoke_train")
    if not _build_smoke_data(exp_dir):
        print("  SKIP: 缺少 _tmp_test_sine16k.wav")
        RESULTS.append(("train_smoke", True))
        return
    n_steps = int(os.environ.get("TRAIN_STEPS", "24"))
    # BUG-005：小 max_frames 快速冒烟必须同时 lock_frames=0，否则
    # SamplingConfig 默认 lock_frames=368 > max_frames=80 → 主动 raise
    # ValueError（锁定不变量防护），用例此前因此从未真正执行。
    scfg = SamplingConfig(max_frames=80, lock_frames=0)
    start = time.time()
    res = train_main(
        exp_dir, steps=n_steps, g_ckpt=str(G_CKPT), d_ckpt=str(D_CKPT),
        config=scfg, log_interval=max(1, n_steps // 6),
        save_every=n_steps, out_dir=os.path.join(exp_dir, "model"),
        seed=0, train_d=True)
    dt = time.time() - start
    hist = res["history"]
    first, last = hist[0], hist[-1]
    print(f"  {n_steps} 步耗时 {dt:.0f}s")
    print(f"  初始: total={first['loss_total']:.3f} gen={first['loss_gen']:.3f} "
          f"mel={first['loss_mel']:.3f} kl={first['loss_kl']:.3f}")
    print(f"  最终: total={last['loss_total']:.3f} gen={last['loss_gen']:.3f} "
          f"mel={last['loss_mel']:.3f} kl={last['loss_kl']:.3f}")
    check("训练无 NaN", all(np.isfinite(h["loss_total"]) for h in hist))
    check("loss 末端 < 初始（梯度方向正确）",
          last["loss_total"] < first["loss_total"],
          f"{first['loss_total']:.3f} -> {last['loss_total']:.3f}")
    check("gen loss 显著下降（>50%）",
          last["loss_gen"] < 0.5 * first["loss_gen"],
          f"{first['loss_gen']:.3f} -> {last['loss_gen']:.3f}")
    print(f"  （reference）total 降幅 "
          f"{(first['loss_total'] - last['loss_total']) / first['loss_total'] * 100:.1f}%")
    check("checkpoint 已落盘", bool(res["ckpts"]), f"{res['ckpts']}")


def main():
    print("===== runtime/tests_vits_train.py =====")
    t0 = time.time()
    test_posterior_encoder()
    test_kl_formula()
    test_discriminator()
    test_tape_numeric()
    test_train_smoke()
    fails = [n for n, ok in RESULTS if not ok]
    print(f"\n结果: {len(RESULTS) - len(fails)}/{len(RESULTS)} 通过"
          f"（总耗时 {(time.time() - t0):.0f}s）"
          + ("" if not fails else f"，失败: {fails}"))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())