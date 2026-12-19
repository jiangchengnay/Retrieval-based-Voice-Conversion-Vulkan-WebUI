# -*- coding: utf-8 -*-
"""weight_norm 训练侧参数化测试（P2）：``runtime/models/vits_train.py``。

运行方式::

    python runtime/models/tests_weightnorm_train.py

背景：训练侧（vits_train.py）改为与原版 torch ``nn.utils.weight_norm`` 一致的
``weight_g + weight_v`` 双参数训练——dec.ups / dec.resblocks.convs / flow WN /
enc_q.enc 等层加载为 ``weight_v + weight_g``，前向经 ``AutogradTape.
deweight_norm`` 还原 ``W = w_v * (w_g / ||w_v||_2)``，反向对 g/v 手写梯度。

测试内容：
1. 参数化前向还原：``tape.deweight_norm(w_v, w_g)`` 与 ``vits._deweight_norm``
   逐元素一致（真实 f0G48k.pth 的 dec.ups / resblocks / flow WN 键，<1e-6）；
2. tape 反向数值梯度对照：对 ``W = deweight_norm(g, v)`` 的标量损失，``w_v`` /
   ``w_g`` 的解析梯度 vs ``nn_backward.numerical_grad`` 中心差分（<1e-4）；
3. 训练步进：用 weight_norm 参数化做 3 步真实训练（f0G48k/f0D48k 底模 +
   workspaces/_tests/_smoke_train 数据），断言 loss 下降、无 NaN、checkpoint 落盘且键
   直接为 ``weight_v``/``weight_g``（训练产物即推理格式，savee 无需转换）。

**本模块禁止 import torch / faiss**。
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "runtime") not in sys.path:
    sys.path.insert(0, str(ROOT / "runtime"))  # tests_vits_train 等模块

import torch_compat  # noqa: E402
from runtime import nn_backward as nb  # noqa: E402
from runtime.models.vits import VitsConfig, _deweight_norm  # noqa: E402
from runtime.models.vits_train import (  # noqa: E402
    AutogradTape,
    SynthesizerTrnTrain,
    _reparam_weight_norm,
    load_g_weights,
)
from runtime.train.train import (  # noqa: E402
    SamplingConfig,
    train_main,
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


def _wn_keys(w: dict) -> list:
    return sorted(k for k in w if k.endswith(".weight_v"))


def check_reparam_forward() -> None:
    """load_g_weights 参数化 + 前向还原与 _deweight_norm 数值一致。"""
    print("=== 1. 参数化加载与前向还原 ===")
    w = load_g_weights(torch_compat.load_pth(str(G_CKPT)))
    wv = _wn_keys(w)
    check("G 权重含 weight_v 键", len(wv) == 137, f"weight_v={len(wv)}")
    check("weight_norm 层无还原后的 .weight 键",
          "dec.ups.0.weight" not in w and "dec.resblocks.0.convs1.0.weight"
          not in w and "flow.flows.0.enc.cond_layer.weight" not in w)
    check("普通层保持 .weight 键",
          "dec.conv_pre.weight" in w and "dec.noise_convs.0.weight" in w
          and "enc_q.pre.weight" in w)
    # 逐键对照：tape.deweight_norm(v, g) == vits._deweight_norm(v, g)
    max_err = 0.0
    for k in wv:
        base = k[:-9]
        g = w.get(base + ".weight_g")
        v = w[k]
        tape = AutogradTape()
        out = np.asarray(tape.deweight_norm(np.asarray(v), np.asarray(g)))
        ref = _deweight_norm(np.asarray(v), np.asarray(g))
        err = float(np.abs(out.astype(np.float64) - ref.astype(np.float64)).max())
        max_err = max(max_err, err)
        if err > 1e-6:
            raise AssertionError(f"{base} 还原误差 {err:.2e} > 1e-6")
    check("137 个 weight_norm 键前向还原一致（max err）", max_err < 1e-6,
          f"{max_err:.2e}")
    # VitsConfig 用参数化 dict 可正常解析
    cfg = VitsConfig(w, CFG_ARR)
    check("VitsConfig 解析参数化权重", cfg.n_ups == 4 and
          cfg.upsample_kernels == [24, 20, 4, 4])
    # 普通权重 checkpoint 也能参数化（_reparam_weight_norm 拆分路径）
    plain = {k: v for k, v in w.items()}
    for k in _wn_keys(w):
        base = k[:-9]
        plain[base + ".weight"] = _deweight_norm(np.asarray(w[k]),
                                                 np.asarray(w[base + ".weight_g"]))
        plain.pop(k)
        plain.pop(base + ".weight_g")
    rep = _reparam_weight_norm(plain)
    check("普通权重 checkpoint 拆出 weight_v/weight_g",
          all(f"{k[:-9]}.weight_v" in rep for k in _wn_keys(w))
          and "dec.conv_pre.weight" in rep)
    max_err2 = 0.0
    for k in _wn_keys(w):
        base = k[:-9]
        tape = AutogradTape()
        out = np.asarray(tape.deweight_norm(np.asarray(rep[base + ".weight_v"]),
                                            np.asarray(rep[base + ".weight_g"])))
        ref = _deweight_norm(np.asarray(w[base + ".weight_v"]),
                             np.asarray(w[base + ".weight_g"]))
        max_err2 = max(max_err2,
                       float(np.abs(out.astype(np.float64)
                                    - ref.astype(np.float64)).max()))
    check("普通权重 → g/v 再还原 与原始 g/v 还原一致", max_err2 < 1e-6,
          f"{max_err2:.2e}")


def check_tape_numeric() -> None:
    """deweight_norm 反向数值梯度对照（纯 op + conv 端到端）。"""
    print("=== 2. deweight_norm 反向数值梯度 ===")
    rng = np.random.default_rng(7)
    v3 = (rng.standard_normal((5, 3, 4)) * 0.7).astype(np.float64)
    g1 = (np.abs(rng.standard_normal(5)) + 0.5).astype(np.float64)
    x = (rng.standard_normal((2, 3, 9)) * 0.5).astype(np.float64)
    b = (rng.standard_normal(5) * 0.3).astype(np.float64)
    go = (rng.standard_normal((2, 5, 8)) * 0.4).astype(np.float64)

    # 2a) 纯 op：loss = sum(deweight_norm(v, g))
    def fwd_plain(vv, gg):
        t = AutogradTape()
        return float(np.sum(np.asarray(t.deweight_norm(vv, gg))))

    t = AutogradTape()
    t.deweight_norm(v3, g1)
    t.backward()
    num = nb.numerical_grad(fwd_plain, (v3, g1), eps=1e-6)
    rv = float(np.abs(t.grad_of(v3) - num[0]).max()) / (
        float(np.abs(num[0]).max()) + 1e-9)
    rg = float(np.abs(t.grad_of(g1) - num[1]).max()) / (
        float(np.abs(num[1]).max()) + 1e-9)
    check("纯 op 梯度（v）", rv < 1e-5, f"rel={rv:.2e}")
    check("纯 op 梯度（g）", rg < 1e-5, f"rel={rg:.2e}")

    # 2b) conv 端到端：loss = sum(conv1d(x, deweight(v,g), b) * go)
    def fwd_conv(vv, gg, xx, bb):
        t = AutogradTape()
        W = t.deweight_norm(vv, gg)
        h = t.conv1d(xx, W, bb, padding=1)
        return float(np.sum(np.asarray(h) * go))

    t = AutogradTape()
    W = t.deweight_norm(v3, g1)
    h = t.conv1d(x, W, b, padding=1)
    t.backward(seeds={id(h): go})
    num = nb.numerical_grad(fwd_conv, (v3, g1, x, b), only={0, 1}, eps=1e-6)
    rv = float(np.abs(t.grad_of(v3) - num[0]).max()) / (
        float(np.abs(num[0]).max()) + 1e-9)
    rg = float(np.abs(t.grad_of(g1) - num[1]).max()) / (
        float(np.abs(num[1]).max()) + 1e-9)
    check("conv 端到端梯度（v）", rv < 1e-4, f"rel={rv:.2e}")
    check("conv 端到端梯度（g）", rg < 1e-4, f"rel={rg:.2e}")


def _ensure_smoke_data(exp_dir: str) -> bool:
    """构造最小训练数据集（复用 tests_vits_train 的构建逻辑）。"""
    from tests_vits_train import _build_smoke_data
    return _build_smoke_data(exp_dir)


def check_train_steps() -> None:
    """weight_norm 参数化 3 步训练：loss 下降、无 NaN、checkpoint 为 g/v。"""
    print("=== 3. 参数化训练步进（3 步）===")
    exp_dir = str(ROOT / "workspaces" / "_tests" / "_smoke_train")
    if not _ensure_smoke_data(exp_dir):
        print("  SKIP: 缺少 _tmp_test_sine16k.wav")
        RESULTS.append(("train_steps", True))
        return
    # BUG-005：小 max_frames 需配 lock_frames=0
    scfg = SamplingConfig(max_frames=80, lock_frames=0)
    out_dir = os.path.join(exp_dir, "model_wt")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    res = train_main(
        exp_dir, steps=3, g_ckpt=str(G_CKPT), d_ckpt=str(D_CKPT),
        config=scfg, log_interval=1, save_every=3, out_dir=out_dir,
        seed=0, train_d=True)
    dt = time.time() - t0
    hist = res["history"]
    first, last = hist[0], hist[-1]
    print(f"  3 步耗时 {dt:.0f}s：total {first['loss_total']:.3f} -> "
          f"{last['loss_total']:.3f}")
    check("训练无 NaN", all(np.isfinite(h["loss_total"]) for h in hist))
    check("loss 下降", last["loss_total"] < first["loss_total"],
          f"{first['loss_total']:.3f} -> {last['loss_total']:.3f}")
    check("checkpoint 落盘", bool(res["ckpts"]), f"{res['ckpts']}")
    ckpt = res["ckpts"][0]
    with np.load(ckpt, allow_pickle=False) as z:
        keys = set(z.files)
    check("checkpoint 键为 weight_v/weight_g（推理格式）",
          "dec.ups.0.weight_v" in keys and "dec.ups.0.weight_g" in keys
          and "dec.resblocks.0.convs1.0.weight_v" in keys
          and "flow.flows.0.enc.cond_layer.weight_g" in keys
          and "dec.conv_pre.weight" in keys,
          f"共 {len(keys)} 键")


def main() -> None:
    print("===== runtime/models/tests_weightnorm_train.py =====")
    t0 = time.time()
    check_reparam_forward()
    check_tape_numeric()
    check_train_steps()
    fails = [n for n, ok in RESULTS if not ok]
    print(f"\n结果: {len(RESULTS) - len(fails)}/{len(RESULTS)} 通过"
          f"（总耗时 {(time.time() - t0):.0f}s）"
          + ("" if not fails else f"，失败: {fails}"))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
