# -*- coding: utf-8 -*-
"""HuBERT encode 分阶段性能画像（优化前后对比用）。

运行：``python runtime/models/profile_hubert.py``（工作目录 projects/rvc-vulkan）

自动设置 ``RVC_HUBERT_PROFILE=1`` 让 hubert.py 记录分阶段耗时，对
2s（T=99）与 10s（T=499）音频各跑 3 次：
    - 总耗时（v2 encode 墙钟中位数）
    - 阶段耗时表：conv 栈 / feat_proj / pos_conv / 12 层 × {attn, ln1, ffn, ln2}
      以及 attention 内部 {qkv, split, scores, softmax, ctx, out} 与
      FFN 内部 {wi, gelu, wo} 的累计耗时
    - 每层明细（attn/ln1/ffn/ln2），观察层间差异

输出可作为 git 提交前的对比基准。
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

os.environ["RVC_HUBERT_PROFILE"] = "1"  # 必须在 import hubert 之前设置

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.models.hubert import load_hubert_model  # noqa: E402

_SR = 16000
_MODEL = ROOT / "assets" / "hubert_base"

# 阶段展示顺序（按执行顺序）
_ORDER = [
    "conv_stack", "feat_proj", "pos_conv",
    "attn", "ln1", "ffn", "ln2",
    "attn.qkv", "attn.split", "attn.scores", "attn.softmax",
    "attn.ctx", "attn.out",
    "ffn.wi", "ffn.gelu", "ffn.wo",
]
# 汇总组：组名 → (成员键, 每层均值键)
_GROUPS = [("attention", ("attn",)), ("FFN", ("ffn",)),
           ("LayerNorm", ("ln1", "ln2"))]


def gen_input(n_samples: int, seed: int = 0):
    """随机输入 + 整段 LayerNorm（与 tests_hubert.gen_input 相同预处理）。"""
    x = np.random.RandomState(seed).randn(n_samples).astype(np.float32)
    mean = x.mean()
    var = x.var()
    return ((x - mean) / np.sqrt(var + 1e-5)).astype(np.float32)


def run_case(model, label: str, n_samples: int, n_run: int = 3):
    x = gen_input(n_samples, seed=1)[None]
    model.encode(x, version=2)  # 预热
    totals = []
    profs = []
    layers = []
    for _ in range(n_run):
        model._prof = {}
        model._prof_layers = []
        t0 = time.perf_counter()
        model.encode(x, version=2)
        totals.append(time.perf_counter() - t0)
        profs.append(model._prof)
        layers.append(model._prof_layers)
    med = statistics.median(totals)
    best = min(range(n_run), key=lambda i: totals[i])  # 取最快一次的分段（抖动最小）
    prof = profs[best]
    T = model._feature_extractor(x)[0].shape[1]
    print(f"\n=== {label}（T={T}，encode 中位数 {med:.3f}s，{n_run} 次: "
          + " / ".join(f"{t:.3f}" for t in totals) + "）===")

    rows = [(k, prof.get(k, 0.0)) for k in _ORDER if prof.get(k, 0.0) > 0]
    grand = sum(v for _, v in rows)
    print(f"{'阶段':<14}{'累计(s)':>10}{'占比':>8}{'12层均值(ms)':>14}")
    for k, v in rows:
        per_layer = v / 12 * 1000 if k in ("attn", "ln1", "ffn", "ln2") else float("nan")
        pl = f"{per_layer:>14.2f}" if np.isfinite(per_layer) else ""
        print(f"{k:<14}{v:>10.3f}{v / grand * 100:>7.1f}%{pl}")
    for gname, keys in _GROUPS:
        v = sum(prof.get(k, 0.0) for k in keys)
        if v > 0:
            print(f"{'─' * 34}\n{gname:<14}{v:>10.3f}{v / grand * 100:>7.1f}%"
                  f"{v / 12 * 1000:>14.2f}")

    # 每层明细
    lrec = layers[best]
    if lrec:
        print("  每层明细(ms)  [attn | ln1 | ffn | ln2]:")
        for li, rec in enumerate(lrec):
            vals = " | ".join(f"{rec.get(k2, 0.0) * 1000:6.2f}"
                              for k2 in ("attn", "ln1", "ffn", "ln2"))
            print(f"    L{li:>2}: {vals}")
    return med, prof


def main():
    print("=== profile_hubert.py ===")
    t0 = time.perf_counter()
    model = load_hubert_model(str(_MODEL))
    print(f"模型加载 {time.perf_counter() - t0:.2f}s")
    m2, _ = run_case(model, "2s 音频", 2 * _SR)
    m10, _ = run_case(model, "10s 音频", 10 * _SR)
    print(f"\n=== 总耗时对比：2s={m2:.3f}s  10s={m10:.3f}s ===")


if __name__ == "__main__":
    main()
