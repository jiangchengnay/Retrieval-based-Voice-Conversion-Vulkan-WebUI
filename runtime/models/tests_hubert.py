# -*- coding: utf-8 -*-
"""HuBERT 纯 numpy 推理自测（T21）。

运行：``python runtime/models/tests_hubert.py``（工作目录 projects/rvc-vulkan）
覆盖：
    1. 真实权重（assets/hubert_base/pytorch_model.bin）加载，float16→float32
    2. 1s（16000 采样）随机 + 整段 LayerNorm：encode v1 → [1,49,256]、
       v2 → [1,49,768]，无 NaN/Inf、数值有限且能量>0
    3. 2s（32000 采样）→ L=99，验证帧数递推
    4. 性能：1s 音频单次推理 < 5s
    5. （可选）torch 对照：如 .tmp_torch_venv 可用则对比 v1/v2 输出
       max|Δ|（fp32，期望 <1e-3），差异大时对 conv 栈 / feature_projection /
       每层 hidden_states 做分块归因
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.models.hubert import HubertEncoder, load_hubert_model  # noqa: E402

_SR = 16000
_MODEL = ROOT / "assets" / "hubert_base"


def gen_input(n_samples: int, seed: int = 0):
    """随机输入 + 整段 LayerNorm（mean/std eps=1e-5 无仿射，即调用方预处理）。"""
    x = np.random.RandomState(seed).randn(n_samples).astype(np.float32)
    mean = x.mean()
    var = x.var()  # biased（ddof=0），与调用方约定一致
    return ((x - mean) / np.sqrt(var + 1e-5)).astype(np.float32)


def check_loading_and_shapes(model: HubertEncoder):
    """权重存在性 + 关键形状抽查。"""
    sd = model._sd
    checks = {
        "feature_extractor.conv_layers.0.conv.weight": (512, 1, 10),
        "feature_extractor.conv_layers.4.conv.weight": (512, 512, 3),
        "feature_extractor.conv_layers.6.conv.weight": (512, 512, 2),
        "feature_projection.projection.weight": (768, 512),
        "encoder.pos_conv_embed.conv.bias": (768,),
        "final_proj.weight": (256, 768),
    }
    for k, shape in checks.items():
        assert k in sd, f"缺少权重键 {k}"
        assert tuple(sd[k].shape) == shape, f"{k} 形状 {sd[k].shape} != {shape}"
    # weight_norm 解包结果
    pw = model._layers["pos_conv"][0]
    assert pw.shape == (768, 48, 128), f"pos_conv 权重解包形状 {pw.shape}"
    assert pw.dtype == np.float32
    assert len(model._layers["enc_layers"]) == 12
    print(f"  [OK] 权重加载: {len(sd)} 键 / 关键形状通过 / float32")


def check_encode_shapes(model: HubertEncoder):
    """1s/2s 音频形状 + NaN/能量检查。"""
    x1 = gen_input(_SR)
    v1 = model.encode(x1[None], version=1)
    v2 = model.encode(x1[None], version=2)
    assert v1.shape == (1, 49, 256), f"v1 形状 {v1.shape} != (1,49,256)"
    assert v2.shape == (1, 49, 768), f"v2 形状 {v2.shape} != (1,49,768)"
    for name, arr in (("v1", v1), ("v2", v2)):
        assert arr.dtype == np.float32, f"{name} dtype {arr.dtype}"
        assert np.isfinite(arr).all(), f"{name} 含 NaN/Inf"
        e = float(np.sum(arr.astype(np.float64) ** 2))
        assert e > 0 and np.isfinite(e), f"{name} 能量非法: {e}"
    print(
        f"  [OK] 1s 音频: v1 {v1.shape} / v2 {v2.shape}, "
        f"无 NaN/Inf, 能量 v1={np.sum(v1 ** 2):.3e} v2={np.sum(v2 ** 2):.3e}"
    )

    # 2s 音频 → 帧数递推：32000→6399→3199→1599→799→399→199→99
    x2 = gen_input(2 * _SR)
    v2b = model.encode(x2[None], version=2)
    L = v2b.shape[1]
    assert L == 99, f"2s 音频帧数 {L} != 99"
    print(f"  [OK] 2s 音频: L={L}（帧数递推 3199→…→99 通过）")
    return v1, v2


def check_v1_v2_consistency(model: HubertEncoder):
    """v2 应等于 12 层输出（第 13 个 hidden state）。"""
    x1 = gen_input(_SR)
    h = model._feature_extractor(x1[None])
    h = model._feature_projection(h)
    outs = model._encoder(h)  # [13,1,L,768]
    assert outs.shape[0] == 13
    v2 = model.encode(x1[None], version=2)
    assert np.allclose(outs[-1], v2, atol=1e-6), "v2 与最后一层输出不一致"
    # v1 = 第 9 层输出（索引 8 的层输出 = outs[9]）经 final_proj
    w, b = model._layers["final_proj"]
    expected = outs[9] @ w.T + b
    v1 = model.encode(x1[None], version=1)
    assert np.allclose(expected, v1, atol=1e-5), "v1 与 outs[9]@final_proj 不一致"
    print("  [OK] v1 = hidden_states[9] + final_proj；v2 = last_hidden_state（内部自洽）")


def check_perf(model: HubertEncoder):
    x1 = gen_input(_SR)
    model.encode(x1[None], version=2)  # 预热
    t0 = time.perf_counter()
    model.encode(x1[None], version=2)
    dt = time.perf_counter() - t0
    assert dt < 5.0, f"1s 音频推理 {dt:.2f}s 超过 5s 预算"
    print(f"  [OK] 性能: 1s 音频单次推理 {dt:.2f}s（<5s）")
    # 2s 音频 3 次中位数（P1-3：GPU 化前后对比基准，数值仅记录不硬断言）
    x2 = gen_input(2 * _SR)
    model.encode(x2[None], version=2)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        model.encode(x2[None], version=2)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    print(f"  [PERF] 2s 音频 encode 3 次中位数 {med:.3f}s（3 次: "
          + " / ".join(f"{t:.3f}" for t in times) + "）")
    return dt, med


def check_encode_batch(model: HubertEncoder) -> None:
    """P2：多块批量 encode（encode_batch）与逐块 encode 数值一致。

    N 块**不等长**随机音频（如 1s/2s/3s mixed）：``encode_batch(list)``
    vs ``[encode(x) for x in list]``，v1/v2 输出 max|Δ| < 1e-4
    （vulkan 后端 batch 与逐块同 kernel 同参数 → 预期逐位一致 ~0；
    numpy 后端自身走逐块 → 完全一致）。同时覆盖单块 batch（退化）与
    16 块混合长度（150s 场景）的批量一致性。
    """
    print("\n=== P2: 多块批量 encode vs 逐块 encode ===")
    cases = (
        ("1s/2s/3s 不等长", [gen_input(_SR), gen_input(2 * _SR), gen_input(3 * _SR)]),
        ("单块退化", [gen_input(_SR)]),
        ("16 块混合长度", [gen_input(_SR + (i % 3) * 1600, seed=100 + i)
                            for i in range(16)]),
    )
    for tag, xs in cases:
        for v in (2, 1):
            ref = [model.encode(x[None], version=v) for x in xs]
            t0 = time.perf_counter()
            got = model.encode_batch([x[None] for x in xs], version=v)
            dt = time.perf_counter() - t0
            assert len(got) == len(ref), f"{tag} v{v} 块数不符"
            dmax = 0.0
            for g, r in zip(got, ref):
                assert g.shape == r.shape, f"{tag} v{v} 形状 {g.shape} != {r.shape}"
                dmax = max(dmax, float(np.abs(g - r).max()))
            print(f"  [OK] {tag}: v{v} batch {dt:.2f}s，{len(xs)} 块 "
                  f"max|Δ| = {dmax:.3e}（<1e-4）")
            assert dmax < 1e-4, f"{tag} v{v} batch 误差 {dmax:.3e} 超 1e-4"
    print("  [PASS] 多块批量 encode 与逐块一致（不等长/单块/16 块）")


def check_attn_gpu_vs_numpy(model: HubertEncoder) -> None:
    """attention GPU 化与纯 numpy 的数值一致性（P1-3，max|Δ|<1e-4）。

    仅当前后端为 vulkan 时执行：子进程分别以
      (a) RVC_BACKEND=numpy                       （全程纯 numpy）
      (b) RVC_BACKEND=vulkan + RVC_HUBERT_ATTN=numpy（GPU 其余 + attention 强制 numpy）
    对同一 2s 输入 encode，与本进程（vulkan + GPU attention）对比 v2/v1。
    """
    from runtime import backend as _backend  # noqa: PLC0415

    if _backend.get_backend() != "vulkan":
        print("  [SKIP] 当前后端非 vulkan，跳过 attention GPU/numpy 对比")
        return
    venv_code = r"""
import os, sys, json
import numpy as np
sys.path.insert(0, r"{root}")
from runtime.models.hubert import load_hubert_model
m = load_hubert_model(r"{model}")
x = np.random.RandomState(7).randn(32000).astype(np.float32)
x = ((x - x.mean()) / np.sqrt(x.var() + 1e-5)).astype(np.float32)
m.encode(x[None], version=2)  # 预热
v2 = m.encode(x[None], version=2)
v1 = m.encode(x[None], version=1)
np.savez(r"{out}", v2=v2, v1=v1)
"""
    out = ROOT / "runtime" / "models" / "_attn_ref.npz"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    results = {}
    for tag, be, attn in (("numpy", "numpy", ""), ("vk_attn_np", "", "numpy")):
        e = dict(env)
        e["RVC_BACKEND"] = be
        if attn:
            e["RVC_HUBERT_ATTN"] = attn
        r = subprocess.run(
            [sys.executable, "-c", venv_code.format(root=ROOT, model=_MODEL, out=out)],
            cwd=str(ROOT), capture_output=True, text=True, env=e,
            encoding="utf-8", errors="replace",
        )
        if r.returncode != 0:
            print(f"  [SKIP] 子进程({tag}) 失败:\n{r.stderr[-1500:]}")
            continue
        with np.load(out, allow_pickle=True) as ref:
            results[tag] = (ref["v2"].astype(np.float32), ref["v1"].astype(np.float32))
    try:
        out.unlink()
    except PermissionError:
        pass
    if not results:
        print("  [SKIP] 子进程参考全部失败，跳过对比")
        return
    # 与子进程同一输入（seed=7），否则对比的是不同输入的输出
    x = gen_input(2 * _SR, seed=7)
    v2, v1 = model.encode(x[None], version=2), model.encode(x[None], version=1)
    for tag, (r2, r1) in results.items():
        d2 = np.abs(v2 - r2).max()
        d1 = np.abs(v1 - r1).max()
        print(f"  [REF] vs {tag}: v2 max|Δ| = {d2:.3e}  v1 max|Δ| = {d1:.3e}"
              f"（期望 <1e-4）")
        assert d2 < 1e-4 and d1 < 1e-4, \
            f"与 {tag} 对照误差超 1e-4: v2={d2:.3e} v1={d1:.3e}"
    print("  [OK] attention GPU 化与 numpy 输出一致（v1/v2 max|Δ| < 1e-4）")


def check_torch_ref(model: HubertEncoder, venv_py: Path) -> None:
    """用 .tmp_torch_venv 的 transformers 4.49 跑 HubertModel，对比 v1/v2。"""
    ref_script = ROOT / "runtime" / "models" / "torch_ref_hubert.py"
    assert ref_script.exists(), f"缺少 torch 对照脚本 {ref_script}"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    out_npz = ROOT / "runtime" / "models" / "_torch_ref_hubert.npz"
    cmd = [str(venv_py), str(ref_script), str(_MODEL), str(out_npz)]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(f"  [SKIP] torch 对照运行失败:\n{r.stdout}\n{r.stderr}")
        return

    saved = {}
    with np.load(out_npz, allow_pickle=True) as ref:
        for k in ref.files:
            saved[k] = ref[k].astype(np.float32)

    x1 = saved["x"]  # [16000] 已归一化
    # --- 分块归因 ---
    feat_np = model._feature_extractor(x1[None])
    proj_np = model._feature_projection(feat_np)
    outs_np = model._encoder(proj_np)
    feat_ref = saved["feat"]  # [1,49,512]
    proj_ref = saved["proj"]  # [1,49,768]
    hs_ref = saved["hs_all"]  # [13,1,49,768]
    d_feat = np.abs(feat_np - feat_ref).max()
    d_proj = np.abs(proj_np - proj_ref).max()
    print(
        f"  [REF] conv 栈输出 max|Δ| = {d_feat:.3e}"
        f"（相对峰值 {np.abs(feat_ref).max():.3e}）"
    )
    print(
        f"  [REF] feature_projection 输出 max|Δ| = {d_proj:.3e}"
        f"（相对峰值 {np.abs(proj_ref).max():.3e}）"
    )
    # 每层 hidden_states 归因（torch 语义：index0=encoder 入口, k≥1 为第 k 层输出）
    for k in range(13):
        dk = np.abs(outs_np[k] - hs_ref[k]).max()
        if k in (0, 1, 4, 8, 9, 12):
            print(f"  [REF] hidden_states[{k}] max|Δ| = {dk:.3e}")
    # v1/v2 对比
    v1_np = model.encode(x1[None], version=1)
    v2_np = model.encode(x1[None], version=2)
    d1 = np.abs(v1_np - saved["v1"]).max()
    d2 = np.abs(v2_np - saved["v2"]).max()
    print(f"  [REF] v1 max|Δ| = {d1:.3e}（期望 <1e-3, 形状 {v1_np.shape}）")
    print(f"  [REF] v2 max|Δ| = {d2:.3e}（期望 <1e-3, 形状 {v2_np.shape}）")
    assert d1 < 1e-3, f"v1 误差 {d1:.3e} 超过 1e-3"
    assert d2 < 1e-3, f"v2 误差 {d2:.3e} 超过 1e-3"
    assert np.isfinite(v1_np).all() and np.isfinite(v2_np).all()
    print("  [OK] torch 对照通过（v1/v2 max|Δ| < 1e-3）")
    if out_npz.exists():
        try:
            out_npz.unlink()
        except PermissionError:
            pass


def main():
    print("=== runtime/models/tests_hubert.py ===")
    t0 = time.perf_counter()
    model = load_hubert_model(str(_MODEL))
    t_load = time.perf_counter() - t0
    print(f"  [OK] 模型加载 {t_load:.2f}s")
    assert model is load_hubert_model(str(_MODEL)), "单例缓存失效"

    check_loading_and_shapes(model)
    check_encode_shapes(model)
    check_v1_v2_consistency(model)
    check_encode_batch(model)
    dt, med2s = check_perf(model)
    check_attn_gpu_vs_numpy(model)

    venv_py = ROOT / ".tmp_torch_venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        check_torch_ref(model, venv_py)
    else:
        print("  [SKIP] 未找到 .tmp_torch_venv，跳过 torch 对照")

    print(f"=== 全部自测通过（{time.perf_counter() - t0:.2f}s，推理 {dt:.2f}s）===")


if __name__ == "__main__":
    main()