# -*- coding: utf-8 -*-
"""FCPE（CFNaiveMelPE）纯 numpy 推理自测（T18）。

运行：``python runtime/models/tests_fcpe.py``（工作目录 projects/rvc-vulkan）
覆盖（使用官方权重 assets/fcpe/fcpe_c_v001.pt，来自 torchfcpe==0.0.4 wheel）：
    1. 权重校验：顶层键 global_step/model/config_dict；model 状态 73 键；
       结构抽查 input_stack / net.encoder_layers.0.* / norm / output_proj(weight_norm)
    2. 440Hz 正弦 1s：mel 形状 [1,101,128]（torchfcpe 布局 (B, T, n_mels)，
       非 rmvpe 的 (B, C, T)），latent [1,101,360]，非静音帧 f0 ∈ [431, 449]
    3. 静音（全零）：全部帧 f0 == 0（confidence <= 0.006 → -inf）
    4. 解码逻辑：local_argmax 与 argmax 模式输出接近（正弦上）；无 NaN
    5. 懒加载 load_fcpe() 缓存单例

权重缺失时（未运行 tools/download_fcpe.py），FCPE 构造应抛出带下载提示的
FileNotFoundError——本测试对权重缺失场景也做断言。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch_compat import load_pth  # noqa: E402
from runtime.models.fcpe import FCPE, load_fcpe  # noqa: E402

_SR = 16000
_MODEL = ROOT / "assets" / "fcpe" / "fcpe_c_v001.pt"


def gen_sine(freq=440.0, seconds=1.0, amplitude=0.5, sr=_SR):
    t = np.arange(int(sr * seconds)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def check_weights(model: FCPE):
    """fcpe_c_v001.pt 顶层结构 / 键数 / 关键结构键抽查。"""
    raw = load_pth(str(_MODEL))
    assert {"global_step", "model", "config_dict"} <= set(raw.keys()), (
        f"顶层键 {list(raw.keys())} 缺少 global_step/model/config_dict"
    )
    cfg = raw["config_dict"]
    assert cfg["model"]["type"] == "CFNaiveMelPE", cfg["model"].get("type")
    assert cfg["model"]["out_dims"] == 360
    assert cfg["model"]["hidden_dims"] == 512
    assert cfg["model"]["n_layers"] == 6
    assert cfg["model"]["conv_only"] is True, "bundled 模型应为 conv_only（纯卷积 Conformer）"
    assert cfg["mel"]["hop_size"] == 160 and cfg["mel"]["n_fft"] == 1024
    assert cfg["mel"]["fmin"] == 0 and cfg["mel"]["fmax"] == 8000

    sd = raw["model"]
    assert len(sd) == 73, f"model 状态键数 {len(sd)} != 73"
    # 结构抽查
    for k in ("input_stack.0.weight", "input_stack.1.weight", "input_stack.3.weight"):
        assert k in sd, f"缺少 {k}"
    assert sd["input_stack.0.weight"].shape == (512, 128, 3)
    for i in range(6):
        p = f"net.encoder_layers.{i}.conformer.net"
        assert f"{p}.2.weight" in sd and f"{p}.4.conv.weight" in sd and f"{p}.6.weight" in sd
    assert sd["net.encoder_layers.0.conformer.net.4.conv.weight"].shape == (1024, 1, 31)
    assert "norm.weight" in sd and "output_proj.weight_g" in sd and "output_proj.weight_v" in sd
    assert sd["output_proj.weight_v"].shape == (360, 512)
    assert model.W is not None and len(model.W) == len(sd)
    print(f"  [OK] 权重校验: {len(sd)} 键 / CFNaiveMelPE conv_only / 结构键齐")


def check_sine(model: FCPE):
    """440Hz 正弦 1s：mel/latent 形状 + f0 范围。"""
    x = gen_sine(440.0)
    mel = model._wav2mel(x)
    assert mel.shape == (1, 101, 128), f"mel 形状 {mel.shape} != (1,101,128)"
    assert mel.dtype == np.float32
    latent = model._latent(mel)
    assert latent.shape == (1, 101, 360), f"latent 形状 {latent.shape} != (1,101,360)"
    assert not np.isnan(latent).any(), "latent 含 NaN"
    f0 = model.infer(x)
    assert f0.shape == (101,), f"infer 输出 {f0.shape} != (101,)"
    assert not np.isnan(f0).any(), "f0 含 NaN"
    nz = f0[f0 > 0]
    assert nz.size > 80, f"非静音帧太少: {nz.size}/101"
    in_range = nz[(nz >= 431) & (nz <= 449)]
    print(
        f"  [OK] 440Hz 正弦: mel{tuple(mel.shape)} latent{tuple(latent.shape)} "
        f"f0 mean={nz.mean():.2f}Hz, 431-449 内 {in_range.size}/{nz.size} 帧"
    )
    assert in_range.size >= nz.size * 0.9, f"f0 越界帧过多: {nz.min():.2f}-{nz.max():.2f}Hz"


def check_silence(model: FCPE):
    """全零输入 → 全部帧 f0 == 0。"""
    x = np.zeros(int(_SR * 1.0), dtype=np.float32)
    f0 = model.infer(x)
    assert f0.shape == (101,)
    assert not np.isnan(f0).any()
    nz = int((f0 > 0).sum())
    print(f"  [OK] 静音: 非零帧 {nz}/101 (期望 0)")
    assert nz == 0, f"静音帧被判定为有声: {nz} 帧"


def check_decoder(model: FCPE):
    """两种 decoder_mode 在正弦上的一致性与置信度行为。"""
    x = gen_sine(440.0)
    f0_la = model.infer(x, decoder_mode="local_argmax")
    f0_am = model.infer(x, decoder_mode="argmax")
    assert f0_am.shape == f0_la.shape
    diff = np.abs(f0_am - f0_la)
    print(f"  [OK] decoder: local_argmax vs argmax max diff={diff.max():.4f}Hz")
    assert diff.max() < 2.0, f"两种解码模式差异过大: {diff.max():.4f}Hz"
    # threshold 提高后所有帧应被掩码为 0
    f0_th = model.infer(x, threshold=0.99)
    assert (f0_th <= 0).all(), "threshold=0.99 应掩码全部帧"
    print("  [OK] threshold 掩码行为正确（0.99 → 全 0）")


def check_lazy():
    """load_fcpe 懒加载 + 缓存单例。"""
    m1 = load_fcpe()
    m2 = load_fcpe()
    t0 = time.perf_counter()
    m1.infer(gen_sine(440.0))
    t1 = time.perf_counter()
    m2.infer(gen_sine(440.0))
    t2 = time.perf_counter()
    print(
        f"  [OK] load_fcpe 缓存单例 ({m1 is m2})，"
        f"infer 耗时 首次 {t1-t0:.2f}s / 二次 {t2-t1:.2f}s"
    )
    assert m1 is m2


def check_missing_weight():
    """权重缺失 → 构造抛带下载提示的 FileNotFoundError。"""
    try:
        FCPE(str(ROOT / "assets" / "fcpe" / "missing.pt"))
        raise AssertionError("FCPE 应在权重缺失时抛 FileNotFoundError")
    except FileNotFoundError as e:
        assert "download_fcpe" in str(e), "错误信息应包含下载脚本提示"
        print("  [OK] 权重缺失抛 FileNotFoundError（含 download_fcpe 提示）")


def main():
    ok = True
    checks = []
    if _MODEL.is_file():
        t0 = time.perf_counter()
        model = FCPE(str(_MODEL))
        print(f"FCPE loaded in {time.perf_counter()-t0:.2f}s: {_MODEL}")
        for name, fn in (
            ("权重校验", check_weights),
            ("440Hz 正弦", check_sine),
            ("静音", check_silence),
            ("解码逻辑", check_decoder),
        ):
            try:
                fn(model)
                checks.append(name)
            except AssertionError as e:
                ok = False
                print(f"  [FAIL] {name}: {e}")
        try:
            check_lazy()
            checks.append("懒加载")
        except AssertionError as e:
            ok = False
            print(f"  [FAIL] 懒加载: {e}")
        try:
            check_missing_weight()
            checks.append("权缺失提示")
        except AssertionError as e:
            ok = False
            print(f"  [FAIL] 权缺失提示: {e}")
    else:
        ok = False
        print(f"  [FAIL] 权重缺失: {_MODEL}（请先运行 python tools/download_fcpe.py）")
        print("  （测试其余部分跳过——解码/网络逻辑仍需在权重就绪后验证）")

    print(f"=== fcpe PASS: {ok}（通过: {', '.join(checks)}） {_MODEL.is_file()} ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())