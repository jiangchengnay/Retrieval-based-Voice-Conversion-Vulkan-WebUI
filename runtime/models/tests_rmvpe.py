# -*- coding: utf-8 -*-
"""RMVPE 纯 numpy 推理自测（T17）。

运行：``python runtime/models/tests_rmvpe.py``（工作目录 projects/rvc-vulkan）
覆盖：
    1. 权重校验：rmvpe.pt 键数 741 / 总参数 90,472,917（float16 存储、逐键 float32 转换）
    2. 440Hz 正弦 1s：mel 形状 [1,128,101]，非静音帧 f0 ∈ [431, 449]（440±2%）
    3. 静音（全零）：全部帧 f0 == 0（max(salience) <= 0.03）
    4. 性能：1s 音频 < 10s
    5. （可选）torch 对照：如 .tmp_torch_venv 可用则对比同输入 f0 误差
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

from torch_compat import load_pth  # noqa: E402
from runtime.models.rmvpe import RMVPE, load_rmvpe  # noqa: E402

_SR = 16000
_MODEL = ROOT / "assets" / "rmvpe" / "rmvpe.pt"


def gen_sine(freq=440.0, seconds=1.0, amplitude=0.5, sr=_SR, rng=None):
    t = np.arange(int(sr * seconds)) / sr
    x = amplitude * np.sin(2 * np.pi * freq * t).astype(np.float32)
    return x


def check_weights(model: RMVPE):
    """rmvpe.pt 键数 / 总参数量校验（float16 存储，加载后为 float32）。"""
    raw = load_pth(str(_MODEL))
    n_keys = len(raw)
    total = sum(v.size for v in raw.values())
    assert n_keys == 741, f"键数 {n_keys} != 741"
    assert total == 90472917, f"总参数 {total} != 90472917"
    # 加载后权重应是 float32
    assert model.W["cnn.weight"].dtype == np.float32
    assert len(model.W) == len(raw)
    print(f"  [OK] 权重校验: {n_keys} 键 / {total:,} 参数 / 加载后 float32")
    # 抽查 GRU 双向权重存在
    for k in (
        "fc.0.gru.weight_ih_l0", "fc.0.gru.weight_ih_l0_reverse",
        "fc.0.gru.weight_hh_l0", "fc.0.gru.weight_hh_l0_reverse",
    ):
        assert k in model.W, f"缺少 GRU 键 {k}"
        assert model.W[k].shape[0] == 768, f"{k} 行数 {model.W[k].shape[0]} != 768"
    print("  [OK] GRU 双向键齐全（768 行 = 3 门 × 256 隐层）")


def check_mel_shape(model: RMVPE):
    mel = model._extract_mel(gen_sine())
    assert mel.shape == (1, 128, 101), f"mel 形状 {mel.shape} != [1,128,101]"
    assert mel.dtype == np.float32
    print(f"  [OK] mel 形状 {mel.shape}（1s@16kHz → F = 16000//160+1 = 101）")


def check_f0_440(model: RMVPE):
    x = gen_sine()
    f0 = model.infer_from_audio(x, thred=0.03)
    assert f0.shape == (101,), f"f0 形状 {f0.shape} != (101,)"
    voiced = f0 > 0
    n_voiced = int(voiced.sum())
    assert n_voiced > 80, f"440Hz 正弦 voiced 帧过少: {n_voiced}/101"
    v = f0[voiced]
    assert v.min() >= 431 and v.max() <= 449, (
        f"440Hz 帧 f0 范围 [{v.min():.3f}, {v.max():.3f}] 超出 440±2%"
    )
    print(f"  [OK] 440Hz 正弦: voiced {n_voiced}/101 帧, f0 ∈ [{v.min():.2f}, {v.max():.2f}] Hz")
    return f0


def check_silence(model: RMVPE):
    x = np.zeros(int(_SR * 1.0), dtype=np.float32)
    f0 = model.infer_from_audio(x, thred=0.03)
    assert f0.shape == (101,)
    assert not f0.any(), f"静音输入产生非零 f0: {f0[f0 != 0][:10]}"
    print("  [OK] 静音（全零）: 全部 101 帧 f0 == 0")


def check_perf(model: RMVPE):
    x = gen_sine()
    t0 = time.perf_counter()
    model.infer_from_audio(x, thred=0.03)
    dt = time.perf_counter() - t0
    assert dt < 10.0, f"1s 音频推理耗时 {dt:.2f}s 超过 10s 预算"
    print(f"  [OK] 性能: 1s 音频推理 {dt:.2f}s（<10s）")


def check_torch_ref(model: RMVPE, venv_py: Path) -> None:
    """用 .tmp_torch_venv 的 torch 运行原 rmvpe.py 推理，对比 f0。"""
    ref_script = ROOT / "runtime" / "models" / "torch_ref_rmvpe.py"
    assert ref_script.exists(), f"缺少 torch 对照脚本 {ref_script}"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    # 生成参考 f0（torch 侧），保存 npz
    out_npz = ROOT / "runtime" / "models" / "_torch_ref_out.npz"
    cmd = [str(venv_py), str(ref_script), str(_MODEL), str(out_npz)]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(f"  [SKIP] torch 对照运行失败:\n{r.stdout}\n{r.stderr}")
        return
    ref_data = np.load(out_npz, allow_pickle=True)
    x = ref_data["x"]
    f0_torch = ref_data["f0"].astype(np.float32)
    ref_data.close()  # Windows 上先释放句柄才能删除 npz
    f0_np = model.infer_from_audio(x, thred=0.03)
    assert f0_np.shape == f0_torch.shape, f"f0 形状 {f0_np.shape} != {f0_torch.shape}"
    mask = f0_torch > 0
    d = np.abs(f0_np - f0_torch)
    dc = 1200 * np.log2(np.maximum(f0_np, 1e-6) / np.maximum(f0_torch, 1e-6))
    print(
        f"  [REF] torch vs numpy: max|Δf0| = {d.max():.3f} Hz, "
        f"voiced 帧 max|Δcents| = {np.abs(dc[mask]).max():.3f}（帧数 {mask.sum()}/{len(mask)}）"
    )
    voiced_diff_ratio = float(np.sum((f0_torch > 0) != (f0_np > 0))) / len(f0_torch)
    print(f"  [REF] voiced/unvoiced 判定不一致比例: {voiced_diff_ratio:.4f}")
    # 判定不一致帧>5% 或 voiced 帧误差>10Hz 视为异常（网络大模型允许轻微浮点差）
    assert voiced_diff_ratio <= 0.05, "voiced 判定不一致率过高"
    assert d[mask].max() < 10.0, "voiced 帧 f0 误差过大"
    print("  [OK] torch 对照通过")
    if out_npz.exists():
        out_npz.unlink()


def main():
    print("=== runtime/models/tests_rmvpe.py ===")
    t0 = time.perf_counter()
    model = load_rmvpe(str(_MODEL))
    load_t = model._load_time
    print(f"  [OK] 权重加载 {load_t:.2f}s（float16 -> float32）")

    check_weights(model)
    check_mel_shape(model)
    f0_440 = check_f0_440(model)
    check_silence(model)
    check_perf(model)

    # 可选 torch 对照
    venv_py = ROOT / ".tmp_torch_venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        check_torch_ref(model, venv_py)
    else:
        print("  [SKIP] 未找到 .tmp_torch_venv，跳过 torch 对照")

    print(f"=== 全部自测通过（{time.perf_counter() - t0:.2f}s）===")


if __name__ == "__main__":
    main()