# -*- coding: utf-8 -*-
"""runtime/train 自测：mel 谱计算（T43）+ 特征索引构建（T47）。

运行方式（两种解释器均可）::

    python runtime/train/tests_mel_index.py                 # 系统 python
    .tmp_torch_venv/Scripts/python runtime/train/tests_mel_index.py

测试内容：
1. mel_filter_bank htk=True（行和归一）与 librosa.mel(htk=True) 对照
   （librosa 默认面积归一，先转行归一再比）相对误差 <1e-6；
2. mel_filter_bank htk=False（Slaney 面积归一）与 librosa.mel(htk=False)
   逐元素相对误差 <1e-6；
3. spectrogram_torch / mel_spectrogram_torch 48k 随机信号自测
   （B=1, T=24000, n_fft=2048, hop=480, win=2048, n_mels=128, fmin=0, fmax=None）
   并打印数值；
4. 有 torch 时：与 RVC 原版 torch+librosa 管线（hann_window + stft +
   librosa mel）对照 <1e-4；无 torch 时：与 librosa mel 基 + 手算 stft
   对照 <1e-5；
5. train_index：2000 条随机 8 维特征 -> 索引 .npz 存在、FeatureIndex.load
   可读、search 正常、N 正确、外部链接存在；空目录抛错；mini-batch KMeans
   收敛；聚类分支（>200000 条）走 minibatch_kmeans。

全部通过打印 PASS，否则抛 AssertionError。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from runtime.dsp.mel import mel_filter_bank
from runtime.retrieval import FeatureIndex
from runtime.train.mel_processing import (
    mel_spectrogram_torch,
    spectrogram_torch,
)
from runtime.train.train_index import (
    build_feature_store,
    minibatch_kmeans,
    train_index,
)

# ---------------------------------------------------------------------------
# librosa / torch 仅在对照分支 import（允许）
# ---------------------------------------------------------------------------

try:
    import librosa

    _HAS_LIBROSA = True
except ImportError:
    librosa = None
    _HAS_LIBROSA = False

try:
    import torch
    import torch.nn.functional as F
    from librosa.filters import mel as librosa_mel_fn

    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    """逐元素相对误差（仅在参考值非零处），返回最大值。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.abs(b) > 1e-12
    if not mask.any():
        return 0.0
    return float(np.max(np.abs(a[mask] - b[mask]) / np.abs(b[mask])))


# ---------------------------------------------------------------------------
# Mel 部分
# ---------------------------------------------------------------------------

def check_mel_bank_librosa() -> None:
    """htk=True/False 与 librosa.filters.mel 对照（相对误差 <1e-6）。"""
    if not _HAS_LIBROSA:
        print("  [跳过] 无 librosa，mel 基对照跳过")
        return
    sr, n_fft, n_mels = 48000, 2048, 128
    print("  librosa=%s" % librosa.__version__)

    # htk=True：ours（行和归一） vs librosa(htk=True, 面积归一 -> 行归一)
    W_ours = mel_filter_bank(sr, n_fft, n_mels, fmin=0.0, fmax=None, htk=True)
    W_lib = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=None, htk=True
    ).astype(np.float64)
    W_lib_rn = W_lib / np.maximum(W_lib.sum(axis=1, keepdims=True), 1e-12)
    e_htk = _rel_err(W_ours, W_lib_rn)
    print("  htk=True  vs librosa(row-norm) rel err = %.3e" % e_htk)
    assert e_htk < 1e-6, "htk=True mel 基对照超差: %s" % e_htk

    # htk=False：ours（Slaney 面积归一） vs librosa(htk=False) 逐元素
    W_sl = mel_filter_bank(sr, n_fft, n_mels, fmin=0.0, fmax=None, htk=False)
    W_lib_sl = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=None, htk=False
    ).astype(np.float64)
    e_sl = _rel_err(W_sl, W_lib_sl)
    print("  htk=False vs librosa(slaney)  rel err = %.3e" % e_sl)
    assert e_sl < 1e-6, "htk=False mel 基对照超差: %s" % e_sl
    # 面积归一的特征：行和不应为 1
    assert not np.allclose(W_sl.sum(axis=1), 1.0, atol=1e-3), "htk=False 不应行和归一"

    # 自定义 fmin/fmax 也对照
    W_sl2 = mel_filter_bank(sr, n_fft, 64, fmin=50.0, fmax=16000.0, htk=False)
    W_lib2 = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=64, fmin=50.0, fmax=16000.0, htk=False
    ).astype(np.float64)
    e2 = _rel_err(W_sl2, W_lib2)
    print("  htk=False(fmin=50,fmax=16k)    rel err = %.3e" % e2)
    assert e2 < 1e-6, "htk=False 自定义范围对照超差: %s" % e2


def _hann_periodic(win: int) -> np.ndarray:
    n = np.arange(win, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / win)


def _ref_mel_spec_manual(y, n_fft, n_mels, sr, hop, win, fmin, fmax):
    """无 torch 分支的参考实现：手算 stft + librosa mel 基。"""
    pad = (n_fft - hop) // 2
    x = np.pad(y[0].astype(np.float64), (pad, pad), mode="reflect")
    w = _hann_periodic(win)
    n = len(x)
    n_frames = 1 + (n - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    S = np.fft.rfft(x[idx] * w[None, :], n=n_fft, axis=1).T
    mag = np.sqrt(S.real ** 2 + S.imag ** 2 + 2e-7)
    mel_b = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
    ).astype(np.float64)
    m = mel_b @ mag
    return np.log(np.clip(m, 2e-6, None))


def _rvc_torch_mel(y, n_fft, n_mels, sr, hop, win, fmin, fmax, center=False):
    """RVC 原版 torch+librosa 管线（对照参考，仅 torch 分支用）。"""
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    w = torch.hann_window(win)  # periodic=True（默认）
    pad = (n_fft - hop) // 2
    yp = F.pad(yt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(
        yp, n_fft, hop_length=hop, win_length=win, window=w,
        center=center, pad_mode="reflect", normalized=False,
        onesided=True, return_complex=True,
    )
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 2e-7)
    mel_b = torch.from_numpy(
        librosa_mel_fn(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    ).float()
    m = torch.matmul(mel_b, mag)
    return torch.log(torch.clamp(m, min=2e-6))


def check_mel_pipeline() -> None:
    """48k 随机信号 mel 管线自测 + torch/librosa 对照。"""
    rng = np.random.default_rng(123)
    sr, n_fft, hop, win, n_mels = 48000, 2048, 480, 2048, 128
    y = (rng.standard_normal((1, 24000)) * 0.3).astype(np.float32)

    spec = spectrogram_torch(y, n_fft, sr, hop, win, center=False)
    mel = mel_spectrogram_torch(
        y, n_fft, n_mels, sr, hop, win, fmin=0.0, fmax=None, center=False
    )
    print(
        "  48k 随机信号: spec=%s mel=%s mel_range=[%.3f, %.3f] mean=%.3f"
        % (spec.shape, mel.shape, float(mel.min()), float(mel.max()),
           float(mel.mean()))
    )
    n_frames = 1 + (24000 - hop) // hop  # pad (n_fft-hop)//2 后帧数 = 1+(T-hop)//hop
    assert spec.shape == (1, n_fft // 2 + 1, n_frames)
    assert mel.shape == (1, n_mels, n_frames)
    assert spec.dtype == np.float32 and mel.dtype == np.float32
    assert bool(np.all(np.isfinite(mel)))

    if _HAS_TORCH:
        print("  torch=%s 运行原版对照..." % torch.__version__)
        yt = torch.from_numpy(y)
        ref = _rvc_torch_mel(y, n_fft, n_mels, sr, hop, win, 0.0, None)
        ref_spec = ref.numpy()[0]
        e_mel = _rel_err(mel[0], ref_spec)
        print("  vs torch+librosa 原版 mel rel err = %.3e" % e_mel)
        assert e_mel < 1e-4, "torch 原版 mel 对照超差: %s" % e_mel
        # spectrogram 单独对照
        w = torch.hann_window(win)
        pad = (n_fft - hop) // 2
        yp = F.pad(yt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        ts = torch.stft(
            yp, n_fft, hop_length=hop, win_length=win, window=w,
            center=False, pad_mode="reflect", normalized=False,
            onesided=True, return_complex=True,
        )
        ref_spec_lin = torch.sqrt(ts.real.pow(2) + ts.imag.pow(2) + 2e-7).numpy()
        e_spec = _rel_err(spec, ref_spec_lin)
        print("  vs torch 原版 spectrogram rel err = %.3e" % e_spec)
        assert e_spec < 1e-4, "torch 原版 spectrogram 对照超差: %s" % e_spec
    elif _HAS_LIBROSA:
        ref = _ref_mel_spec_manual(y, n_fft, n_mels, sr, hop, win, 0.0, None)
        e_mel = _rel_err(mel[0], ref)
        print("  vs librosa mel 基 + 手算 stft rel err = %.3e" % e_mel)
        assert e_mel < 1e-5, "librosa 手算 mel 对照超差: %s" % e_mel
    else:
        print("  [跳过] 无 librosa/torch，mel 管线数值对照跳过")


# ---------------------------------------------------------------------------
# 索引部分
# ---------------------------------------------------------------------------

def make_feature_dir(exp_dir: str, version: int, n_files: int = 4,
                     frames: int = 500, dim: int = 8, seed: int = 5) -> None:
    """构造模拟 3_feature 目录：n_files 个 [frames, dim] 随机 .npy。"""
    sub = "3_feature256" if version == 1 else "3_feature768"
    fdir = os.path.join(exp_dir, sub)
    os.makedirs(fdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n_files):
        a = (rng.standard_normal((frames, dim)) * 0.5).astype(np.float32)
        np.save(os.path.join(fdir, "feat_%d.npy" % i), a)


def check_index_basic(tmp: str) -> None:
    """索引主流程：build_feature_store + train_index + load/search。"""
    exp = os.path.join(tmp, "exp_idx")
    make_feature_dir(exp, version=2, n_files=4, frames=500, dim=8)
    out_root = os.path.join(tmp, "out_indices")

    X, stats = build_feature_store(exp, version=2)
    print("  build_feature_store: X=%s stats=%d" % (X.shape, len(stats)))
    assert X.shape == (2000, 8)
    assert len(stats) == 4
    assert stats[0]["frames"] == 500 and stats[0]["shape"] == (500, 8)

    path = train_index(
        exp, version=2, n_cpu=1, mode="auto", outside_root=out_root, seed=42
    )
    print("  train_index -> %s" % path)
    assert os.path.isfile(path)
    assert "added_IVF" in os.path.basename(path)
    assert "_v2.npz" in os.path.basename(path)

    idx = FeatureIndex.load(path)
    assert idx.ntotal == 2000, "ntotal=%s" % idx.ntotal
    scores, inds = idx.search(X[:4], k=8)
    print("  search: scores[:1]=%s inds[:1]=%s" % (scores[0][:3], inds[0][:3]))
    assert inds.shape == (4, 8) and scores.shape == (4, 8)
    # 查询向量本身是库内向量 -> top1 距离 ~0
    assert float(scores[0][0]) < 1e-3, "top1 距离异常: %s" % scores[0][0]

    # 外部目录链接/复制存在
    outs = [n for n in os.listdir(out_root) if n.endswith(".npz")] if os.path.isdir(out_root) else []
    print("  outside_root 产物: %s" % outs)
    assert outs, "外部索引目录无产物"

    # 固定 seed 可复现：重跑后索引内容一致
    path2 = train_index(
        exp, version=2, n_cpu=1, mode="auto", outside_root=out_root, seed=42
    )
    a = FeatureIndex.load(path)
    b = FeatureIndex.load(path2)
    assert np.array_equal(a._vectors, b._vectors) and np.array_equal(a._ids, b._ids)


def check_index_errors(tmp: str) -> None:
    """空/缺失特征目录应抛清晰错误。"""
    exp_empty = os.path.join(tmp, "exp_empty")
    os.makedirs(os.path.join(exp_empty, "3_feature768"), exist_ok=True)
    try:
        build_feature_store(exp_empty, version=2)
        raise AssertionError("空特征目录未报错")
    except RuntimeError as e:
        print("  空目录报错 OK: %s" % str(e)[:50])

    try:
        build_feature_store(os.path.join(tmp, "no_such_exp"), version=2)
        raise AssertionError("缺失特征目录未报错")
    except FileNotFoundError as e:
        print("  缺失目录报错 OK: %s" % str(e)[:50])


def check_minibatch_kmeans(tmp: str) -> None:
    """mini-batch KMeans：中心数正确、分配合理（收敛）。

    8 维高斯点距团心的期望距离 ≈ sqrt(8)≈2.8，因此用"聚类后最近中心
    距离平方和（inertia）显著小于单中心基准"作为与维度无关的收敛判据。
    """
    rng = np.random.default_rng(9)
    # 3 个高斯团 -> 聚类中心应大致覆盖数据流形
    gauss = np.concatenate(
        [rng.standard_normal((300, 8)) + c for c in (0.0, 5.0, -5.0)], axis=0
    ).astype(np.float32)
    centers = minibatch_kmeans(gauss, n_clusters=50, batch_size=256, iters=12, seed=1)
    print("  minibatch_kmeans centers=%s" % (centers.shape,))
    assert centers.shape == (50, 8)
    assert bool(np.all(np.isfinite(centers)))

    from runtime.train.train_index import _pairwise_l2

    inertia_k = float(_pairwise_l2(gauss, centers).min(axis=1).sum())
    mu = gauss.mean(axis=0)
    inertia_1 = float(np.sum((gauss - mu) ** 2))
    print("  inertia: kmeans=%.1f  single-center=%.1f  ratio=%.2f"
          % (inertia_k, inertia_1, inertia_k / inertia_1))
    assert inertia_k < inertia_1 / 2.0, "聚类未收敛: inertia_k=%.1f" % inertia_k

    # 每个团附近都应有中心（覆盖性检查）
    for ci, c in enumerate((0.0, 5.0, -5.0)):
        near = int(np.sum(((centers - c) ** 2).sum(axis=1) < 4.0))
        assert near >= 1, "团 %d 附近无聚类中心" % ci


def check_index_kmeans_branch(tmp: str) -> None:
    """>200000 条时走 minibatch_kmeans 压缩分支（patch 阈值以控制规模）。"""
    import runtime.train.train_index as ti

    exp = os.path.join(tmp, "exp_kmeans")
    make_feature_dir(exp, version=2, n_files=2, frames=600, dim=8, seed=11)
    out_root = os.path.join(tmp, "out_kmeans")
    old = ti._KMEANS_N
    ti._KMEANS_N = 100  # 1200 条 > 100 -> 走聚类压缩分支
    try:
        path = train_index(
            exp, version=2, n_cpu=1, mode="auto", outside_root=out_root, seed=1
        )
    finally:
        ti._KMEANS_N = old
    idx = FeatureIndex.load(path)
    assert idx.ntotal == 1200
    print("  聚类分支索引 OK: %s (ntotal=%d)" % (os.path.basename(path), idx.ntotal))


def main() -> None:
    print("=== tests_mel_index ===")
    tmp = tempfile.mkdtemp(prefix="rvcmel_", dir=_ROOT)
    try:
        check_mel_bank_librosa()
        check_mel_pipeline()
        check_index_basic(tmp)
        check_index_errors(tmp)
        check_minibatch_kmeans(tmp)
        check_index_kmeans_branch(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
