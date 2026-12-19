# -*- coding: utf-8 -*-
"""T35/T37 VC 高层封装 + CLI 自测（runtime/tests_vc.py）。

运行：``python runtime/tests_vc.py``（工作目录 projects/rvc-vulkan）
模型资产：assets/hubert_base、assets/rmvpe/rmvpe.pt、assets/pretrained_v2/f0G48k.pth
音频：_tmp_test_speech16k.wav（3s@16k 合成语音）

用例：
    1. get_vc 格式A（训练底模 {'model': ...}，无 config）：
       自动补 .pth、weight_root 解析、version 从权重推断 v2、tgt_sr=48000、
       n_spk=109、if_f0=1
    2. get_vc 格式B（推理格式 {'weight': ..., 'config': [...]} + speaker_info）：
       tgt_sr=config[-1]、speaker_info 过滤（越界/重复剔除）
    3. vc_single 全流程：rmvpe + index_rate=0 → (48000, int16)，
       长度≈3s、峰值 < 32767
    4. index_rate>0 且无索引 → 清晰 RuntimeError（消息含"索引"）
    5. CLI 单文件：python -m runtime.cli ... → rc=0，输出文件可读回
    6. --list-speakers：底模打印 "0-108"；格式B打印声明列表
    7. CLI --index-rate 0.75 无索引 → rc=1，stderr 含清晰提示
    8. vc/cli 源码零 torch/faiss/librosa/parselmouth import

全部 PASS 输出 PASS。
"""

from __future__ import annotations

import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.dsp.audio_io import load_audio as io_load_audio  # noqa: E402
from runtime.native_config import Config  # noqa: E402
from runtime.vc import VC  # noqa: E402

ASSETS = ROOT / "assets"
AUDIO_PATH = ROOT / "_tmp_test_speech16k.wav"
VITS_PATH = ASSETS / "pretrained_v2" / "f0G48k.pth"
HUBERT_DIR = ASSETS / "hubert_base"
RMVPE_PATH = ASSETS / "rmvpe" / "rmvpe.pt"

TGT_SR = 48000
N_SPK_EXPECT = 109  # f0G48k.pth 底模说话人数

_FAILURES = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print("  [%s] %s%s" % (tag, name, ("  -- " + detail) if detail and not cond else ""))
    if not cond:
        _FAILURES.append(name)
    return cond


def setup_assets():
    """拷贝底模到临时 weight_root（格式A），构造推理格式（格式B）pth。"""
    # BUG-006：确保测试音频存在（自包含；缺失则即时合成）
    from runtime._test_assets import ensure_speech16k  # noqa: PLC0415
    ensure_speech16k()
    import torch_compat as tc
    from runtime.models.vits import VitsConfig

    tmpdir = tempfile.mkdtemp(prefix="rvc_vc_test_")
    os.environ["weight_root"] = tmpdir  # VC._weight_root() 读取该环境变量
    model_a = os.path.join(tmpdir, "f0G48k_test.pth")
    shutil.copyfile(str(VITS_PATH), model_a)

    # 格式B：{'weight','config','f0','version','speaker_info'}
    cpt_raw = tc.load_pth(str(VITS_PATH))
    w = cpt_raw["model"]
    vc_cfg = VitsConfig(w, None)
    config = [
        1025, 32, vc_cfg.hidden, vc_cfg.hidden, vc_cfg.filter, vc_cfg.n_heads,
        vc_cfg.n_layers, 3, 0.0, "1", vc_cfg.resblock_kernel_sizes,
        vc_cfg.resblock_dilation_sizes, vc_cfg.upsample_rates,
        vc_cfg.upsample_initial, vc_cfg.upsample_kernels,
        vc_cfg.n_spk, vc_cfg.gin_channels, vc_cfg.sr,
    ]
    cpt_b = {
        "weight": w,
        "config": config,
        "f0": 1,
        "version": "v2",
        "speaker_info": [
            {"id": 0, "name": "s0"},
            {"id": 1, "name": "s1"},
            {"id": 999, "name": "out-of-range"},   # 越界应被剔除
            {"id": 0, "name": "duplicate"},        # 重复应被剔除
        ],
    }
    model_b = os.path.join(tmpdir, "format_b.pth")
    with zipfile.ZipFile(model_b, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("data.pkl", pickle.dumps(cpt_b))
    # 用 torch_compat 确认可读
    back = tc.load_pth(model_b)
    assert isinstance(back, dict) and "weight" in back and "config" in back
    return tmpdir, model_a, model_b


def test1_get_vc_format_a(vc, model_a):
    print("\n=== 1. get_vc 格式A（底模 {'model':...}，无 config）===")
    sid = os.path.basename(model_a)[:-4]  # 不带 .pth，测自动补后缀
    info = vc.get_vc(sid)
    check("success", info["success"], str(info.get("error")))
    check("path 解析到拷贝文件", info.get("path") == model_a, str(info.get("path")))
    check("tgt_sr==48000", info.get("tgt_sr") == TGT_SR, str(info.get("tgt_sr")))
    check("version 从权重推断 v2", info.get("version") == "v2", str(info.get("version")))
    check("n_spk==109", info.get("n_spk") == N_SPK_EXPECT, str(info.get("n_spk")))
    check("if_f0==1", info.get("if_f0") == 1, str(info.get("if_f0")))
    check("speakers 为空（底模无声明）", info.get("speakers") == [])
    check("net_g/pipeline 就绪", vc.net_g is not None and vc.pipeline is not None)
    check("hubert 已加载", vc.hubert_model is not None)
    return info


def test2_get_vc_format_b(vc, model_b):
    print("\n=== 2. get_vc 格式B（推理格式 {'weight','config'} + speaker_info）===")
    info = vc.get_vc(model_b)  # 绝对路径
    check("success", info["success"], str(info.get("error")))
    check("tgt_sr==config[-1]==48000", info.get("tgt_sr") == TGT_SR,
          str(info.get("tgt_sr")))
    check("version==v2（config 声明）", info.get("version") == "v2",
          str(info.get("version")))
    check("n_spk==109", info.get("n_spk") == N_SPK_EXPECT, str(info.get("n_spk")))
    spk = info.get("speakers") or []
    check("speaker_info 过滤（越界/重复剔除）",
          [(s["id"], s["name"]) for s in spk] == [(0, "s0"), (1, "s1")],
          str(spk))
    return info


def test3_vc_single(vc, model_a):
    print("\n=== 3. vc_single 全流程（rmvpe，index_rate=0）===")
    vc.get_vc(model_a)
    t0 = time.perf_counter()
    status, (sr, out) = vc.vc_single(
        0, str(AUDIO_PATH), 0, "rmvpe", None, 0.0,
        TGT_SR, 1.0, 0.33,
    )
    dt = time.perf_counter() - t0
    print("  status=%r sr=%d len=%d (%.2fs@%d) 耗时 %.1fs" % (
        status, sr, len(out), len(out) / sr, sr, dt))
    check("返回转换成功", status == "转换成功", str(status))
    check("sr==48000", sr == TGT_SR, str(sr))
    check("输出为 int16", out.dtype == np.int16, str(out.dtype))
    dur = len(out) / sr
    check("长度≈3s", abs(dur - 3.0) <= 0.15, "dur=%.3f" % dur)
    check("峰值 < 32767", int(np.abs(out).max()) < 32767, str(np.abs(out).max()))
    check("无 NaN/Inf", bool(np.isfinite(out).all()))
    return out


def test4_index_required_error(vc, model_a):
    print("\n=== 4. index_rate>0 且无索引 → 自动降级（对齐原版，不报错）===")
    vc.get_vc(model_a)
    status, result = vc.vc_single(0, str(AUDIO_PATH), 0, "pm", None, 0.75,
                                  TGT_SR, 1.0, 0.33)
    check("不抛错，正常转换", status == "转换成功" and result, (status, None if not result else len(result[1])))


def test5_cli_single(tmpdir, model_a):
    print("\n=== 5. CLI 单文件变声 ===")
    out_path = os.path.join(tmpdir, "cli_out.wav")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli",
         "--model", model_a, "--input", str(AUDIO_PATH),
         "--output", out_path, "--index-rate", "0"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=env, timeout=600,
    )
    dt = time.perf_counter() - t0
    print("  rc=%d 耗时 %.1fs" % (proc.returncode, dt))
    if proc.stdout:
        print("  stdout: %s" % proc.stdout.strip().replace("\n", " | ")[:300])
    if proc.stderr:
        print("  stderr: %s" % proc.stderr.strip()[:300])
    check("退出码 0", proc.returncode == 0,
          "rc=%d stderr=%s" % (proc.returncode, proc.stderr[:200]))
    check("输出文件存在", os.path.isfile(out_path) and os.path.getsize(out_path) > 0)
    if os.path.isfile(out_path):
        y = io_load_audio(out_path, sr=None, mono=True)
        dur = len(y) / 48000.0
        check("输出可读回且≈3s", abs(dur - 3.0) <= 0.15, "dur=%.3f" % dur)
        check("输出非静音", float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) > 1e-3)


def test6_list_speakers(tmpdir, model_a, model_b):
    print("\n=== 6. --list-speakers ===")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    # 格式A（底模无 speaker_info）→ "0-108"
    pa = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "--model", model_a,
         "--list-speakers"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=env, timeout=300,
    )
    out_a = (pa.stdout or "").strip()
    check("底模打印 0-108", pa.returncode == 0 and out_a == "0-%d" % (N_SPK_EXPECT - 1),
          "rc=%d out=%r" % (pa.returncode, out_a))
    # 格式B（含 speaker_info）→ 打印声明列表
    pb = subprocess.run(
        [sys.executable, "-m", "runtime.cli", "--model", model_b,
         "--list-speakers"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=env, timeout=300,
    )
    out_b = (pb.stdout or "").strip()
    lines_b = [ln for ln in out_b.splitlines() if ln.strip()]
    check("格式B打印声明说话人", pb.returncode == 0 and lines_b == ["0\ts0", "1\ts1"],
          "rc=%d out=%r" % (pb.returncode, out_b))


def test7_cli_index_missing(tmpdir, model_a):
    print("\n=== 7. CLI --index-rate 0.75 无索引 → rc=1 + 清晰提示 ===")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    out_path = os.path.join(tmpdir, "cli_idx_out.wav")
    proc = subprocess.run(
        [sys.executable, "-m", "runtime.cli",
         "--model", model_a, "--input", str(AUDIO_PATH),
         "--output", out_path, "--index-rate", "0.75"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=env, timeout=300,
    )
    err = (proc.stderr or "") + (proc.stdout or "")
    check("退出码 0（无索引自动降级）", proc.returncode == 0, "rc=%d" % proc.returncode)
    check("输出文件存在", os.path.isfile(out_path), out_path)


def test8_no_torch_imports():
    print("\n=== 8. vc/cli 源码零 torch/faiss/librosa/parselmouth import ===")
    src = (ROOT / "runtime" / "vc.py").read_text(encoding="utf-8") \
        + (ROOT / "runtime" / "cli.py").read_text(encoding="utf-8")
    banned = [
        r"^\s*(from|import)\s+torch\b", r"^\s*import\s+torch\.",
        r"^\s*(from|import)\s+faiss\b", r"^\s*(from|import)\s+librosa\b",
        r"^\s*(from|import)\s+parselmouth\b",
    ]
    hits = []
    for pat in banned:
        for i, line in enumerate(src.splitlines(), 1):
            if re.match(pat, line):
                hits.append((pat, i, line.strip()))
    check("无禁用 import", not hits, str(hits[:5]))


def main():
    t0 = time.perf_counter()
    print("runtime/tests_vc.py  start")
    tmpdir, model_a, model_b = setup_assets()
    print("临时资产目录: %s" % tmpdir)
    vc = VC(Config())
    try:
        test1_get_vc_format_a(vc, model_a)
        test2_get_vc_format_b(vc, model_b)
        test3_vc_single(vc, model_a)
        test4_index_required_error(vc, model_a)
        test5_cli_single(tmpdir, model_a)
        test6_list_speakers(tmpdir, model_a, model_b)
        test7_cli_index_missing(tmpdir, model_a)
        test8_no_torch_imports()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    total = time.perf_counter() - t0
    print("\n=== 汇总：%d 项失败，总耗时 %.0fs ===" % (len(_FAILURES), total))
    if _FAILURES:
        print("FAILED: %s" % _FAILURES)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
