# -*- coding: utf-8 -*-
"""RVC 检索改良 — 统一入口（v0.7.0-alpha）

网页 UI 可用性未知，未经过端到端测试；优先使用 CLI。

用法示例：
    python run.py --audio input.wav --model assets/weights/model.pth --mode l2
    python run.py --audio input.wav --model model.pth --index exp.index --mode residual --pitch-db pitch_db.npy
    python run.py --audio input.wav --model model.pth --mode combined_residual --pitch-db pitch_db.npy --source-ids source_ids.npy

关键参数：
    --audio          输入音频（必需）
    --model          模型 .pth，assets/weights 下文件名或绝对路径（必需）
    --index          索引路径（可选）
    --pitch-db       音高数据库 pitch_db.npy（residual/conditional/音高惩罚时需要）
    --source-ids     source_ids.npy（combined_* 时需要）
    --out            输出 wav 路径（默认 outputs/run/）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from runtime.audio import load_audio
from runtime.native_config import Config
from runtime.vc import VC, normalized_speaker_info

# 默认路径（可通过 CLI 参数覆盖；保持通用，不绑定个人工作区）
DEFAULT_OUT_DIR = os.path.join(_ROOT, "outputs", "run")

MODE_MAP = {
    "l2": "l2",
    "residual": "residual",
    "conditional": "conditional_whiten",
    "combined_residual": "combined_residual",
    "combined_conditional": "combined_conditional_whiten",
}


def build_parser():
    p = argparse.ArgumentParser(description="RVC 检索改良统一入口")
    p.add_argument("--audio", required=True, help="输入音频路径")
    p.add_argument("--mode", default="l2",
                   choices=list(MODE_MAP.keys()),
                   help="检索模式（默认 l2）")
    p.add_argument("--model", required=False, default=None, help="模型 .pth（assets/weights 下文件名或绝对路径）")
    p.add_argument("--index", default=None, help="索引路径（.index/.npz）")
    p.add_argument("--pitch-db", default=None, help="音高数据库 pitch_db.npy（residual/conditional/音高惩罚时需要）")
    p.add_argument("--source-ids", default=None, help="同源 id source_ids.npy（combined_* 时需要）")
    p.add_argument("--index-rate", type=float, default=0.75)
    p.add_argument("--f0-method", default="rmvpe",
                   choices=["pm", "rmvpe", "fcpe"])
    p.add_argument("--f0-up-key", type=int, default=0)
    p.add_argument("--protect", type=float, default=0.33)
    p.add_argument("--sid", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--n-segments", type=int, default=6)
    p.add_argument("--max-per-source", type=int, default=2)
    p.add_argument("--coarse-k", type=int, default=64)
    p.add_argument("--lam", type=float, default=0.0,
                   help="音高惩罚系数（仅 l2 模式生效，默认 0）")
    p.add_argument("--temporal", action="store_true")
    p.add_argument("--temporal-window", type=int, default=1)
    p.add_argument("--dynamic-ir", action="store_true")
    p.add_argument("--uv-ir", type=float, default=0.3)
    p.add_argument("--range-adapt", type=str, default=None,
                   help="可选音域适配JSON，如 '{\"mode\":\"median_align\",\"target_median_hz\":220}'")
    return p


def main():
    args = build_parser().parse_args()
    from runtime.range_adapt_runtime import parse_range_adapt_json
    try:
        range_adapt = parse_range_adapt_json(getattr(args, "range_adapt", None))
    except ValueError as e:
        print(f"[error] {e}")
        return 2

    if not os.path.isfile(args.audio):
        print(f"[error] 音频不存在: {args.audio}")
        return 1
    if args.index and not os.path.isfile(args.index):
        print(f"[error] 索引不存在: {args.index}")
        return 1
    if not args.model:
        print("[error] 请通过 --model 指定模型（assets/weights 下文件名或绝对路径）")
        return 1

    mode_v2 = MODE_MAP[args.mode]
    need_pitch_db = mode_v2 in ("residual", "conditional_whiten",
                                "combined_residual",
                                "combined_conditional_whiten") or args.lam > 0
    if need_pitch_db and not (args.pitch_db and os.path.isfile(args.pitch_db)):
        print("[error] 该模式需要 --pitch-db 指向 pitch_db.npy")
        return 1

    need_source_ids = mode_v2.startswith("combined_")
    if need_source_ids and not (args.source_ids and os.path.isfile(args.source_ids)):
        print("[error] combined_* 模式需要 --source-ids 指向 source_ids.npy")
        return 1

    out_dir = DEFAULT_OUT_DIR
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{args.mode}"
    if args.lam > 0:
        tag += f"_lam{args.lam}"
    if args.temporal:
        tag += "_temporal"
    if args.dynamic_ir:
        tag += "_dyir"
    out_path = args.out or os.path.join(out_dir, f"{tag}.wav")

    print(f"[run] mode={args.mode} -> {mode_v2}")
    print(f"[run] audio={args.audio}")
    print(f"[run] index={args.index or '(none)'}")
    print(f"[run] out={out_path}")

    t0 = time.time()
    vc = VC(Config())
    info = vc.get_vc(args.model)
    if not info.get("success"):
        print(f"[error] 模型加载失败: {info.get('error')}")
        return 1

    spk = normalized_speaker_info(vc.cpt, vc.n_spk)
    sid = int(spk[0]["id"]) if (info.get("n_spk") and spk) else args.sid
    print(f"[run] model={args.model} tgt_sr={info['tgt_sr']} "
          f"version={info['version']} sid={sid}")

    audio = np.asarray(load_audio(args.audio, 16000), dtype=np.float32)
    amax = float(np.abs(audio).max()) / 0.95
    if amax > 1:
        audio = audio / amax
    print(f"[run] 输入 {audio.size / 16000.0:.2f}s")

    times = [0.0, 0.0, 0.0]
    kwargs = dict(
        retrieval_mode="ivf", brute_mix=0.0,
        retrieval_mode_v2=mode_v2,
        n_segments=args.n_segments,
        pitch_db_path=(args.pitch_db if need_pitch_db else None),
        pitch_penalty_lambda=args.lam,
        temporal_expansion=args.temporal,
        temporal_window=args.temporal_window,
        dynamic_index_rate=args.dynamic_ir,
        uv_index_rate=args.uv_ir,
        range_adapt=range_adapt,
    )
    if need_source_ids:
        kwargs.update(
            source_ids_path=args.source_ids,
            max_per_source=args.max_per_source,
            coarse_k=args.coarse_k,
        )

    tgt_sr, audio_int16 = vc.pipeline.pipeline(
        vc.hubert_model, vc.net_g, sid, audio, times,
        args.f0_up_key, args.f0_method, args.index or "",
        args.index_rate, int(vc.if_f0), int(vc.tgt_sr), 0, 1.0,
        vc.version, args.protect, progress_cb=None, slice_length=0,
        **kwargs,
    )
    audio_int16 = np.asarray(audio_int16, dtype=np.int16)
    sf.write(out_path, audio_int16, int(tgt_sr))
    wall = time.time() - t0

    manifest = {
        "audio_in": os.path.abspath(args.audio),
        "audio_out": os.path.abspath(out_path),
        "model": args.model,
        "mode": args.mode,
        "mode_v2": mode_v2,
        "index": os.path.abspath(args.index) if args.index else None,
        "index_rate": args.index_rate,
        "f0_method": args.f0_method,
        "f0_up_key": args.f0_up_key,
        "protect": args.protect,
        "sid": sid,
        "n_segments": args.n_segments,
        "max_per_source": args.max_per_source if need_source_ids else None,
        "lam": args.lam,
        "temporal_expansion": args.temporal,
        "temporal_window": args.temporal_window if args.temporal else None,
        "dynamic_index_rate": args.dynamic_ir,
        "uv_index_rate": args.uv_ir if args.dynamic_ir else None,
        "tgt_sr": int(tgt_sr),
        "samples": int(audio_int16.size),
        "duration_s": round(audio_int16.size / max(int(tgt_sr), 1), 3),
        "wall_s": round(wall, 2),
        "retrieval_times": [round(float(t), 3) for t in times],
    }
    manifest_path = os.path.splitext(out_path)[0] + ".json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[done] {wall:.1f}s -> {out_path}")
    print(f"[done] manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
