# -*- coding: utf-8 -*-
"""全链路跑分：preprocess -> f0 -> hubert -> train -> infer -> smoke。

用法（项目根、MSYS bash）::

    python tools/bench/full_chain_bench.py                     # 默认每阶段 2 次重复
    python tools/bench/full_chain_bench.py --reps 3
    python tools/bench/full_chain_bench.py --stages preprocess,f0,hubert
    python tools/bench/full_chain_bench.py --train-steps 1,3 --train-batches 1

设计约束
--------
- **只读**仓库既有数据：子集从 workspaces/gan2/gan2/exp/0_gt_wavs 抽 N 个切片，
  推理用 examples/minimal/input_5s.wav + assets/weights/gan1_e50_s4100.pth。
- 所有中间产物写 _archive/<date>-cleanup/bench_products_<date>/bench_fullchain/<runId>，
  不污染源码目录、不写 workspaces/（默认不建 workspaces/.train_lock；
  需要与其它训练互斥时显式加 --lock）。
- 每个配置单起子进程，避免进程内状态（显存池/图缓存）污染计时。
- 每阶段默认 >= 2 次重复；报告 mean / median / min / max / stdev / CV / 相对极差。
- 训练默认走 runtime/train/adaptive.py 的自动模式（本机 16GB 显存 -> normal）。
  实测 RVC_ADAPTIVE=0 + batch=3 会在 rvc_mem_upload 处 VkFailed，故不强制关闭自适应。
- 输出：tools/bench/reports/fullchain_<时间戳>.json + 同名 .md。
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
PROJECT_EXP = os.path.join(ROOT, "workspaces", "gan2", "gan2", "exp")
INFER_MODEL = os.path.join(ROOT, "assets", "weights", "gan1_e50_s4100.pth")
INFER_INPUT = os.path.join(ROOT, "examples", "minimal", "input_5s.wav")
DLL = os.path.join(ROOT, "engine", "zig-out", "bin", "rvc_core.dll")
SCHEMA = "rvc-vulkan-fullchain-bench/1"
STEP_SEGS = ["g_fwd", "wave", "prep", "d_step", "g_disc", "kl",
             "melcalc", "mel", "g_bwd", "opt_g", "tail"]


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def rel(path):
    try:
        return os.path.relpath(path, ROOT).replace("\\", "/")
    except ValueError:
        return path


def _decode(raw):
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def _tail(text, limit=4000):
    text = text or ""
    return text if len(text) <= limit else "...\n" + text[-limit:]


def run(cmd, env_extra=None, timeout=None, cwd=None):
    """跑一条子命令，返回 wall/rc/stdout/stderr（字符串）。"""
    env = os.environ.copy()
    env.update(env_extra or {})
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=cwd or ROOT, env=env,
                              capture_output=True, timeout=timeout)
        wall = time.perf_counter() - t0
        return {"cmd": [str(c) for c in cmd], "wall_s": wall,
                "rc": proc.returncode,
                "stdout": _decode(proc.stdout), "stderr": _decode(proc.stderr),
                "timeout": False}
    except subprocess.TimeoutExpired as exc:
        wall = time.perf_counter() - t0
        out = exc.stdout or b""
        err = exc.stderr or b""
        return {"cmd": [str(c) for c in cmd], "wall_s": wall, "rc": None,
                "stdout": _decode(out) if isinstance(out, bytes) else str(out),
                "stderr": _decode(err) if isinstance(err, bytes) else str(err),
                "timeout": True}


def summarize(values):
    """mean/median/min/max/stdev/CV/相对极差。"""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    n = len(vals)
    mean = statistics.fmean(vals)
    median = statistics.median(vals)
    lo, hi = min(vals), max(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    return {
        "n": n, "mean": mean, "median": median, "min": lo, "max": hi,
        "sum": sum(vals), "stdev": sd,
        "cv": (sd / mean) if mean else None,
        "rel_range": ((hi - lo) / mean) if mean else None,
        "values": vals,
    }


def counted(reps):
    """去掉 warmup 重复（--warmup 时每阶段第一条只记录、不计入统计）。"""
    return [x for x in reps if not x.get("warmup")]


def mark_warmup(reps, enabled):
    """启用 warmup 时把第一条标记为预热（仍保留原始数据）。"""
    if enabled and reps:
        reps[0]["warmup"] = True
    return reps


def _now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _date_tag():
    return _dt.date.today().isoformat()


# ---------------------------------------------------------------------------
# 机器信息
# ---------------------------------------------------------------------------
def _ps(script, timeout=90):
    if os.name != "nt":
        return ""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, timeout=timeout)
        return _decode(proc.stdout).strip()
    except Exception:  # noqa: BLE001
        return ""


def _ram_gb_ctypes():
    if os.name != "nt":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {"total_gb": stat.ullTotalPhys / (1024 ** 3),
                "available_gb": stat.ullAvailPhys / (1024 ** 3)}
    except Exception:  # noqa: BLE001
        return None


def _git(args):
    rec = run(["git"] + args, timeout=60)
    return rec["stdout"].strip() if rec["rc"] == 0 else ""


def machine_info():
    cpu_name = cores = logical = ""
    line = _ps('Get-CimInstance Win32_Processor | ForEach-Object { '
               '"$($_.Name)|$($_.NumberOfCores)|$($_.NumberOfLogicalProcessors)" }')
    if line:
        parts = line.splitlines()[0].split("|")
        cpu_name = parts[0].strip()
        if len(parts) > 1:
            cores = parts[1].strip()
        if len(parts) > 2:
            logical = parts[2].strip()
    gpus = []
    for ln in _ps('Get-CimInstance Win32_VideoController | ForEach-Object { '
                  '"$($_.Name)|$($_.DriverVersion)" }').splitlines():
        if "|" in ln:
            name, drv = ln.split("|", 1)
            gpus.append({"name": name.strip(), "driver": drv.strip()})
    ram_total = _ps('[math]::Round((Get-CimInstance Win32_ComputerSystem)'
                    '.TotalPhysicalMemory/1GB,2)')
    mem = _ram_gb_ctypes() or {}
    dll_info = None
    if os.path.isfile(DLL):
        with open(DLL, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        st = os.stat(DLL)
        dll_info = {"path": rel(DLL), "bytes": st.st_size,
                    "sha256": digest, "sha256_16": digest[:16],
                    "mtime": _dt.datetime.fromtimestamp(st.st_mtime)
                    .isoformat(timespec="seconds")}
    vulkan_device = ""
    probe = run([PY, "-c",
                 "from runtime import _vulkan as v; print(v.device_name())"],
                timeout=180)
    if probe["rc"] == 0 and probe["stdout"].strip():
        vulkan_device = probe["stdout"].strip().splitlines()[-1]
    return {
        "host": platform.node(),
        "os": platform.platform(),
        "gpu_adapters": gpus,
        "gpu_vulkan_device": vulkan_device,
        "cpu": {"name": cpu_name, "cores": cores, "logical": logical,
                "os_cpu_count": os.cpu_count()},
        "ram": {"total_gb_reported": float(ram_total) if ram_total else None,
                "total_gb": round(mem.get("total_gb", 0), 2) if mem else None,
                "available_gb_at_start": round(mem.get("available_gb", 0), 2) if mem else None},
        "python": {"version": platform.python_version(),
                   "implementation": platform.python_implementation(),
                   "executable": sys.executable},
        "dll": dll_info,
        "git": {"head": _git(["rev-parse", "HEAD"]),
                "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
                "dirty_files": len([x for x in _git(["status", "--porcelain"]).splitlines() if x])},
    }


def competing_training():
    """其它在跑的 python 训练进程（只读探测，用于判断数字是否被抢卡污染）。"""
    if os.name != "nt":
        return []
    out = _ps('Get-CimInstance Win32_Process -Filter "Name=\'python.exe\'" | '
              'ForEach-Object { "$($_.ProcessId)|$($_.WorkingSetSize)|$($_.CommandLine)" }')
    rows = []
    for ln in out.splitlines():
        parts = ln.split("|", 2)
        if len(parts) < 3:
            continue
        pid, rss, cmdline = parts
        low = cmdline.lower()
        if "train" in low or "bench" in low:
            rows.append({"pid": pid,
                         "rss_mb": round(int(rss) / (1024 ** 2), 1) if rss.isdigit() else None,
                         "cmdline": cmdline.strip()[:300]})
    return rows


# ---------------------------------------------------------------------------
# 解析器
# ---------------------------------------------------------------------------
STEP_PROF_RE = re.compile(r"\[STEP-PROF\] sum=([\d.]+)s (.+)")
LOSS_RE = re.compile(r"^step\s+(\d+) \| d=([\d.]+) g=([\d.]+) fm=([\d.]+) "
                     r"mel=([\d.]+) kl=([\d.]+) total=([\d.]+)")
DONE_RE = re.compile(r"\[done\] ([\d.]+)s -> (.+)")
SMOKE_STEP_RE = re.compile(r"^\[(PASS|FAIL)\] ([A-Za-z0-9_.]+) \(([\d.]+)s\) :: (.*)$")
TOTAL_SEC_RE = re.compile(r"^TOTAL_SEC: ([\d.]+)")


def parse_step_prof(text):
    rows = []
    for line in (text or "").splitlines():
        m = STEP_PROF_RE.search(line)
        if not m:
            continue
        segs = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", m.group(2))}
        rows.append({"sum_s": float(m.group(1)), "segments": segs})
    return rows


def parse_losses(text):
    rows = []
    for line in (text or "").splitlines():
        m = LOSS_RE.match(line.strip())
        if m:
            rows.append({"step": int(m.group(1)), "d": float(m.group(2)),
                         "g": float(m.group(3)), "fm": float(m.group(4)),
                         "mel": float(m.group(5)), "kl": float(m.group(6)),
                         "total": float(m.group(7))})
    return rows


def parse_smoke(text):
    steps = []
    total = None
    for line in (text or "").splitlines():
        m = SMOKE_STEP_RE.match(line.strip())
        if m:
            steps.append({"status": m.group(1), "name": m.group(2),
                          "seconds": float(m.group(3)), "detail": m.group(4)})
            continue
        t = TOTAL_SEC_RE.match(line.strip())
        if t:
            total = float(t.group(1))
    return steps, total


def wav_metrics(path):
    try:
        import numpy as np
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        arr = np.asarray(data).reshape(-1)
        if arr.size == 0:
            return {"ok": False, "error": "empty"}
        return {"ok": True, "sr": int(sr), "samples": int(arr.size),
                "duration_s": float(arr.size / max(int(sr), 1)),
                "peak": float(np.abs(arr).max()),
                "rms": float(np.sqrt(np.mean(arr.astype("float64") ** 2)))}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# 各阶段
# ---------------------------------------------------------------------------
def make_work_root(override):
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if override:
        return os.path.join(override, "run_" + stamp)
    base = os.path.join(ROOT, "_archive", "%s-cleanup" % _date_tag(),
                        "bench_products_%s" % _dt.date.today().strftime("%Y%m%d"),
                        "bench_fullchain")
    return os.path.join(base, "run_" + stamp)


def prepare_subset(work, count):
    """从工作区 0_gt_wavs 抽 count 个切片作为 preprocess 输入（只读源，复制到工作目录）。"""
    src = os.path.join(PROJECT_EXP, "0_gt_wavs")
    dst = os.path.join(work, "subset_in")
    os.makedirs(dst, exist_ok=True)
    names = sorted(n for n in os.listdir(src) if n.lower().endswith(".wav"))
    picked = names[:count]
    for name in picked:
        shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
    return dst, picked


def stage_preprocess(cfg, ctx):
    inp = ctx["subset_dir"]
    reps = []
    for r in range(cfg.reps + (1 if cfg.warmup else 0)):
        exp = os.path.join(ctx["work"], "preprocess", "exp_r%d" % r)
        cmd = [PY, "-m", "runtime.train.preprocess", inp, "48000", "4", exp,
               "False", "3.7"]
        rec = run(cmd, timeout=cfg.timeout)
        counts = {}
        for sub in ("0_gt_wavs", "1_16k_wavs"):
            d = os.path.join(exp, sub)
            counts[sub] = len(os.listdir(d)) if os.path.isdir(d) else 0
        rep = {"repeat": r, "wall_s": rec["wall_s"], "rc": rec["rc"],
               "outputs": counts, "stderr_tail": _tail(rec["stderr"], 800)}
        if rec["rc"] != 0:
            rep["stdout_tail"] = _tail(rec["stdout"], 1200)
        reps.append(rep)
    mark_warmup(reps, cfg.warmup)
    done = counted(reps)
    entry = {
        "id": "preprocess", "stage": "preprocess",
        "config": "subset=%d files, sr=48000, n_p=4, per=3.7" % len(ctx["subset_files"]),
        "metric": "wall_s", "unit": "s", "status": "ok",
        "stats": summarize([r["wall_s"] for r in done]),
        "throughput": {
            "input_files": len(ctx["subset_files"]),
            "output_slices_median": statistics.median(
                [(r["outputs"].get("0_gt_wavs") or 0) for r in done]) if done else None,
            "files_per_s": ((len(ctx["subset_files"]) / statistics.median(
                [r["wall_s"] for r in done])) if done else None),
        },
        "repeats": reps,
    }
    if any(r["rc"] != 0 for r in reps):
        entry["status"] = "failed"
    return entry


def _extract_stage(ctx, name, subdirs, cmd_factory):
    cfg = ctx["cfg"]
    exp = ctx["base_exp"]
    reps = []
    for r in range(cfg.reps + (1 if cfg.warmup else 0)):
        for sub in subdirs:
            shutil.rmtree(os.path.join(exp, sub), ignore_errors=True)
        rec = run(cmd_factory(exp), timeout=cfg.timeout)
        produced = {}
        for sub in subdirs:
            d = os.path.join(exp, sub)
            produced[sub] = len(os.listdir(d)) if os.path.isdir(d) else 0
        reps.append({"repeat": r, "wall_s": rec["wall_s"], "rc": rec["rc"],
                     "outputs": produced,
                     "stdout_tail": _tail(rec["stdout"], 600),
                     "stderr_tail": _tail(rec["stderr"], 600)})
    mark_warmup(reps, cfg.warmup)
    done = counted(reps)
    entry = {"id": name, "stage": name, "config": "exp=%s, n_p=1" % rel(exp),
             "metric": "wall_s", "unit": "s", "status": "ok",
             "stats": summarize([x["wall_s"] for x in done]),
             "files_median": statistics.median(
                 [sum((x["outputs"] or {}).values()) for x in done]) if done else None,
             "repeats": reps}
    if any(x["rc"] != 0 for x in reps):
        entry["status"] = "failed"
    return entry


def stage_f0(cfg, ctx):
    return _extract_stage(ctx, "extract_f0", ["2a_f0", "2b-f0nsf"],
                          lambda exp: [PY, "-m", "runtime.train.extract_f0",
                                       exp, "pm", "1"])


def stage_hubert(cfg, ctx):
    return _extract_stage(ctx, "extract_hubert", ["3_feature768"],
                          lambda exp: [PY, "-m", "runtime.train.extract_hubert",
                                       exp, "2", "1"])


def stage_train(cfg, ctx):
    entries = []
    for batch in cfg.train_batches:
        for steps in cfg.train_steps:
            reps = []
            for r in range(cfg.train_reps + (1 if cfg.warmup else 0)):
                out_dir = os.path.join(ctx["work"], "train",
                                       "b%d_s%d" % (batch, steps), "r%d" % r)
                os.makedirs(out_dir, exist_ok=True)
                env = {"RVC_TRAIN_STEP_PROFILE": "1",
                       "RVC_TRAIN_BATCH_SIZE": str(batch)}
                cmd = [PY, "-m", "runtime.train.train", ctx["base_exp"],
                       "--steps", str(steps), "--save_every", str(steps + 1000),
                       "--log_interval", "1", "--out_dir", out_dir]
                rec = run(cmd, env_extra=env, timeout=cfg.timeout)
                text = (rec["stdout"] or "") + "\n" + (rec["stderr"] or "")
                prof = parse_step_prof(text)
                losses = parse_losses(rec["stdout"] or "")
                seg_means = {}
                if prof:
                    for seg in STEP_SEGS:
                        vals = [p["segments"].get(seg) for p in prof
                                if p["segments"].get(seg) is not None]
                        if vals:
                            seg_means[seg] = statistics.fmean(vals)
                rep = {"repeat": r, "wall_s": rec["wall_s"], "rc": rec["rc"],
                       "steps_measured": len(prof),
                       "step_sums": [p["sum_s"] for p in prof],
                       "step_mean_s": (statistics.fmean([p["sum_s"] for p in prof])
                                       if prof else None),
                       "step_steady_s": (statistics.fmean([p["sum_s"] for p in prof[1:]])
                                         if len(prof) > 1 else None),
                       "segments_mean_s": seg_means,
                       "loss_last": losses[-1] if losses else None,
                       "env": env}
                if rec["rc"] != 0 or rec["timeout"]:
                    rep["error_tail"] = _tail(text, 2500)
                reps.append(rep)
            mark_warmup(reps, cfg.warmup)
            ok = [r for r in counted(reps) if r["rc"] == 0 and r["step_mean_s"]]
            # 主指标取稳态（丢掉 step 1：含一次性建图 / alloc，见 AGENTS.md §2）；
            # steps=1 时没有稳态值，退回包含首步的均值。
            steady = [r["step_steady_s"] for r in ok if r["step_steady_s"] is not None]
            use_steady = bool(steady)
            entry = {
                "id": "train_b%d_s%d" % (batch, steps), "stage": "train",
                "config": "batch=%d steps=%d (RVC_TRAIN_STEP_PROFILE=1, adaptive=auto)"
                          % (batch, steps),
                "metric": "step_steady_s" if use_steady else "step_mean_s",
                "unit": "s/step",
                # partial = 有重复失败（如显存竞争 VkFailed），成功那几次的数字仍可用；
                # 失败明细见 repeats[].error_tail。
                "status": "ok" if len(ok) == len(counted(reps)) else ("failed" if not ok else "partial"),
                "reps_ok": len(ok), "reps_total": len(counted(reps)),
                "stats": summarize(steady if use_steady else [r["step_mean_s"] for r in ok]),
                "all_step_stats": summarize([r["step_mean_s"] for r in ok]),
                "wall_stats": summarize([r["wall_s"] for r in reps]),
                "segments": {
                    seg: summarize([r["segments_mean_s"].get(seg) for r in ok])
                    for seg in STEP_SEGS
                    if any(r["segments_mean_s"].get(seg) is not None for r in ok)},
                "per_step_s": [r["step_sums"] for r in reps],
                "repeats": reps,
            }
            entries.append(entry)
    return entries


def stage_infer(cfg, ctx):
    reps = []
    for r in range(cfg.reps + (1 if cfg.warmup else 0)):
        out_wav = os.path.join(ctx["work"], "infer", "run%d.wav" % r)
        os.makedirs(os.path.dirname(out_wav), exist_ok=True)
        cmd = [PY, "run.py", "--audio", INFER_INPUT, "--model", INFER_MODEL,
               "--index-rate", "0", "--f0-method", "rmvpe", "--out", out_wav]
        rec = run(cmd, timeout=cfg.timeout)
        done = DONE_RE.search(rec["stdout"] or "")
        manifest = {}
        mpath = os.path.splitext(out_wav)[0] + ".json"
        if os.path.isfile(mpath):
            try:
                with open(mpath, "r", encoding="utf-8") as fh:
                    manifest = json.load(fh)
            except Exception:  # noqa: BLE001
                manifest = {}
        metrics = wav_metrics(out_wav) if os.path.isfile(out_wav) else {"ok": False}
        reps.append({
            "repeat": r, "wall_s": rec["wall_s"], "rc": rec["rc"],
            "reported_pipeline_s": float(done.group(1)) if done else None,
            "manifest_wall_s": manifest.get("wall_s"),
            "manifest_retrieval_times": manifest.get("retrieval_times"),
            "output": metrics,
            "stdout_tail": _tail(rec["stdout"], 800),
            "stderr_tail": _tail(rec["stderr"], 800),
        })
    mark_warmup(reps, cfg.warmup)
    done = counted(reps)
    entry = {"id": "infer_run_py", "stage": "infer",
             "config": "run.py model=gan1_e50_s4100.pth index_rate=0 f0=rmvpe in=input_5s.wav",
             "metric": "pipeline_s", "unit": "s", "status": "ok",
             "stats": summarize([x["reported_pipeline_s"] for x in done]),
             "wall_stats": summarize([x["wall_s"] for x in done]),
             "realtime_factor": _rtf(done),
             "repeats": reps}
    if any(x["rc"] != 0 for x in reps):
        entry["status"] = "failed"
    cli_out = os.path.join(ctx["work"], "infer", "cli_out.wav")
    cli = run([PY, "-m", "infer.cli", "--model", INFER_MODEL, "--input", INFER_INPUT,
               "--output", cli_out, "--index-rate", "0", "--overwrite"],
              timeout=cfg.timeout)
    entry["infer_cli_probe"] = {
        "cmd": "python -m infer.cli ...", "rc": cli["rc"],
        "stderr_tail": _tail(cli["stderr"], 1200),
        "stdout_tail": _tail(cli["stdout"], 600),
    }
    return entry


def _rtf(reps):
    """实时率倍速 = 输出音频时长 / 推理耗时（>1 表示比实时快）。"""
    pairs = [(r.get("output") or {}).get("duration_s")
             for r in reps if r.get("reported_pipeline_s")]
    durs = [d for d in pairs if d]
    if not durs:
        return None
    dur = statistics.median(durs)
    wall = statistics.median([r["reported_pipeline_s"] for r in reps
                              if r.get("reported_pipeline_s")])
    return {"audio_s": dur, "infer_s": wall, "speedup_x": (dur / wall) if wall else None}


def stage_smoke(cfg, ctx):
    entries = []
    for script in ("smoke_test.py", os.path.join("runtime", "smoke_test.py")):
        reps = []
        for r in range(cfg.reps + (1 if cfg.warmup else 0)):
            rec = run([PY, script], timeout=cfg.timeout)
            text = (rec["stdout"] or "") + "\n" + (rec["stderr"] or "")
            steps, total = parse_smoke(text)
            reps.append({"repeat": r, "wall_s": rec["wall_s"], "rc": rec["rc"],
                         "total_sec": total, "steps": steps,
                         "stdout_tail": _tail(rec["stdout"], 1000)})
        mark_warmup(reps, cfg.warmup)
        done = counted(reps)
        step_medians = {}
        for name in sorted({s["name"] for x in done for s in (x.get("steps") or [])}):
            vals = [s["seconds"] for x in done for s in (x.get("steps") or [])
                    if s["name"] == name]
            step_medians[name] = round(statistics.median(vals), 3) if vals else None
        entries.append({
            "id": "smoke_" + script.replace(os.sep, "_").replace(".py", ""),
            "stage": "smoke", "config": script, "metric": "total_sec",
            "unit": "s", "status": "ok" if all(x["rc"] == 0 for x in reps) else "failed",
            "stats": summarize([x["total_sec"] for x in done]),
            "wall_stats": summarize([x["wall_s"] for x in done]),
            "step_median_s": step_medians,
            "repeats": reps})
    return entries


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def _fmt(v, digits=3):
    if v is None:
        return "-"
    if isinstance(v, int):
        return str(v)
    return ("%%.%df" % digits) % v


def _pct(v):
    return "-" if v is None else "%.1f%%" % (v * 100.0)


def _q(text):
    return "'" + str(text) + "'"


def write_markdown(report, path):
    m = report["machine"]
    cfg = report["config"]
    lines = []
    add = lines.append
    add("# RVC-Vulkan 全链路跑分基线")
    add("")
    add("> 自动生成：tools/bench/full_chain_bench.py。原始数据见同名 JSON。")
    add("")
    add("- 生成时间：" + _q(report["generated_at"]))
    add("- 运行目录：" + _q(report["run_id"]))
    add("- 每阶段重复次数：%d（训练每个配置 %d 次）" % (cfg["reps"], cfg["train_reps"]))
    add("- 口径：CV = stdev/mean，相对极差 = (max-min)/mean。单步训练含一次性建图/alloc，"
        "不是稳态性能结论（AGENTS.md §2）。")
    add("")
    add("## 机器")
    add("")
    add("| 项 | 值 |")
    add("|---|---|")
    add("| GPU（Vulkan 设备） | %s |" % (m.get("gpu_vulkan_device") or "-"))
    add("| GPU 适配器 | %s |" % ("<br>".join(
        "%s (driver %s)" % (g["name"], g["driver"]) for g in m.get("gpu_adapters", [])) or "-"))
    add("| CPU | %s（%s 核 / %s 线程） |" % (m["cpu"]["name"], m["cpu"]["cores"], m["cpu"]["logical"]))
    add("| 内存 | %s GB（起始可用 %s GB） |" % (m["ram"]["total_gb"], m["ram"]["available_gb_at_start"]))
    add("| Python | %s（%s） |" % (m["python"]["version"], m["python"]["executable"]))
    add("| OS | %s |" % m["os"])
    if m.get("dll"):
        add("| rvc_core.dll | %s，%d B，sha256 前 16 位 %s |"
            % (m["dll"]["path"], m["dll"]["bytes"], m["dll"]["sha256_16"]))
    add("| git | %s（未提交文件 %d 个） |" % (m["git"]["head"][:12], m["git"]["dirty_files"]))
    add("")
    add("## 汇总")
    add("")
    add("| 阶段 | 配置 | 主指标 | n | mean | median | min | max | CV | 相对极差 |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for e in report["benchmarks"]:
        st = e.get("stats") or {}
        add("| %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s | %s |"
            % (e["stage"], e["config"], e["metric"], e["unit"], st.get("n", 0),
               _fmt(st.get("mean")), _fmt(st.get("median")),
               _fmt(st.get("min")), _fmt(st.get("max")),
               _pct(st.get("cv")), _pct(st.get("rel_range"))))
    add("")
    train_entries = [e for e in report["benchmarks"] if e["stage"] == "train"]
    if train_entries:
        add("## 训练分段（STEP-PROF 各段均值，单位 s/step）")
        add("")
        segs = [s for s in STEP_SEGS
                if any(s in (e.get("segments") or {}) for e in train_entries)]
        add("| 配置 | " + " | ".join(segs) + " | 合计 |")
        add("|---|" + "---:|" * (len(segs) + 1))
        for e in train_entries:
            seg = e.get("segments") or {}
            total = (e.get("stats") or {}).get("mean")
            add("| %s | %s | %s |" % (
                e["id"],
                " | ".join(_fmt((seg.get(s) or {}).get("mean")) for s in segs),
                _fmt(total)))
        add("")
        add("> g_bwd = 生成器反向，d_step/g_disc = 判别器前向/反向，opt_g = AdamW 更新。")
        add("")
    infer_entries = [e for e in report["benchmarks"] if e["stage"] == "infer"]
    for e in infer_entries:
        rtf = e.get("realtime_factor")
        if rtf:
            add("推理实时率：5s 音频 → 中位 %.2fs，倍速 %.2f×（>1 表示比实时快）。"
                % (rtf["infer_s"], rtf["speedup_x"] or 0))
            add("")
    add("## 推理输出质量")
    add("")
    add("| repeat | wall s | pipeline s | 输出时长 s | peak | rms |")
    add("|---:|---:|---:|---:|---:|---:|")
    for e in infer_entries:
        for r in e["repeats"]:
            o = r.get("output") or {}
            add("| %d | %s | %s | %s | %s | %s |"
                % (r["repeat"], _fmt(r["wall_s"]), _fmt(r.get("reported_pipeline_s")),
                   _fmt(o.get("duration_s")), _fmt(o.get("peak"), 4), _fmt(o.get("rms"), 4)))
    add("")
    add("## 最慢环节排序（按各阶段主指标均值）")
    add("")
    ranked = sorted(
        [e for e in report["benchmarks"] if (e.get("stats") or {}).get("mean") is not None],
        key=lambda e: e["stats"]["mean"], reverse=True)
    add("| # | 阶段 | 配置 | 指标 | mean | 单位 |")
    add("|---:|---|---|---|---:|---|")
    for i, e in enumerate(ranked, 1):
        add("| %d | %s | %s | %s | %s | %s |"
            % (i, e["stage"], e["config"], e["metric"],
               _fmt(e["stats"]["mean"]), e["unit"]))
    add("")
    add("> 全链路单次总耗时（各阶段中位相加，含进程启动）：%s s"
        % _fmt(sum((e.get("stats") or {}).get("median") or 0 for e in ranked)))
    add("")
    failures = [e for e in report["benchmarks"] if e.get("status") != "ok"]
    add("## 失败 / 限制")
    add("")
    if failures:
        for e in failures:
            add("- %s（%s）：status=%s" % (e["id"], e["config"], e["status"]))
            for r in e.get("repeats", []):
                err = r.get("error_tail") or r.get("stdout_tail") or ""
                if err and (r.get("rc") not in (0, None) or r.get("timeout")):
                    first = [ln for ln in err.splitlines() if ln.strip()][-1:]
                    add("  - repeat %s rc=%s：%s" % (r.get("repeat"), r.get("rc"),
                                                    (first[0] if first else "")[:300]))
    else:
        add("- 无失败阶段。")
    for note in report.get("notes", []):
        add("- %s" % note)
    add("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="RVC-Vulkan 全链路跑分")
    ap.add_argument("--reps", type=int, default=2, help="每阶段重复次数（默认 2）")
    ap.add_argument("--train-reps", type=int, default=None,
                    help="训练配置重复次数（默认同 --reps）")
    ap.add_argument("--stages", default="preprocess,f0,hubert,train,infer,smoke")
    ap.add_argument("--subset", type=int, default=16,
                    help="preprocess 输入的文件数（从 workspaces/gan2/gan2/exp/0_gt_wavs 抽）")
    ap.add_argument("--train-steps", default="1,3,7")
    ap.add_argument("--train-batches", default="1,3")
    ap.add_argument("--timeout", type=int, default=3600, help="单条子进程超时（秒）")
    ap.add_argument("--report-dir", default=os.path.join(ROOT, "tools", "bench", "reports"))
    ap.add_argument("--work-root", default=None,
                    help="中间产物根目录（默认 _archive/<date>-cleanup/bench_products_<date>/bench_fullchain）")
    ap.add_argument("--lock", action="store_true",
                    help="使用 workspaces/.train_lock 与其它训练互斥（默认关：不碰 workspaces/）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--warmup", action="store_true",
                    help="每阶段先跑 1 次预热（不入统计，只留原始数据）")
    ap.add_argument("--regen-md", default="",
                    help="只从已有 JSON 重新生成 Markdown（不跑任何阶段）")
    args = ap.parse_args(argv)

    if args.regen_md:
        with open(args.regen_md, "r", encoding="utf-8") as fh:
            old = json.load(fh)
        write_markdown(old, os.path.splitext(args.regen_md)[0] + ".md")
        print("[bench] regenerated %s" % rel(os.path.splitext(args.regen_md)[0] + ".md"))
        return 0

    cfg = argparse.Namespace(
        reps=args.reps, train_reps=args.train_reps or args.reps,
        subset=args.subset, timeout=args.timeout, warmup=bool(args.warmup),
        train_steps=[int(x) for x in args.train_steps.split(",") if x.strip()],
        train_batches=[int(x) for x in args.train_batches.split(",") if x.strip()],
        stages=[s.strip() for s in args.stages.split(",") if s.strip()],
    )

    work = make_work_root(args.work_root)
    os.makedirs(work, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    run_id = os.path.basename(work) + (("_" + args.tag) if args.tag else "")

    print("[bench] ROOT=%s" % ROOT)
    print("[bench] work=%s" % rel(work))
    competing = competing_training()
    if competing:
        print("[bench] 注意：检测到其它训练/bench 进程 %d 个，数字可能被抢卡污染"
              % len(competing))

    machine = machine_info()
    subset_dir, subset_files = prepare_subset(work, cfg.subset)
    base_exp = os.path.join(work, "preprocess", "exp_r0")

    ctx = {"work": work, "cfg": cfg, "subset_dir": subset_dir,
           "subset_files": subset_files, "base_exp": base_exp}

    lock_path = os.path.join(ROOT, "workspaces", ".train_lock")
    lock_held = False
    if args.lock:
        sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
        from _bench_lock import acquire, release  # noqa: PLC0415
        lock_held = acquire(lock_path, timeout=1800)
        if not lock_held:
            print("[bench] 未拿到训练锁（可能有其它训练在跑）")

    benchmarks = []
    try:
        if "preprocess" in cfg.stages:
            print("[bench] == preprocess ==")
            benchmarks.append(stage_preprocess(cfg, ctx))
        if ("f0" in cfg.stages or "hubert" in cfg.stages) and not os.path.isdir(base_exp):
            raise SystemExit("缺少 preprocess 产物：%s（先跑 preprocess 阶段）" % base_exp)
        if "f0" in cfg.stages:
            print("[bench] == extract_f0 ==")
            benchmarks.append(stage_f0(cfg, ctx))
        if "hubert" in cfg.stages:
            print("[bench] == extract_hubert ==")
            benchmarks.append(stage_hubert(cfg, ctx))
        if "train" in cfg.stages:
            print("[bench] == train ==")
            benchmarks.extend(stage_train(cfg, ctx))
        if "infer" in cfg.stages:
            print("[bench] == infer ==")
            benchmarks.append(stage_infer(cfg, ctx))
        if "smoke" in cfg.stages:
            print("[bench] == smoke ==")
            benchmarks.extend(stage_smoke(cfg, ctx))
    finally:
        if lock_held:
            release(lock_path)

    notes = [
        "preprocess 输入为 workspaces/gan2/gan2/exp/0_gt_wavs 的前 %d 个切片"
        "（仓库内最接近原始音频的既有数据，只读复制到工作目录）。" % len(subset_files),
        "训练默认走 adaptive 自动模式（本机 16GB 显存 -> normal，注入图化门控）；"
        "实测 RVC_ADAPTIVE=0 + batch=3 会在 rvc_mem_upload 处 VkFailed。",
        "单步 smoke 只证明能跑通 + loss 对齐，含一次性建图/alloc，不得当稳态性能结论"
        "（AGENTS.md §2；K-76 要求 >=10 轮中位才有区分力）。",
        "推理模型用仓库现存可复现的 gan1_e50_s4100.pth；原始 gan7 模型已丢失"
        "（docs/19-验证基线与性能实测.md §1.2b）。",
        "所有中间产物在 %s，不进源码目录。" % rel(work),
        "本机环境在跑分期间不干净（其它训练/bench/API 进程共存，内存漂移），"
        "按 AGENTS.md §8 的脏环境协议：这些数字只作基线记录，不作判负依据；"
        "CV 偏高的阶段必须在干净窗口复测。",
    ]
    if competing:
        notes.append("本次运行期间检测到其它训练/bench 进程：%s"
                     % ", ".join("pid=%s(%sMB)" % (c["pid"], c["rss_mb"]) for c in competing))

    report = {
        "schema": SCHEMA,
        "generated_at": _now(),
        "run_id": run_id,
        "work_dir": rel(work),
        "repo": ROOT,
        "script": rel(os.path.abspath(__file__)),
        "config": {
            "reps": cfg.reps, "train_reps": cfg.train_reps, "subset": cfg.subset,
            "train_steps": cfg.train_steps, "train_batches": cfg.train_batches,
            "stages": cfg.stages, "timeout_s": cfg.timeout,
            "lock": bool(args.lock), "warmup": cfg.warmup,
        },
        "machine": machine,
        "subset_files": subset_files,
        "competing_processes": competing,
        "benchmarks": benchmarks,
        "notes": notes,
    }

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = "fullchain_%s%s" % (stamp, ("_" + args.tag) if args.tag else "")
    json_path = os.path.join(args.report_dir, base_name + ".json")
    md_path = os.path.join(args.report_dir, base_name + ".md")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    write_markdown(report, md_path)

    print("[bench] JSON %s" % rel(json_path))
    print("[bench] MD   %s" % rel(md_path))
    for e in benchmarks:
        st = e.get("stats") or {}
        print("[bench] %-18s %-4s mean=%s %s (n=%s)"
              % (e["id"], e["status"], _fmt(st.get("mean")), e["unit"], st.get("n", 0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
