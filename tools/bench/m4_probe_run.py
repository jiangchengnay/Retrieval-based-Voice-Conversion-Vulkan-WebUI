# -*- coding: utf-8 -*-
"""M4 阶段 0 埋点 GPU 实测驱动（a26ah §3 测量协议落地）。

**本脚本由父代理在 GPU 空闲时执行**；不实际跑 GPU 时仅作阅读/校验。
范式：``_diag/mode4g_run.py`` 的 monkey-patch（不改源码，仅进程内包一层）。

用法（cwd=项目根，PYTHONPATH=.; 两个配置各跑一次）::

    # CFG_OFF（基线；现状）
    python tools/bench/m4_probe_run.py off
    # CFG_ON（预演 C1 上界参考；BWD_ASYNC=1 只覆盖 :1431 的 2 次/步）
    python tools/bench/m4_probe_run.py on

产物：
    stdout  [WALL] <step> <sec> <probe-snapshot>  每步一行
    stdout  [M4-T1]/[M4-T3]/[M4] 判定…            收尾汇总 + 三选一
    文件    _diag/m4_probe_<cfg>.json             全部数据表（table1-5 + 判定）

硬门禁（a26ah §3.5/R4/R5，执行前逐条确认）：
    1. O2 未启动、未合并（``_last_async`` 单句柄冲突）。
    2. **不得与 M1 捕获（RVC_TRAIN_CAPTURE=1）同批**——wall 基线会污染。
    3. 不得为读 batch_ops.len 改引擎/加 FFI（本脚本也不做）。
    4. GPU 空闲、无其它训练进程。
"""
import json
import os
import statistics
import sys
import time

# 本文件在 tools/bench/ 下 → 向上三级才是项目根。
# 原写两级得到 tools/，导致 PID_FILE 落到 tools/_diag/ 而报 FileNotFoundError。
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# env 固定表（a26ah §3.2）：两配置**只差** RVC_TRAIN_BWD_ASYNC
#
# 口径声明（2026-11-07 补）：本探针固定 GRAPH_DEC=0、不设 GRAPH_ENC，
# 测的是「判别器反向 + dec 非图化」路径下 g_bwd 的耗时构成。
# 因此 _diag/m4_probe_analysis_v2.md 的分布（g_bwd 约 46.9%）**不包含**
# enc_p 反向图，也不能用来推断 enc_p 反向接线后的收益。
# 若要测 enc_p 反向，另跑 tools/bench/bench_final.py +encbwd，别改本脚本口径。
# ---------------------------------------------------------------------------
CFG = (sys.argv[1] if len(sys.argv) > 1 else "off").strip().lower()
if CFG not in ("off", "on"):
    print(f"[m4] 用法: python tools/bench/m4_probe_run.py [off|on]，收到 {CFG!r}",
          flush=True)
    raise SystemExit(2)

STEPS = int(os.environ.get("RVC_M4_STEPS", "12"))   # 12 步；丢前 2 步预热
EXP = os.environ.get(
    "RVC_M4_EXP",
    os.path.join(ROOT, "workspaces", "_mode4g_verify", "exp"))
OUT = os.path.join(ROOT, "_diag", f"out_m4_probe_{CFG}")

os.environ["RVC_CORE_DLL"] = os.environ.get(
    "RVC_CORE_DLL",
    os.path.join(ROOT, "engine", "zig-out", "bin", "rvc_core.dll"))
os.environ["RVC_TRAIN_IN_POOL"] = "0"
os.environ["RVC_OUT_NO_POOL"] = "1"
os.environ["RVC_TRAIN_GRAPH"] = "1"
os.environ["RVC_TRAIN_GRAPH_BWD"] = "1"      # ★ 必须 1：否则 P 链真录进 chain br
os.environ["RVC_TRAIN_GRAPH_ENCQ"] = "1"
os.environ["RVC_TRAIN_GRAPH_FLOW"] = "1"
os.environ["RVC_TRAIN_GRAPH_DEC"] = "0"
os.environ["RVC_TRAIN_STEP_PROFILE"] = "1"   # 复用既有 _PROF（表 5）
os.environ["RVC_TRAIN_GRAPH_ASYNC"] = "1"    # ★ 必须 1：否则测的是 L204 不是 C1 的 L241
os.environ["RVC_TRAIN_BWD_ASYNC"] = "1" if CFG == "on" else "0"
os.environ["RVC_TRAIN_BATCH_SIZE"] = os.environ.get("RVC_TRAIN_BATCH_SIZE", "1")
# ---- 本任务新增：埋点总开关 + 落盘（两配置唯一的埋点相关差异）----
os.environ["RVC_TRAIN_M4_PROBE"] = "1"
os.environ["RVC_TRAIN_M4_PROBE_FILE"] = os.path.join(
    ROOT, "_diag", f"m4_probe_{CFG}.json")

PID_FILE = os.path.join(ROOT, "_diag", ".m4_probe_pid")
with open(PID_FILE, "w", encoding="utf-8") as f:
    f.write(str(os.getpid()))
print(f"[m4] cfg={CFG} pid={os.getpid()} steps={STEPS} exp={EXP}", flush=True)
print(f"[m4] BWD_ASYNC={os.environ['RVC_TRAIN_BWD_ASYNC']} "
      f"GRAPH_ASYNC={os.environ['RVC_TRAIN_GRAPH_ASYNC']} "
      f"GRAPH_BWD={os.environ['RVC_TRAIN_GRAPH_BWD']}", flush=True)


def main():
    import numpy as np  # noqa: PLC0415
    np.random.seed(0)
    import random as _pyrand  # noqa: PLC0415
    _pyrand.seed(0)

    from runtime.train.train import SamplingConfig, train_main
    from runtime.models.vits_train import _release_graph_runner
    from runtime import m4_probe as P  # noqa: PLC0415

    if not os.path.isdir(EXP):
        print(f"[m4] exp 目录不存在: {EXP}", flush=True)
        return 2

    # 与 M1 捕获互斥硬门禁（R5）
    if os.environ.get("RVC_TRAIN_CAPTURE") == "1":
        print("[m4] 拒绝执行：RVC_TRAIN_CAPTURE=1 会污染 wall 基线（a26ah R5）",
              flush=True)
        return 3

    import runtime.train.train as TT  # noqa: PLC0415
    _orig = TT.train_step
    _c = {"n": 0}

    def _timed(*a, **k):
        _c["n"] += 1
        t0 = time.perf_counter()
        res = _orig(*a, **k)
        wall = time.perf_counter() - t0
        res["_step"] = _c["n"]
        prof = P._S.pop("_last_prof", {})      # train.py 步末挂上的 _PROF 段
        P.step_snapshot(_c["n"], wall, res.get("loss_total"), prof)
        snap = P.snapshot()
        A = snap["A"]
        print(f"[WALL] {_c['n']} {wall:.3f} calls={A['a_calls']} "
              f"early={A['a_early']}({A['early_pct']:.1f}%) "
              f"real={A['a_released']} syncC={snap['C']['sync_n']} "
              f"asyncC={snap['C']['async_n']}", flush=True)
        return res

    TT.train_step = _timed

    os.makedirs(OUT, exist_ok=True)
    t_start = time.perf_counter()
    res = train_main(
        EXP, steps=STEPS,
        g_ckpt=os.path.join(ROOT, "assets", "pretrained_v2", "f0G48k.pth"),
        d_ckpt=os.path.join(ROOT, "assets", "pretrained_v2", "f0D48k.pth"),
        config=SamplingConfig(),
        log_interval=1, save_every=STEPS + 1, out_dir=OUT, seed=0, train_d=True)
    _release_graph_runner()
    total = time.perf_counter() - t_start

    data = P.summarize()
    # ---- 表 4：丢前 2 步预热，取中位 ----
    walls = data["table4_D"]["walls"]
    warm = walls[2:] or walls
    med = statistics.median(warm) if warm else 0.0
    data["table4_D"]["warm_median"] = med
    data["table4_D"]["total_s"] = total
    data["table4_D"]["cfg"] = CFG

    # ---- 与对侧配置交叉校验（loss_total 逐位相等；缺文件则标记）----
    other = os.path.join(ROOT, "_diag",
                         f"m4_probe_{'on' if CFG == 'off' else 'off'}.json")
    pair = {"peer": other, "exists": os.path.isfile(other), "equal": None,
            "delta_wall_median": None, "peer_median": None}
    if pair["exists"]:
        try:
            with open(other, encoding="utf-8") as f:
                o = json.load(f)
            mine = [round(x, 12) for x in data["table4_D"]["loss_total"]]
            theirs = [round(x, 12) for x in o["table4_D"]["loss_total"]]
            pair["equal"] = mine == theirs
            pair["peer_median"] = o["table4_D"].get("warm_median")
            if pair["peer_median"] is not None:
                pair["delta_wall_median"] = med - float(pair["peer_median"])
        except Exception as exc:  # noqa: BLE001
            pair["error"] = str(exc)
    data["table4_D"]["pair"] = pair

    with open(os.environ["RVC_TRAIN_M4_PROBE_FILE"], "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    A = data["table1_A"]
    print(f"[m4] cfg={CFG} 总耗时 {total:.2f}s 预热后中位 {med:.3f}s/步", flush=True)
    print(f"[M4-T1] calls={A['a_calls']} dirty={A['a_dirty']} early={A['a_early']} "
          f"({A['early_pct']:.1f}%) 真提交={A['a_released']} "
          f"no_br={A['a_no_br']} 每步真提交={A['a_released']/max(1,STEPS-2):.1f}",
          flush=True)
    print(f"[M4-T1b] 按阶段 {A['by_phase']}", flush=True)
    t2 = data["table2_B"]
    print(f"[M4-T2] commit调用={t2['calls']} b0重复={t2['b0_committed']} "
          f"空队列={t2['upq_empty']}({t2['upq_empty_pct']:.1f}%) "
          f"分段和={t2['seg_sum']}", flush=True)
    print(f"[M4-T3] {data['table3_C']['seg_sum']}", flush=True)
    print(f"[M4] 不变式 {'OK' if data['invariant']['ok'] else 'BAD'}: "
          f"{data['invariant']['detail']}", flush=True)
    if pair["exists"]:
        print(f"[M4-T4] 对侧 {os.path.basename(other)} 预热中位 "
              f"{pair['peer_median']} | Δwall={pair['delta_wall_median']} "
              f"| loss_total 逐位相等={pair['equal']}", flush=True)
        if pair["equal"] is False:
            print("[M4] ⚠️ loss_total 不等 ⇒ 埋点引入副作用，结果作废（a26ah §2 埋点 D）",
                  flush=True)
    print(f"[M4] 判定 {data['verdict']['code']}: {data['verdict']['text']}", flush=True)
    print(f"[m4] 数据已写入 {os.environ['RVC_TRAIN_M4_PROBE_FILE']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
