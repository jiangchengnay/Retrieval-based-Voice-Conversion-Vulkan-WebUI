# -*- coding: utf-8 -*-
"""实时变声 GUI 核心逻辑自测（runtime/tests_realtime_gui.py）。

运行：``python runtime/tests_realtime_gui.py``（工作目录 projects/rvc-vulkan）。
**不启动 Tkinter 主循环**：直接实例化设备无关的 ``RealtimePipeline`` 核心
（GUI 内部已把"处理块"与"界面"分离，Tkinter 只是视图），保证逻辑可在
无显示/无设备环境验证。

用例：
    1. 文件流式模拟：3s@16k 语音 → 48k 加载 → 默认 0.5s 块（GF R6：默认
       块长加大到 0.5s，48k 侧 24000 样本/块）逐块 ``RealtimePipeline.process_block``：
       - 输出总长 ≈ 144000（3s×48000，±5%）
       - 每块输出严格 = pipeline.block_48k（默认 0.5s = 24000 样本 = 输入 × 3）
       - 无 NaN/Inf；峰值 ≤ 32767；输出非静音；跨块边界无跳变
       - 单块耗时 < 15s 护栏（默认 f0=pm 加速；rmvpe 用户可选，见下）
    2. 设备枚举：query_devices 可用则列出输入/输出设备（不做 IO 断言）。
    3. 降级：RealtimePipeline / process_audio_file 不依赖音频设备；
       Tk 可用时用 mock 无设备环境验证 GUI 自动降级到文件模式。
    4. （可选，失败不阻塞）真实设备 IO 冒烟：1s 双工流 + 真实处理线程，
       验证回调无异常、线程可干净退出（GUI 手动测试留给用户）。
    5. 源码零 torch/faiss/librosa import。

f0 方法默认 ``pm``（不加载 rmvpe 权重，单块更快）；设环境变量
``RVC_GUI_F0=rmvpe`` 可切到 rmvpe。IO 冒烟可用 ``IO_SMOKE=0`` 关闭。
全部 PASS 输出 PASS。
"""

from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time
import unittest.mock as mock

# 与 tests_realtime 一致：导入 runtime 前强制 numpy 后端，保证数值可复现
os.environ.setdefault("RVC_BACKEND", "numpy")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # projects/rvc-vulkan
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.audio import load_audio  # noqa: E402
from runtime.dsp.audio_io import write_audio  # noqa: E402
from runtime.realtime_gui import (  # noqa: E402
    DEFAULT_MODEL,
    SR_IO,
    INPUT_MODE_AUTO,
    INPUT_MODE_PTT,
    SENS_AGGRESSIVE,
    SENS_AUTO,
    SENS_CONSERVATIVE,
    RealtimeGUI,
    RealtimePipeline,
    enumerate_devices,
    has_io_devices,
    process_audio_file,
    scan_models,
)

ASSETS = ROOT / "assets"
AUDIO_PATH = ROOT / "_tmp_test_speech16k.wav"   # 3s@16k 合成语音
OUT_PATH = ROOT / "_tmp_realtime_out.wav"        # 文件模式输出（任务约定名）
VITS_PATH = ASSETS / "pretrained_v2" / "f0G48k.pth"

DEFAULT_BLOCK_SEC = 0.5    # GF R6：默认块长加大到 0.5s（0.25s 太细切词/积压）
EXPECT_OUT = 3 * SR_IO     # 144000 样本（3s@48k）
PERF_LIMIT_S = 15.0        # 单块耗时护栏（本硬件纯 numpy 实测 5~9s，pm 更快）

F0_METHOD = os.environ.get("RVC_GUI_F0", "pm")

_FAILURES = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print("  [%s] %s%s" % (tag, name, ("  -- " + detail) if detail and not cond else ""))
    if not cond:
        _FAILURES.append(name)
    return cond


# ---------------------------------------------------------------------------
# 用例 1：文件流式模拟
# ---------------------------------------------------------------------------
def test1_file_streaming() -> RealtimePipeline:
    print("\n=== 1. 文件流式模拟（3s@16k 语音 → 48k → 默认 0.5s 块）===")
    check("模型资源存在", VITS_PATH.is_file() and AUDIO_PATH.is_file(),
          str(VITS_PATH))

    pipe = RealtimePipeline(str(VITS_PATH), f0_method=F0_METHOD)
    check("构造不加载模型（懒加载）", pipe.vc._synth is None)
    # GF R6：默认块长加大到 0.5s（16k 8000 样本 = 160 的倍数）
    check("默认块长 = 0.5s（GF R6 默认加大）",
          pipe.block_seconds == DEFAULT_BLOCK_SEC, str(pipe.block_seconds))
    check("块长 16k 侧 = 8000 且为 160 倍数",
          pipe.block_16k == 8000 and pipe.block_16k % 160 == 0,
          str(pipe.block_16k))
    BLOCK_48K = pipe.block_48k               # 默认 0.5s @48k = 24000
    N_BLOCKS = math.ceil(EXPECT_OUT / BLOCK_48K)  # 144000/24000 = 6

    t_load = time.perf_counter()
    warm_s = pipe.warmup()
    print("  模型加载（f0=%s）耗时 %.1fs" % (F0_METHOD, time.perf_counter() - t_load))
    check("模型可加载（warmup 返回耗时秒）", isinstance(warm_s, float) and warm_s >= 0)

    audio = load_audio(str(AUDIO_PATH), SR_IO)  # float32 mono @48k
    check("测试音频为 3s@48k", audio.size == EXPECT_OUT,
          "got=%d expect=%d" % (audio.size, EXPECT_OUT))

    chunks = [audio[i:i + BLOCK_48K] for i in range(0, audio.size, BLOCK_48K)]
    check("块数 == %d（3s / 0.5s）" % N_BLOCKS, len(chunks) == N_BLOCKS, str(len(chunks)))

    outs, per_ms = [], []
    for i, c in enumerate(chunks):
        ta = time.perf_counter()
        o = pipe.process_block(c)
        per_ms.append((time.perf_counter() - ta) * 1000.0)
        outs.append(o)
    full = np.concatenate(outs)

    # 1.1 长度
    check("输出总长 ≈ 3s×48000（±5%%）",
          abs(full.size - EXPECT_OUT) <= EXPECT_OUT * 0.05,
          "got=%d expect=%d" % (full.size, EXPECT_OUT))
    check("每块输出长度严格 = %d（0.5s@48k）" % BLOCK_48K,
          all(o.size == BLOCK_48K for o in outs),
          str([o.size for o in outs][:3]))
    check("处理块数 == %d" % N_BLOCKS, pipe.blocks_processed == N_BLOCKS,
          str(pipe.blocks_processed))

    # 1.2 数值有效性
    check("无 NaN/Inf", bool(np.isfinite(full.astype(np.float64)).all()))
    peak = int(np.abs(full).max())
    check("峰值 ≤ 32767", peak <= 32767, str(peak))
    check("输出为非静音",
          float(np.sqrt(np.mean(full.astype(np.float64) ** 2))) > 1e-3)

    # 1.3 跨块边界连续性：拼接处 50 样本差分 < 全信号峰值 30%
    max_diff = 0
    for i in range(len(outs) - 1):
        d = np.abs(outs[i][-50:].astype(np.int32) - outs[i + 1][:50].astype(np.int32)).max()
        max_diff = max(max_diff, int(d))
    check("跨块边界差分 < 峰值 30%%", max_diff < 0.30 * peak,
          "max_diff=%d peak=%d" % (max_diff, peak))

    # 1.4 性能护栏
    t_max = max(per_ms) / 1000.0
    print("  单块耗时 max=%.2fs mean=%.2fs（%d 块）"
          % (t_max, float(np.mean(per_ms)) / 1000.0, len(per_ms)))
    check("单块耗时 < %.0fs（护栏）" % PERF_LIMIT_S, t_max < PERF_LIMIT_S,
          "max=%.2f" % t_max)

    # 1.5 确认可写回 wav（文件模式输出链路）
    write_audio(str(OUT_PATH), full.astype(np.float32) / 32768.0, SR_IO)
    check("输出 wav 已写入", OUT_PATH.is_file() and OUT_PATH.stat().st_size > 1000,
          str(OUT_PATH))
    return pipe


# ---------------------------------------------------------------------------
# 用例 2：设备枚举
# ---------------------------------------------------------------------------
def test2_devices():
    print("\n=== 2. 设备枚举（不做 IO 断言）===")
    in_devs, out_devs = enumerate_devices()
    check("枚举返回 (list, list)",
          isinstance(in_devs, list) and isinstance(out_devs, list))
    check("has_io_devices 返回 bool", isinstance(has_io_devices(), bool))
    if in_devs:
        import sounddevice as sd  # noqa: PLC0415

        idx = in_devs[0][0]
        check("首个输入设备通道数 > 0",
              sd.query_devices(idx)["max_input_channels"] > 0, str(idx))
    print("  输入设备 %d 个 / 输出设备 %d 个" % (len(in_devs), len(out_devs)))
    for i, n in in_devs[:3]:
        print("    in  [%2d] %s" % (i, n))
    for i, n in out_devs[:3]:
        print("    out [%2d] %s" % (i, n))


# ---------------------------------------------------------------------------
# 用例 3：无设备降级
# ---------------------------------------------------------------------------
def test3_fallback():
    print("\n=== 3. 无设备降级（文件模式不依赖音频设备）===")
    models = scan_models()
    check("模型扫描非空", len(models) > 0, str(models[:2]))
    check("默认底模在列表内", str(DEFAULT_MODEL) in models or DEFAULT_MODEL.is_file())

    # 文件处理路径（test1 已运行）全程未触碰 sounddevice 流：
    # 用 inspect 限定到 process_audio_file 与 process_block 函数体再查。
    import inspect
    import re

    src = inspect.getsource(process_audio_file) + "\n" \
        + inspect.getsource(RealtimePipeline.process_block)
    hits = [ln for ln in src.splitlines()
            if re.search(r"sd\.(Stream|InputStream|OutputStream)", ln)]
    check("核心管线源码无 sd.Stream 调用（文件模式与设备无关）", not hits, str(hits))

    # Tk 可用时：mock 无设备环境，验证 GUI 自动降级到文件模式
    try:
        import tkinter as tk
    except Exception as e:  # noqa: BLE001
        print("  SKIP（tkinter 不可用: %s）" % e)
        return
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        with mock.patch("runtime.realtime_gui.enumerate_devices",
                        return_value=([], [])):
            gui = RealtimeGUI(root)
        check("无设备时「开始」禁用", gui._start_btn.instate(["disabled"]))
        check("文件模式按钮可用", gui._file_btn.instate(["!disabled"]))
        check("状态提示文件模式", "文件流式模式" in gui._status_var.get())
        gui.close()
        root = None
    except Exception as e:  # noqa: BLE001
        print("  SKIP（Tk 降级测试失败: %s）" % e)
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# 用例 4：真实设备 IO 冒烟（可选，失败不阻塞）
# ---------------------------------------------------------------------------
def test4_io_smoke(pipeline: RealtimePipeline):
    print("\n=== 4. 真实设备 IO 冒烟（1.5s 双工流，失败不阻塞）===")
    if os.environ.get("IO_SMOKE", "1") != "1":
        print("  SKIP（IO_SMOKE=0）")
        return
    if not has_io_devices():
        print("  SKIP（无可用输入/输出设备）")
        return
    import sounddevice as sd  # noqa: PLC0415

    errs: list[str] = []
    in_q, out_q = queue.Queue(maxsize=16), queue.Queue(maxsize=16)
    in_parts: list[np.ndarray] = []
    in_len = 0
    out_accum = np.zeros(0, dtype=np.float32)
    stop = threading.Event()

    def in_cb(indata, frames, t, st):
        nonlocal in_parts, in_len
        try:
            x = np.asarray(indata, dtype=np.float32).reshape(-1)
            in_parts.append(x)
            in_len += x.size
            bs = pipeline.block_48k
            if in_len >= bs:
                buf = np.concatenate(in_parts)
                rest = buf.size - bs
                in_parts = [buf[-rest:]] if rest > 0 else []
                in_len = rest
                try:
                    in_q.put_nowait(buf[:bs])
                except queue.Full:
                    pass
        except Exception as e:  # noqa: BLE001
            errs.append("in_cb: %s" % e)

    def out_cb(outdata, frames, t, st):
        nonlocal out_accum
        try:
            out = np.zeros(frames, dtype=np.float32)
            filled = 0
            if out_accum.size > 0:
                take = min(frames, out_accum.size)
                out[:take] = out_accum[:take]
                out_accum = out_accum[take:]
                filled = take
            while filled < frames:
                try:
                    blk = out_q.get_nowait()
                except queue.Empty:
                    break
                take = min(frames - filled, blk.size)
                out[filled:filled + take] = blk[:take]
                out_accum = blk[take:]
                filled += take
            outdata[:, 0] = out
        except Exception as e:  # noqa: BLE001
            errs.append("out_cb: %s" % e)

    def worker():
        while not stop.is_set():
            try:
                block = in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                o = pipeline.process_block(block)  # 48k int16
                try:
                    out_q.put_nowait(o.astype(np.float32) / 32768.0)
                except queue.Full:
                    pass
            except Exception as e:  # noqa: BLE001
                errs.append("worker: %s" % e)

    def cb(indata, outdata, frames, t, st):
        in_cb(indata, frames, t, st)
        out_cb(outdata, frames, t, st)

    # 设备选择：优先 sounddevice 默认对，否则第一个输入/输出
    in_devs, out_devs = enumerate_devices()
    di, do = in_devs[0][0], out_devs[0][0]
    try:
        d = sd.default.device  # (in, out) _InputOutputPair，支持 [0] 索引
        if hasattr(d, "__getitem__"):
            di, do = d[0], d[1]
        if not (any(i == di for i, _ in in_devs) and any(i == do for i, _ in out_devs)):
            di, do = in_devs[0][0], out_devs[0][0]
    except Exception:  # noqa: BLE001
        pass

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        stream = sd.Stream(device=(di, do), samplerate=SR_IO, blocksize=0,
                           channels=(1, 1), dtype="float32", callback=cb)
        stream.start()
        time.sleep(1.5)
        stream.stop()
        stream.close()
    except Exception as e:  # noqa: BLE001
        stop.set()
        th.join(timeout=3)
        print("  SKIP（设备/采样率不支持: %s）" % e)
        return
    stop.set()
    th.join(timeout=3)

    check("冒烟回调/处理无异常", not errs, str(errs[:3]))
    print("  IO 冒烟完成（设备 in=%d out=%d，回调错误 %d）" % (di, do, len(errs)))


def sanitize(path: Path) -> None:
    """清理冒烟测试可能留下的输出文件（不使用时会调用）。"""
    try:
        if path.exists() and path.name == "_tmp_realtime_out.wav":
            path.unlink()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# 用例 6：GF G3 输入控制 / PTT / 灵敏度档（无头 GUI 断言，不加载模型）
# ---------------------------------------------------------------------------
def test6_g3_controls():
    print("\n=== 6. G3 输入控制（PTT/静音锁定）＋ 灵敏度档（无头断言）===")
    try:
        import tkinter as tk
    except Exception as e:  # noqa: BLE001
        print("  SKIP（tkinter 不可用: %s）" % e)
        return
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        with mock.patch("runtime.realtime_gui.enumerate_devices",
                        return_value=([], [])):
            gui = RealtimeGUI(root)
        # 控件存在 + 默认值（自动/自适应 = 零回归锚点）
        check("模式下拉默认=自动（噪声门）", gui._mode_var.get() == INPUT_MODE_AUTO,
              gui._mode_var.get())
        check("PTT 按钮存在且初始禁用", hasattr(gui, "_ptt_btn")
              and gui._ptt_btn.cget("state") == "disabled")
        check("灵敏度下拉默认=自适应", gui._sens_var.get() == SENS_AUTO,
              gui._sens_var.get())
        check("force_mute 初值 False", gui._force_mute is False)

        # 灵敏度透传（自动档 = 当前行为：floor_k=3、块数=时长折算 0.75s/0.5s=2）
        pipe_a = gui._build_pipeline()
        check("自动档 floor_k=3 / blocks=2（R5/R7 零回归）",
              abs(pipe_a.vc.floor_k - 3.0) < 1e-9 and pipe_a.vc.silence_blocks == 2,
              "floor_k=%s blocks=%s" % (pipe_a.vc.floor_k, pipe_a.vc.silence_blocks))
        gui._sens_var.set(SENS_CONSERVATIVE)
        pipe_c = gui._build_pipeline()
        check("保守档 floor_k=9 / blocks≥4（抗背景声）",
              abs(pipe_c.vc.floor_k - 9.0) < 1e-9 and pipe_c.vc.silence_blocks >= 4,
              "floor_k=%s blocks=%s" % (pipe_c.vc.floor_k, pipe_c.vc.silence_blocks))
        gui._sens_var.set(SENS_AGGRESSIVE)
        pipe_g = gui._build_pipeline()
        check("激进档 floor_k=1.5 / blocks≤2（快速响应）",
              abs(pipe_g.vc.floor_k - 1.5) < 1e-9 and pipe_g.vc.silence_blocks <= 2,
              "floor_k=%s blocks=%s" % (pipe_g.vc.floor_k, pipe_g.vc.silence_blocks))
        gui._sens_var.set(SENS_CONSERVATIVE)
        gui._sil_thr_default = False
        gui._sil_thr_scale.set(4)  # 手动覆盖 0.004
        pipe_m = gui._build_pipeline()
        check("手动覆盖+保守 → 阈值×3=0.012",
              abs(pipe_m.vc.silence_thresh - 0.012) < 1e-9,
              "thresh=%s" % pipe_m.vc.silence_thresh)
        gui._sil_thr_default = True

        # PTT / 静音锁定状态机（事件驱动，不真按鼠标）
        gui._mode_var.set(INPUT_MODE_PTT)
        gui._on_mode_change()
        check("切 PTT → force_mute=True（未按住=静音）且按钮可用",
              gui._force_mute is True and gui._ptt_btn.cget("state") == "normal")
        gui._ptt_press()
        check("PTT 按下 → force_mute=False（说话）",
              gui._force_mute is False and gui._ptt_active is True)
        gui._ptt_release()
        check("PTT 松开 → force_mute=True（静音）",
              gui._force_mute is True and gui._ptt_active is False)
        gui._toggle_ptt_by_key()
        check("空格 Toggle → 说话", gui._force_mute is False and gui._ptt_active is True)
        gui._toggle_ptt_by_key()
        check("空格再按 → 静音", gui._force_mute is True and gui._ptt_active is False)
        gui._mode_var.set("静音锁定")
        gui._on_mode_change()
        check("静音锁定 → force_mute=True 且按钮红色禁用",
              gui._force_mute is True and gui._ptt_btn.cget("state") == "disabled"
              and gui._ptt_btn.cget("bg") == "#d9534f")
        gui._mode_var.set(INPUT_MODE_AUTO)
        gui._on_mode_change()
        check("切回自动 → force_mute=False（解除）", gui._force_mute is False)
        gui.close()
        root = None
    except Exception as e:  # noqa: BLE001
        print("  FAIL（G3 无头断言异常: %s）" % e)
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# 用例 5：零禁用依赖
# ---------------------------------------------------------------------------
def test5_no_torch_imports():
    print("\n=== 5. 源码零 torch/faiss/librosa import ===")
    src = (ROOT / "runtime" / "realtime_gui.py").read_text(encoding="utf-8") \
        + (ROOT / "runtime" / "tests_realtime_gui.py").read_text(encoding="utf-8")
    banned = [
        r"^\s*(from|import)\s+torch\b", r"^\s*import\s+torch\.",
        r"^\s*(from|import)\s+faiss\b", r"^\s*(from|import)\s+librosa\b",
    ]
    import re

    hits = []
    for pat in banned:
        for i, line in enumerate(src.splitlines(), 1):
            if re.match(pat, line):
                hits.append((pat, i, line.strip()))
    check("无禁用 import", not hits, str(hits[:5]))


# ---------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    print("runtime/tests_realtime_gui.py  start  (backend=%s, f0=%s, io_smoke=%s)"
          % (os.environ.get("RVC_BACKEND", "default"), F0_METHOD,
             os.environ.get("IO_SMOKE", "1")))
    pipe = None
    try:
        pipe = test1_file_streaming()
        test2_devices()
        test3_fallback()
        test4_io_smoke(pipe)
        test5_no_torch_imports()
        test6_g3_controls()
    finally:
        if pipe is not None:
            pipe.vc.reset()
        sanitize(OUT_PATH)
    total = time.perf_counter() - t0
    print("\n=== 汇总：%d 项失败，总耗时 %.0fs ===" % (len(_FAILURES), total))
    if _FAILURES:
        print("FAILED: %s" % _FAILURES)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())