# -*- coding: utf-8 -*-
"""实时变声 GUI / 设备适配层（对齐 docs/参考/06-实时流式推理规格.md §9）。

包含两层：

* ``RealtimePipeline``——设备采样率适配层（规格 §3.6 / M8：sr_type 二选一）：
    设备流（麦克风/扬声器）采样率与模型输出采样率不同，且输入必须 16k。
    路径 A（``sr_type="sr_device"``，``process_block``）：设备采样率块 →
    sinc 重采样到 16k → ``RealtimeVC``（模型采样率 int16 输出）→ sinc
    重采样回设备采样率（抗混叠，M7 禁 np.interp）。
    路径 B（``sr_type="sr_model"``，``process_block_native``）：模型采样率
    块（文件/离线路径）→ 重采样到 16k → ``RealtimeVC`` → 模型采样率
    int16 直接返回（输出长度 = 输入长度，1s↔1s）。
* ``run_gui()``——tkinter 控制面板 + sounddevice 实时流（可选依赖）：
    支持 PTT（force_mute）、静音门阈值实时调节、模型选择；sounddevice
    缺失时退化为文件回放模式（--file 输入 wav → 输出 wav）。

用法::

    vc = RealtimeVC("assets/weights/gan1_e50_s4100.pth")
    pipe = RealtimePipeline(vc, device_sr=44100, sr_type="sr_device")
    while True:
        mic = mic_stream.read(44100)          # 1s 设备块
        spk = pipe.process_block(mic)         # 44100 int16 输出
        spk_stream.write(spk)
"""

from __future__ import annotations

import argparse
import queue
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from runtime.dsp.resample import resample
from runtime.realtime import RealtimeVC

_SR_16K = 16000


class RealtimePipeline:
    """设备采样率适配层：把 RealtimeVC 挂到任意采样率的实时流/文件链。

    参数:
        vc: RealtimeVC 实例（16k 输入、模型采样率 int16 输出）。
        device_sr: 设备（麦克风/扬声器/文件）采样率，默认 44100。
        sr_type: "sr_device"——输入输出均为设备采样率（实时设备路径）；
            "sr_model"——输入输出均为模型采样率（文件/离线路径）。
        block_samples: 每次 process_block 期望的块长（样本），仅用于
            文档/流式助手；None 表示不约束。

    长度契约：输入恰好 1s（device_sr 样本）的块时，输出严格也是 1s
    （device_sr 样本）——路径 A 与 B 均成立；非 1s 块由内部缓冲凑整，
    输出可能推迟（vc 内部按 block 输出）。
    """

    def __init__(
        self,
        vc: RealtimeVC,
        device_sr: int = 44100,
        sr_type: str = "sr_device",
        block_samples: Optional[int] = None,
    ):
        if sr_type not in ("sr_device", "sr_model"):
            raise ValueError(
                f"sr_type 仅支持 sr_device/sr_model，实际 {sr_type!r}"
            )
        self.vc = vc
        self.device_sr = int(device_sr)
        self.sr_type = sr_type
        self.block_samples = block_samples
        if self.device_sr <= 0:
            raise ValueError("device_sr 必须为正")

    # -- 只读属性 ---------------------------------------------------------
    @property
    def out_sr(self) -> int:
        """本管道对外输出采样率（设备路径=设备 sr；模型路径=模型 sr）。"""
        if self.sr_type == "sr_device":
            return self.device_sr
        return int(self.vc.out_sr)

    @property
    def out_dtype(self) -> np.dtype:
        return np.dtype(np.int16)

    # -- 核心路径 ---------------------------------------------------------
    def process_block(self, x: np.ndarray) -> np.ndarray:
        """路径 A（sr_device）：设备采样率块 → 设备采样率 int16 输出。

        内部：sinc 重采样设备 sr→16k → vc（模型 sr int16）→ sinc
        重采样模型 sr→设备 sr（抗混叠，M7）。
        """
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return np.zeros(0, dtype=np.int16)
        self.vc.ensure_loaded()
        x16 = resample(x, self.device_sr, _SR_16K, method="sinc")
        y_model = self.vc.process_chunk(x16)             # 模型 sr int16
        if self.device_sr == int(self.vc.out_sr):
            return y_model
        yf = y_model.astype(np.float32) / 32768.0
        y_dev = resample(yf, int(self.vc.out_sr), self.device_sr, method="sinc")
        return (np.clip(y_dev, -1.0, 1.0) * 32767.0).astype(np.int16)

    def process_block_native(self, x: np.ndarray) -> np.ndarray:
        """路径 B（sr_model）：模型采样率块 → 模型采样率 int16 输出。

        内部：sinc 重采样模型 sr→16k → vc（模型 sr int16）→ 直接返回。
        输入 1s（model_sr 样本）→ 输出严格 1s（model_sr 样本）。
        """
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return np.zeros(0, dtype=np.int16)
        self.vc.ensure_loaded()
        x16 = resample(x, int(self.vc.out_sr), _SR_16K, method="sinc")
        return self.vc.process_chunk(x16)

    # -- 文件回放助手 -----------------------------------------------------
    def process_file(
        self,
        in_path: str | Path,
        out_path: Optional[str | Path] = None,
        chunk_seconds: float = 1.0,
    ) -> np.ndarray:
        """把 wav 文件按块流过本管道，返回拼接 int16 输出（可选写盘）。

        输入 wav 采样率须与 ``device_sr``（sr_device）或模型 sr
        （sr_model）一致；不一致时按对应目标 sinc 重采样。
        """
        import wave  # noqa: PLC0415

        in_path = Path(in_path)
        with wave.open(str(in_path), "rb") as w:
            n_ch, sw, sr_in, n_frames, _, _ = w.getparams()
            raw = w.readframes(n_frames)
        if sw == 2:
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        else:
            raise ValueError("仅支持 16-bit PCM wav 输入")
        if n_ch > 1:
            x = x.reshape(-1, n_ch).mean(axis=1)
        target_sr = self.device_sr if self.sr_type == "sr_device" \
            else int(self.vc.out_sr)
        if sr_in != target_sr:
            x = resample(x, sr_in, target_sr, method="sinc")
        blk = int(round(chunk_seconds * target_sr))
        outs = []
        for i in range(0, x.size, blk):
            seg = x[i:i + blk]
            o = (
                self.process_block(seg)
                if self.sr_type == "sr_device"
                else self.process_block_native(seg)
            )
            outs.append(o)
        y = np.concatenate(outs) if outs else np.zeros(0, dtype=np.int16)
        if out_path is not None:
            self._write_wav16(Path(out_path), y, self.out_sr)
        return y

    @staticmethod
    def _write_wav16(path: Path, x: np.ndarray, sr: int) -> None:
        import wave  # noqa: PLC0415

        x = np.asarray(x, dtype=np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(x.tobytes())

    # -- 实时设备流（sounddevice 可选） -----------------------------------
    def run_audio_stream(
        self,
        device: Optional[int] = None,
        blocksize: Optional[int] = None,
    ) -> None:
        """sounddevice 实时流：设备采样率输入 → 变声 → 设备采样率输出。

        需安装 sounddevice（可选依赖）；缺省 blocksize = device_sr
        （1s 块，与 vc.block 对齐保证每块都有输出）。
        """
        try:
            import sounddevice as sd  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover - 环境依赖
            raise RuntimeError(
                "实时设备流需要 sounddevice（pip install sounddevice）"
            ) from e
        sr = self.device_sr
        bs = blocksize or sr
        self.vc.ensure_loaded()
        q = queue.Queue(maxsize=8)

        def _cb(indata, frames, t, status):  # noqa: ARG001
            q.put(np.asarray(indata[:, 0], dtype=np.float32).copy())

        def _ocb(outdata, frames, t, status):  # noqa: ARG001
            try:
                x = q.get_nowait()
                y = self.process_block(x)
                n = min(frames, y.size)
                out = np.zeros(frames, dtype=np.int16)
                out[:n] = y[:n]
                outdata[:, 0] = out
            except queue.Empty:
                outdata[:, 0] = 0

        print(
            "实时流：in/out=%d Hz，块=%d 样本（%.2fs），sr_type=%s，"
            "模型 sr=%d" % (sr, bs, bs / sr, self.sr_type, self.vc.out_sr)
        )
        with sd.InputStream(
            samplerate=sr, blocksize=bs, channels=1, callback=_cb, device=device
        ), sd.OutputStream(
            samplerate=sr, blocksize=bs, channels=1, callback=_ocb, device=device
        ):
            print("运行中……Ctrl+C 停止")
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                pass


# ---------------------------------------------------------------------------
# GUI（tkinter 控制面板；sounddevice 缺失时自动退化文件模式）
# ---------------------------------------------------------------------------

def run_gui() -> None:
    """tkinter 实时变声面板（规格 §9 交付物之一）。

    控件：模型路径、设备采样率、sr_type、静音阈值（自适应/固定）、
    块长、PTT 开关（force_mute 冻结）、开始/停止。依赖 sounddevice 提供
    实时流；不可用时提示使用文件模式。
    """
    import tkinter as tk  # noqa: PLC0415
    from tkinter import filedialog, messagebox  # noqa: PLC0415

    try:
        import sounddevice as sd  # noqa: PLC0415, F401

        _HAS_SD = True
    except ImportError:
        _HAS_SD = False

    root = tk.Tk()
    root.title("RVC 实时变声（RealtimeVC v2）")

    tk.Label(root, text="模型 .pth").grid(row=0, column=0, sticky="w")
    v_model = tk.StringVar(value=str(
        Path(__file__).resolve().parents[1] / "assets" / "weights"
        / "gan1_e50_s4100.pth"
    ))
    e_model = tk.Entry(root, textvariable=v_model, width=56)
    e_model.grid(row=0, column=1, columnspan=2, sticky="we")

    def _browse():
        p = filedialog.askopenfilename(
            filetypes=[("RVC 权重", "*.pth"), ("所有文件", "*.*")]
        )
        if p:
            v_model.set(p)

    tk.Button(root, text="…", command=_browse).grid(row=0, column=3)

    tk.Label(root, text="设备采样率").grid(row=1, column=0, sticky="w")
    v_sr = tk.StringVar(value="44100")
    tk.Entry(root, textvariable=v_sr, width=10).grid(row=1, column=1, sticky="w")

    tk.Label(root, text="sr_type").grid(row=1, column=2, sticky="w")
    v_type = tk.StringVar(value="sr_device")
    tk.OptionMenu(root, v_type, "sr_device", "sr_model").grid(row=1, column=3)

    tk.Label(root, text="静音阈值").grid(row=2, column=0, sticky="w")
    v_thr = tk.StringVar(value="auto")  # auto=自适应 | 数字=固定
    tk.Entry(root, textvariable=v_thr, width=10).grid(row=2, column=1, sticky="w")

    tk.Label(root, text="块长(s)").grid(row=2, column=2, sticky="w")
    v_block = tk.StringVar(value="1.0")
    tk.Entry(root, textvariable=v_block, width=10).grid(row=2, column=3, sticky="w")

    v_ptt = tk.BooleanVar(value=False)
    tk.Checkbutton(root, text="PTT（按住 Ctrl 静音）", variable=v_ptt) \
        .grid(row=3, column=0, columnspan=2, sticky="w")
    status = tk.Label(root, text="就绪（sounddevice %s）"
                      % ("可用" if _HAS_SD else "不可用→文件模式"), fg="green")
    status.grid(row=4, column=0, columnspan=4, sticky="w")

    stream_ctl: dict = {"running": False}

    def _start():
        if stream_ctl["running"]:
            return
        model = v_model.get().strip()
        try:
            sr = int(v_sr.get())
            block_s = float(v_block.get())
        except ValueError:
            messagebox.showerror("参数错误", "采样率/块长须为数字")
            return
        thr = v_thr.get().strip()
        try:
            vc = RealtimeVC(
                model_path=model,
                block_seconds=block_s,
                silence_thresh=None if thr.lower() in ("auto", "") else float(thr),
                force_mute=False,
            )
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("加载失败", "%s: %s" % (type(e).__name__, e))
            return
        pipe = RealtimePipeline(vc, device_sr=sr, sr_type=v_type.get())
        vc.force_mute = False

        def _loop():
            try:
                pipe.run_audio_stream()
            except Exception as e:  # noqa: BLE001
                root.after(0, lambda: messagebox.showerror(
                    "流错误", "%s: %s" % (type(e).__name__, e)))
            finally:
                stream_ctl["running"] = False
                root.after(0, lambda: status.config(text="已停止"))

        def _ptt_press(_=None):
            vc.force_mute = True

        def _ptt_release(_=None):
            vc.force_mute = False

        root.bind("<Control_L>", _ptt_press)
        root.bind("<KeyRelease-Control_L>", _ptt_release)
        stream_ctl["running"] = True
        status.config(text="运行中（Ctrl+C 停止）")
        threading.Thread(target=_loop, daemon=True).start()

    def _stop():
        stream_ctl["running"] = False

    tk.Button(root, text="开始", command=_start).grid(row=5, column=0)
    tk.Button(root, text="停止", command=_stop).grid(row=5, column=1)
    tk.Button(root, text="退出", command=root.destroy).grid(row=5, column=2)
    root.mainloop()


def _main(argv: Optional[list[str]] = None) -> int:
    """CLI：--gui 起面板；--file in.wav [out.wav] 文件回放。"""
    import sys  # noqa: PLC0415

    ap = argparse.ArgumentParser(description="RVC 实时变声（v2）")
    ap.add_argument("--gui", action="store_true", help="启动 tkinter 面板")
    ap.add_argument("--file", nargs=2, metavar=("IN", "OUT"),
                    help="文件回放：输入 wav → 输出 wav")
    ap.add_argument("--model", default=None, help="模型 .pth（默认 gan1 40k）")
    ap.add_argument("--device-sr", type=int, default=44100)
    ap.add_argument("--sr-type", default="sr_device",
                    choices=("sr_device", "sr_model"))
    ap.add_argument("--block-s", type=float, default=1.0)
    ap.add_argument("--stream", action="store_true", help="sounddevice 实时流")
    args = ap.parse_args(argv)

    if args.gui:
        run_gui()
        return 0
    if args.stream:
        vc = RealtimeVC(
            model_path=args.model, block_seconds=args.block_s
        )
        pipe = RealtimePipeline(vc, device_sr=args.device_sr,
                                sr_type=args.sr_type)
        pipe.run_audio_stream()
        return 0
    if args.file:
        vc = RealtimeVC(model_path=args.model, block_seconds=args.block_s)
        pipe = RealtimePipeline(vc, device_sr=args.device_sr,
                                sr_type=args.sr_type)
        y = pipe.process_file(args.file[0], args.file[1])
        print("输出: %s（%d 样本 @%d Hz）"
              % (args.file[1], y.size, pipe.out_sr))
        return 0
    # 无模式参数（bat 双击 `python -m runtime.realtime_gui`）→ 默认启动 GUI 面板
    run_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
