# -*- coding: utf-8 -*-
"""RVC 实时变声 GUI（Tkinter + sounddevice）——零 torch/faiss/librosa 依赖。

驱动 ``runtime/realtime.RealtimeVC``（纯 numpy 流式引擎，功能已全部验证），
本模块只负责：界面（Tkinter 视图）、音频设备（sounddevice 回调）、线程编排。
所有 DSP 都复用 ``runtime.dsp``（resample / audio_io），不触碰 torch。

线程模型
--------
1. 主线程（Tkinter）：只做界面与状态刷新。250ms 定时器（``after``）轮询
   共享统计并更新状态标签；不参与任何音频/推理。
2. sounddevice 回调线程：输入回调把 48k 块拼接入输入队列（``put_nowait``，
   满则丢弃该块——实时优先）；输出回调从输出队列取块写出（队列空写静音）。
   **回调内绝不阻塞、绝不调用 RealtimeVC**。
3. 处理线程：从输入队列取 48k 块 → 线性降采样到 16k → ``RealtimeVC.
   process_chunk``（48k int16）→ 转 float32 → 放输出队列（满则丢弃）。
   RealtimeVC 单实例只在这一个线程被调用，无并发。

采样率策略
----------
- sounddevice 直接打开 48000 Hz 双工流（48k 为设备广泛支持的标准采样率；
  若设备不支持 48k，打开流会抛 ``PortAudioError``，界面提示换设备）。
- RealtimeVC 的输入要求 16k f32，故在处理线程内做 48k→16k 线性降采样
  （``runtime.dsp.resample`` method='linear'；块级 3:1 为精确整数比，无舍入
  漂移）。
- **模型采样率自适应**：RealtimeVC 支持任意采样率的 RVC 模型（48k/40k/32k
  等；输出采样率 = 模型 ``cfg.sr``，每帧样本数 = ``cfg.upp``）。设备侧统一
  48k：``RealtimePipeline.process_block`` 以模型采样率合成后线性重采样回
  48k 输出（48k 模型为恒等跳过）。重采样为**跨块连续比例网格**（GF D3：
  消除逐块端点对齐重采样造成的块边界高频相位重置/毛刺，见 process_block
  注释），与文件模式"模型域整段拼接后重采样"语义一致；文件模式按模型
  采样率写 wav（``pipeline.out_sr``）。
- 块长默认 0.5s（GUI 下拉 0.25/0.5/0.75/1.0s，GF R6：0.25s 块太细切词、
  单块耗时超块长预算致队列积压，默认加大到 0.5s）：48k 侧 24000 样本/块，
  16k 侧 8000 样本/块（160 的倍数，输出长度严格 = 输入 × 3 = 24000 样本，
  跨块无长度漂移；16k 样本数须为 160 倍数，0.25/0.5/0.75/1.0s 分别
  4000/8000/12000/16000 均满足，校验见 RealtimeVC.__init__）。

文件流式模式（无设备自动降级）
------------------------------
若本机无可用输入/输出设备（或 sounddevice 未安装），设备模式禁用，
界面显示"文件流式模式"按钮：选 wav → 按管线块长（默认 0.5s）分块
逐块处理 → 保存输出 wav（默认 ``_tmp_realtime_out.wav``，**模型采样率**
PCM16），并显示单块/总体耗时统计。该模式不依赖任何音频设备，可在
CI/无设备环境验证 GUI 逻辑。

主要类
------
- ``RealtimePipeline``：设备无关的 48k 块处理核心（GUI 与测试共用；
  把"处理块"与"界面"分离，测试不启动 Tkinter 主循环即覆盖核心逻辑）。
- ``RealtimeGUI``：Tkinter 视图 + 线程编排（仅界面）。
- ``process_audio_file``：文件流式模式整文件处理（独立可测）。

注意
----
- ``RealtimeVC.f0_method`` 支持 ``rmvpe`` / ``pm`` / ``fcpe``（fcpe 需权重
  ``assets/fcpe/fcpe_c_v001.pt``）；说话人 ID 在 vits 引擎内硬编码为
  0（单说话人模型），界面提供控件仅为向前兼容占位。
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from runtime.audio import load_audio
from runtime.dsp.audio_io import write_audio
from runtime.dsp.resample import resample
from runtime.realtime import RealtimeVC

try:  # pragma: no cover - 取决于运行环境
    import sounddevice as _sd

    _HAS_SD = True
except ImportError:  # pragma: no cover
    _sd = None  # type: ignore[assignment]
    _HAS_SD = False

__all__ = [
    "RealtimePipeline",
    "process_audio_file",
    "RealtimeGUI",
    "scan_models",
    "enumerate_devices",
    "has_io_devices",
    "ModelLoadError",
    "friendly_model_error",
    "_probe_synth_like",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # projects/rvc-vulkan

MODEL_DIRS = (
    PROJECT_ROOT / "assets" / "pretrained_v2",
    PROJECT_ROOT / "assets" / "weights",
)
DEFAULT_MODEL = PROJECT_ROOT / "assets" / "pretrained_v2" / "f0G48k.pth"

SR_IO = 48000     # 设备/GUI 侧采样率（输入也按 48k 采集，内部降采样）
SR_VC = 16000     # RealtimeVC 输入采样率
SR_OUT = 48000    # 设备/播放侧采样率（模型采样率自适应，见 RealtimePipeline）
# 块长（处理块时长，秒）：GF R6 修复用户实测"0.25s 块太细 → 词被横腰切断有
# 卡动感；单块处理 ~367ms > 块长 250ms → 队列积压"。默认加大到 0.5s（单块
# 处理预算翻倍 → 不积压），GUI 提供 0.25/0.5/0.75/1.0s 下拉。16k 侧样本数
# 必须为 160 的倍数（RealtimeVC 构造校验：0.25=4000 / 0.5=8000 / 0.75=12000 /
# 1.0=16000 均满足）。控件在下次「开始」/「文件流式模式」构建管线时生效。
BLOCK_SECONDS = 0.5      # 默认块长（秒）
BLOCK_CHOICES = (0.25, 0.5, 0.75, 1.0)   # GUI 块长下拉可选值（默认 BLOCK_SECONDS）
QUEUE_MAX = 8     # 输入/输出队列容量（块）

F0_METHODS = ("rmvpe", "pm", "fcpe")  # RealtimeVC 支持的 f0 方法（fcpe 需权重 assets/fcpe/fcpe_c_v001.pt）

# 静音门（R3/R4）GUI 可调参数：静音阈值（RMS 能量门）与静音判定时长
# （连续低能量块数 = 时长秒 / 当前块长，见 _build_pipeline 折算）。默认与
# 引擎内置默认一致（0.004 / 3 块；块长 0.25s 时 = 0.75s，0.5s 时 = 1.5s）。
SIL_THRESH_DEFAULT = 0.004   # RMS，≈ -48 dBFS（引擎默认，R3/R4 数据依据）
SIL_THRESH_MIN = 0.001       # 滑块最小值，≈ -60 dBFS
SIL_THRESH_MAX = 0.020       # 滑块最大值，≈ -34 dBFS
SIL_THRESH_STEPS = 20        # 滑块刻度 1..20（RMS 值 = 刻度 × 0.001）
SIL_DUR_CHOICES = (          # 显示名 -> 时长秒（块数按当前块长折算）
    ("0.5s", 0.5),
    ("0.75s", 0.75),
    ("1.0s", 1.0),
    ("1.5s", 1.5),
)
SIL_DUR_DEFAULT = "0.75s"
SIL_DUR_BY_LABEL = dict(SIL_DUR_CHOICES)

# ---------------------------------------------------------------------------
# GF G3：输入控制模式（静音开关 / PTT）＋ 灵敏度多档
# ---------------------------------------------------------------------------
# 输入控制（"不说话也有输出"问题的用户可用性核心）：能量/频谱 VAD 对
# 人声背景（视频说话声/音乐/生活声）与用户语音物理上不可分 → 提供人工
# 开关作为**可靠解**：
#   * 自动（噪声门）＝当前 R5/R7 行为（保持，零回归锚点）；
#   * 按住说话（PTT）＝按住按钮才合成（force_mute=False），松开即静音
#     （force_mute=True → RealtimeVC 强制静音输出零）；空格键 Toggle；
#   * 静音锁定＝切到静音态直到手动解除（force_mute=True）。
# 运行时生效（无需重启）：GUI 只在主线程改写 bool 状态，处理线程每块
# 前把状态同步给 ``RealtimeVC.force_mute``（GIL 原子 bool，无线程竞争）。
INPUT_MODE_AUTO = "自动（噪声门）"
INPUT_MODE_PTT = "按住说话（PTT）"
INPUT_MODE_MUTE = "静音锁定"
INPUT_MODES = (INPUT_MODE_AUTO, INPUT_MODE_PTT, INPUT_MODE_MUTE)

# 灵敏度档（影响静音判定参数；下次「开始」/文件模式构建管线时生效）：
#   * 自适应（默认）：floor K=3（引擎默认）、静音块数 = 静音判定时长折算
#     （当前行为，零回归）；
#   * 保守（视频背景防误触）：K×9（阈值为自适应 3 倍，容错背景声）、
#     静音块数下限 4（更长的"真正静音"才切）；
#   * 激进（安静环境快速响应）：K=1.5、静音块数上限 2（更短静音即切，
#     快速响应）。
# 手动覆盖（用户拖动静音阈值滑块）时 K 不参与（阈值已固定），改在
# GUI 侧对固定阈值乘 3 / 1.5（保守/激进），语义一致。
SENS_AUTO = "自适应（默认）"
SENS_CONSERVATIVE = "保守（视频背景防误触）"
SENS_AGGRESSIVE = "激进（安静环境快速响应）"
SENS_CHOICES = (SENS_AUTO, SENS_CONSERVATIVE, SENS_AGGRESSIVE)
SENS_FLOOR_K = {SENS_AUTO: 3.0, SENS_CONSERVATIVE: 9.0, SENS_AGGRESSIVE: 1.5}
SENS_THR_X = {SENS_AUTO: 1.0, SENS_CONSERVATIVE: 3.0, SENS_AGGRESSIVE: 1.5}
SENS_BLOCKS_RANGE = {  # 灵敏度档对静音块数的约束 (min, max)
    SENS_AUTO: (0, 99),
    SENS_CONSERVATIVE: (4, 99),
    SENS_AGGRESSIVE: (1, 2),
}


# ---------------------------------------------------------------------------
# 模型 / 设备发现
# ---------------------------------------------------------------------------
def scan_models() -> list[str]:
    """扫描 ``assets/pretrained_v2/*.pth`` 与 ``assets/weights/*.pth``。

    优先底模目录；同一目录内按文件名排序保证顺序稳定。
    """
    found: list[str] = []
    for d in MODEL_DIRS:
        if not d.is_dir():
            continue
        found.extend(
            str(p)
            for p in sorted(d.glob("*.pth"))
            if p.is_file()
        )
    if not found and DEFAULT_MODEL.is_file():
        found.append(str(DEFAULT_MODEL))
    return found


class ModelLoadError(Exception):
    """模型加载失败，``str(e)`` 已是用户可读的中文文案（GUI 状态栏/消息框直接展示）。"""


# TextEncoder 必备权重键：判别器底模（f0D48k.pth 等）/不完整自训导出缺失该键，
# 加载时会在 vits.VitsConfig 构造处抛 KeyError —— 用它做"是否是合成器"的轻量判定。
SYNTH_MARKER_KEY = "enc_p.emb_phone.weight"


def _probe_synth_like(path: str) -> bool | None:
    """轻量判断 ``.pth`` 是否像可用 RVC 合成器（只读键清单，不物化张量数据）。

    通过 ``torch_compat.load_pth_lazy`` 惰性解析 checkpoint 对象图（不读 storage
    字节），仅检查关键权重键是否存在：

    - ``True``：含 ``enc_p.emb_phone.weight``（TextEncoder，合成器必备）；
    - ``False``：可解析但与合成器结构明显不符（判别器/其它权重，如 f0D48k）；
    - ``None``：无法解析（文件损坏/非 zip/.pth），不做判定。

    任何异常都收敛为 ``None``（预检仅是提示，不阻断扫描与加载路径）。
    """
    try:
        import torch_compat  # noqa: PLC0415 - 项目根需在 sys.path（与 vits._load_ckpt 同方式）
    except Exception:  # noqa: BLE001
        return None
    obj = None
    try:
        obj = torch_compat.load_pth_lazy(path)
        w = None
        if isinstance(obj, dict):
            if isinstance(obj.get("weight"), dict):
                w = obj["weight"]
            elif isinstance(obj.get("model"), dict):
                w = obj["model"]
        if not isinstance(w, dict):  # 非 dict 顶层（如 torch.jit.ScriptModule 等）
            w = obj
        if not isinstance(w, dict):
            return None
        return SYNTH_MARKER_KEY in w
    except Exception:  # noqa: BLE001
        return None
    finally:
        if obj is not None:
            try:
                torch_compat.close_lazy(obj)  # 释放 zip 文件句柄
            except Exception:  # noqa: BLE001
                pass


def friendly_model_error(e: Exception, model_path: str) -> str:
    """把模型加载异常转换为用户可读的中文错误（GUI 状态栏文案）。

    覆盖 KeyError（缺关键权重 → 判别器/非合成器/不完整导出）、ValueError /
    IndexError（cfg/形状解析异常）、TorchCompatError（非 .pth / 损坏）、
    及其它加载异常；未知异常保留原始信息兜底，绝不静默。
    """
    name = os.path.basename(str(model_path))
    if isinstance(e, KeyError):
        key = str(e.args[0]) if e.args else SYNTH_MARKER_KEY
        return (
            "模型「%s」不是可用的合成器（缺少 %s 等关键权重）。\n"
            "它可能是判别器底模/自训导出不完整/旧格式权重，"
            "请选择正确的 .pth 合成器模型（如 f0G48k.pth）。"
            % (name, key)
        )
    if isinstance(e, (ValueError, IndexError)):
        return (
            "模型「%s」权重结构不完整或格式异常，无法加载：%s\n"
            "请选择正确的 .pth 合成器模型。" % (name, e)
        )
    try:
        import torch_compat  # noqa: PLC0415
        if isinstance(e, torch_compat.TorchCompatError):
            return "模型「%s」不是有效的 PyTorch .pth 文件：%s" % (name, e)
    except Exception:  # noqa: BLE001 - torch_compat 不可用时跳过该分支
        pass
    return "模型「%s」加载失败：%s" % (name, e)


def enumerate_devices():
    """枚举输入/输出设备，返回 ``(in_devs, out_devs)``。

    每个元素为 ``(device_index, name)``（对应通道数 > 0 的设备）；
    sounddevice 不可用时返回空列表对。
    """
    if not _HAS_SD:
        return [], []
    try:
        devs = _sd.query_devices()
    except Exception:  # noqa: BLE001 - 设备子系统异常按"无设备"处理
        return [], []
    in_devs = [(i, d["name"]) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
    out_devs = [(i, d["name"]) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
    return in_devs, out_devs


def has_io_devices() -> bool:
    """是否有至少一个输入和一个输出设备（设备模式可用）。"""
    in_devs, out_devs = enumerate_devices()
    return bool(in_devs and out_devs)


# ---------------------------------------------------------------------------
# 设备无关的块处理核心（GUI / 测试共用）
# ---------------------------------------------------------------------------
class RealtimePipeline:
    """任意采样率 RVC 模型的 48k 块处理管线。

    设备侧（GUI/测试）统一 48k：48k f32 输入块 → RealtimeVC（模型采样率
    推理：48k/40k/32k 等）→ 重采样回 48k int16 输出块。模型输出采样率
    见 ``self.out_sr``（处理前为 None；首次处理后由模型 cfg 确定），
    文件模式按该采样率写 wav。

    无 config 的纯权重模型（cfg 默认 48k）：构造时传 ``model_sr`` 显式
    指定实际采样率（如 40000），否则 40k/32k 模型会被当 48k 输出 → 音调/
    速度错乱。有 config 模型无需传（cfg 优先）。

    用法::

        pipe = RealtimePipeline("assets/pretrained_v2/f0G48k.pth", f0_method="pm")
        pipe.warmup()                       # 首次触发模型懒加载（较慢）
        out = pipe.process_block(block48)   # 48k int16，长度 = block_48k（默认 0.5s = 24000）

    ``process_block`` 接收 48k 单声道 float32 块（任意长度；不足一块补静音、
    超出截断，保证 16k 侧恰好一个 block=160 的倍数），内部完成
    48k→16k 线性降采样后调用 RealtimeVC，再把模型采样率输出重采样回 48k，
    输出长度严格 = 输入样本数 × 3。

    线程约束：RealtimeVC 单实例只允许在单一线程调用。本类不做并发保护，
    由调用方（GUI 处理线程 / 测试主线程）确保串行。
    """

    SR_IN = SR_IO
    SR_VC = SR_VC
    SR_OUT = SR_OUT

    def __init__(
        self,
        model_path: str,
        f0_method: str = "rmvpe",
        f0_up_key: int = 0,
        speaker_id: int = 0,
        block_seconds: float = BLOCK_SECONDS,
        model_sr: int | None = None,
        silence_thresh: float | None = None,
        silence_blocks: int | None = None,
        floor_k: float | None = None,
        vad_transient: bool | None = None,
        vad_zcr_thresh: float | None = None,
    ):
        """参数同 RealtimeVC；``model_sr`` 为可选显式模型采样率覆盖
        （None=自动：有 config 用 cfg.sr，无 config 回退默认 48k；无 config
        的 40k/32k 模型必须显式传 40000/32000，见 RealtimeVC.__init__）。
        ``silence_thresh`` / ``silence_blocks`` 为静音门参数（GF 新增，
        GUI 控件 → 本构造 → RealtimeVC）：None=沿用引擎默认
        （0.004 / 3 块=0.75s，或环境变量 RVC_RT_SILENCE_THRESH /
        RVC_RT_SILENCE_BLOCKS），显式传值则优先（优先级与 RealtimeVC
        一致：显式参数 > 环境变量 > 内置默认）。
        ``floor_k`` 为自适应噪声地板阈值系数 K（GF G3 灵敏度档透传，
        None=引擎默认 3；仅自适应模式生效，手动覆盖阈值时被忽略）。
        ``vad_transient`` / ``vad_zcr_thresh`` 为瞬态 VAD 过滤参数
        （GF G2，透传 RealtimeVC；None=引擎默认：开启 / 0.35）。"""
        if f0_method not in F0_METHODS:
            raise ValueError(
                "RealtimeVC 引擎仅支持 f0_method in %s，实际 %r"
                % (F0_METHODS, f0_method)
            )
        self.model_path = str(model_path)
        self.f0_method = f0_method
        self.f0_up_key = int(f0_up_key)
        self.speaker_id = int(speaker_id)  # 引擎当前固定 0（vits 单说话人）
        self.block_seconds = float(block_seconds)
        self.silence_thresh = silence_thresh       # 静音门参数（镜像透传，测试/回显用）
        self.silence_blocks = silence_blocks
        self.floor_k = floor_k                     # GF G3 灵敏度档（自适应 K 系数）
        self.vad_transient = vad_transient         # GF G2 瞬态过滤开关透传镜像
        self.vad_zcr_thresh = vad_zcr_thresh

        self.vc = RealtimeVC(
            self.model_path,
            f0_method=f0_method,
            f0_up_key=int(f0_up_key),
            block_seconds=self.block_seconds,
            model_sr=model_sr,
            silence_thresh=silence_thresh,
            silence_blocks=silence_blocks,
            floor_k=floor_k,
            vad_transient=vad_transient,
            vad_zcr_thresh=vad_zcr_thresh,
        )
        self.block_16k = self.vc.block                 # = block_seconds×16000（默认 0.5s=8000）
        self.block_48k = self.block_16k * 3            # = block_seconds×48000（默认 0.5s=24000）
        self.out_sr: int | None = None                 # 模型输出采样率（懒加载后）

        # 统计（处理线程写、主线程读；float/int 读写原子，无需加锁）
        self.blocks_processed = 0
        self.last_ms = 0.0
        self.avg_ms = 0.0
        self.max_ms = 0.0
        self._sum_ms = 0.0

    # ------------------------------------------------------------------
    def warmup(self) -> float:
        """触发模型懒加载（喂 160 样本静音，不足一个 block 仅触发加载）。

        返回加载耗时秒数。加载完成后内部缓冲被 ``reset`` 清空，可直接开始
        实时处理。同时记录模型输出采样率 ``self.out_sr``（供文件模式写 wav）。
        """
        t0 = time.perf_counter()
        self.vc.process_chunk(np.zeros(160, dtype=np.float32))
        self.out_sr = int(self.vc.out_sr or SR_OUT)
        self.vc.reset()
        return time.perf_counter() - t0

    def reset_stats(self) -> None:
        """清零块处理耗时统计（块数/均值/最大值）。"""
        self.blocks_processed = 0
        self.last_ms = 0.0
        self.avg_ms = 0.0
        self.max_ms = 0.0
        self._sum_ms = 0.0

    # ------------------------------------------------------------------
    def process_block(self, block48: np.ndarray) -> np.ndarray:
        """处理一个 48k 块，返回 48k int16 输出块（任意采样率模型通用）。

        Args:
            block48: 48k 单声道 float32 块（默认 0.5s = 24000 样本）。
                长度不足补静音、超出截断（保证 16k 侧恰为一个 block）。
        Returns:
            48k int16 数组，长度恒等于 ``self.block_48k``（= 输入 × 3）；
            内部先以模型采样率（``self.vc.out_sr``：48k/40k/32k 等）合成，
            再线性重采样回 48k 输出。
        """
        b = np.asarray(block48, dtype=np.float32).reshape(-1)
        if b.size < self.block_48k:
            b = np.concatenate(
                [b, np.zeros(self.block_48k - b.size, dtype=np.float32)]
            )
        elif b.size > self.block_48k:
            b = b[: self.block_48k]

        t0 = time.perf_counter()
        x16 = resample(b, self.SR_IN, self.SR_VC, method="linear")  # -> 4000
        out = self.vc.process_chunk(x16)                            # 模型采样率 int16
        # 模型采样率输出重采样回 48k（48k 模型恒等跳过；40k/32k 等按比例）。
        # GF D3 修复（40k 模型设备路径"带音高的模型音色噪声"根因）：原逐块端点
        # 对齐线性重采样（resample 内部每块 linspace(0, n_in-1, n_out)）会在块边界
        # "钉住"端点样本，且块内采样网格相对整段重采样有亚样本相位偏移 → 每块
        # 边界高频相位重置（听感 = 音色对但毛刺/噪声感，实测 dev vs native→48k
        # 语音块逐点差数百~数千 int16，静音块逐位一致；频谱主峰逐块相同）。
        # 改为**跨块连续比例网格**：块内输出样本 j 对应输入位置 ``j×(n_in/n_out)``
        # （整数倍 k×n_in 天然对齐块起点，网格仅依赖 j 与比例，无需块号/累加器），
        # 等价于整段一次性重采样的块内段 → 块边界无缝、与文件模式（模型域整段
        # 拼接后重采样）语义一致。
        # GD 根因修复（goal-ad730244，2026-09-27）：np.interp **线性插值**上采样
        # （40k→48k）引入高频镜像伪影 + 高频滚降（实测 16-19.5k 异常带能量为
        # 文件路径 84 倍、14kHz 衰减 35%，用户听感 = "输出完全错误出现噪声/
        # 带音高的模型音色噪声"；文件路径不经此重采样故接近正常）。升级插值核
        # 为 **Kaiser 窗截断 sinc**（resample method="sinc"，半径 16/β=12）：
        # 带限插值、带外零镜像、高频完整保持（实测与 fft 法逐项一致：14kHz
        # 4800 vs linear 3134、异常带 0 vs 119）；跨块连续网格语义不变。
        # 48k 模型（out_sr==48000）恒等跳过分支不变 → 逐位零回归。
        if self.vc.out_sr is not None and self.vc.out_sr != SR_OUT:
            out_f = out.astype(np.float32) / 32768.0
            # Kaiser-sinc 带限重采样（40k→48k 抗混叠、无镜像伪影；跨块连续
            # 网格语义 = 块内 pos 仅依赖 j×比例，见 resample._resample_sinc）。
            out_f = resample(out_f, int(self.vc.out_sr), SR_OUT, method="sinc")
            out = np.clip(out_f, -1.0, 1.0)
            out = (out * 32767.0).astype(np.int16)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.blocks_processed += 1
        self.last_ms = dt_ms
        self._sum_ms += dt_ms
        self.avg_ms = self._sum_ms / self.blocks_processed
        self.max_ms = max(self.max_ms, dt_ms)
        return out

    # ------------------------------------------------------------------
    def process_block_native(self, block48: np.ndarray) -> np.ndarray:
        """处理一个 48k 块，返回**模型采样率** int16 输出（不做 48k 重采样）。

        文件流式模式专用：输出长度 = 输入样本数 × out_sr/16k（40k 模型
        8000→20000 样本/块 @0.5s；48k 模型 8000→24000 样本/块 @0.5s），
        时长与输入严格一致，写 wav 按模型采样率（``self.out_sr``/``cfg.sr``）
        标注（修复 GA 核查：原文件模式误用 ``process_block`` 的 48k 输出，
        40k 模型 5s 输入却写出 240000 样本标 40000 → dur=6.0s 错配）。
        设备侧实时链路仍用 ``process_block``（统一 48k 输出），不受影响。

        Args:
            block48: 48k 单声道 float32 块（默认 0.5s = 24000 样本）。
                长度不足补静音、超出截断（与 ``process_block`` 一致）。
        Returns:
            模型采样率 int16 数组（长度 = 输入 0.5s × out_sr）。
        """
        b = np.asarray(block48, dtype=np.float32).reshape(-1)
        if b.size < self.block_48k:
            b = np.concatenate(
                [b, np.zeros(self.block_48k - b.size, dtype=np.float32)]
            )
        elif b.size > self.block_48k:
            b = b[: self.block_48k]
        x16 = resample(b, self.SR_IN, self.SR_VC, method="linear")  # -> 4000
        return self.vc.process_chunk(x16)  # 模型采样率 int16


# ---------------------------------------------------------------------------
# 文件流式模式（无设备自动降级）
# ---------------------------------------------------------------------------
def process_audio_file(
    pipeline: RealtimePipeline,
    path_in: str,
    path_out: str,
    progress=None,
) -> dict:
    """文件流式模式：把 wav 按管线块长（默认 0.5s）逐块处理，写输出 wav
    （模型采样率 PCM16）。块长跟随 ``pipeline.block_48k``（由 block_seconds
    决定），文件模式与设备模式用同一块长。

    Args:
        pipeline: 已构建（建议已 warmup）的 RealtimePipeline。
        path_in: 输入音频（load_audio 支持 wav/flac/ogg/opus 等）。
        path_out: 输出 wav 路径（默认 ``_tmp_realtime_out.wav``）。
        progress: 可选回调 ``progress(done, total, block_ms)``。
    Returns:
        统计 dict：块数、总耗时 s、单块 ms 列表、平均/最大 ms、输出样本数、
        输出采样率（模型 cfg.sr）。
    """
    audio = load_audio(path_in, SR_IO)  # float32 单声道 48k
    bs = pipeline.block_48k
    n_blocks = max(1, math.ceil(audio.size / bs))
    out_sr = pipeline.out_sr or SR_OUT  # 模型采样率（warmup 后已确定）

    outs: list[np.ndarray] = []
    per_ms: list[float] = []
    t_total = time.perf_counter()
    for i in range(n_blocks):
        chunk = audio[i * bs : (i + 1) * bs]
        ta = time.perf_counter()
        # 文件模式用模型采样率原始输出（process_block_native），
        # 时长与输入一致；不再误用设备侧 48k 重采样输出（GA 核查 bug）
        out = pipeline.process_block_native(chunk)
        per_ms.append((time.perf_counter() - ta) * 1000.0)
        outs.append(out)
        if progress is not None:
            progress(i + 1, n_blocks, per_ms[-1])
    total_s = time.perf_counter() - t_total

    full = np.concatenate(outs)
    write_audio(path_out, full.astype(np.float32) / 32768.0, out_sr)  # int16 -> [-1,1]
    return {
        "blocks": n_blocks,
        "total_s": total_s,
        "per_ms": per_ms,
        "avg_ms": float(np.mean(per_ms)),
        "max_ms": float(np.max(per_ms)),
        "out_samples": int(full.size),
        "out_sr": int(out_sr),
        "out_path": str(path_out),
    }


# ---------------------------------------------------------------------------
# Tkinter GUI
# ---------------------------------------------------------------------------
class RealtimeGUI:
    """实时变声 GUI（仅界面 + 线程编排，推理全在后台线程）。

    设备模式：开始 → 后台线程加载模型 + 打开 48k 双工流 → 回调入队 →
    处理线程推理（模型采样率自适应）→ 重采样回 48k 输出回调写出。
    停止清理流与线程。
    文件模式：选 wav → 后台线程逐块处理 → 保存输出 wav（模型采样率）+ 耗时统计。
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("RVC-Vulkan 实时变声（零 torch）")
        self.root.resizable(False, False)

        self._models = self._model_map()
        self._in_devs, self._out_devs = enumerate_devices()

        # 运行时状态（全部由主线程 / 处理线程 / 回调线程按约定访问）
        self.pipeline: RealtimePipeline | None = None
        self.stream = None
        self.worker: threading.Thread | None = None
        self.running = False
        self._busy = False              # 准备中 / 文件处理中
        self._in_q = queue.Queue(maxsize=QUEUE_MAX)
        self._out_q = queue.Queue(maxsize=QUEUE_MAX)
        self._in_parts: list[np.ndarray] = []
        self._in_len = 0
        self._out_accum = np.zeros(0, dtype=np.float32)
        self._out_gain = 1.0            # 输出增益（回调线程读，主线程写）
        self._cb_errors = deque(maxlen=16)          # P-RT-007：有界错误队列（最近 16 条）
        self._cb_error_count = 0                    # 回调/处理线程总错误计数（P-RT-007）
        self._cb_tracebacks = deque(maxlen=4)       # 最近 4 条完整 traceback（P-RT-006 定位用）
        self._degraded_count = 0                    # 处理异常降级次数（P-RT-008：reset+清队列计数）
        self._stopped_worker = None                 # P-RT-005：join 超时未退出的 worker（延后 reset）
        self._pending_reset = False                 # P-RT-005：延后清理标记
        self._sil_thr_default = True                # GF R5：静音阈值滑块未动 = 自适应模式
        # （silence_thresh=None → 动态阈值 = 噪声地板×K，自动跟踪底噪）；
        # 用户拖动滑块 → 手动覆盖固定阈值（关闭自适应）。
        self._force_mute = False                # GF G3：强制静音（PTT 松开/静音锁定）
        # 主线程改写；处理线程每块前同步到 pipeline.vc.force_mute（GIL 原子 bool）
        self._ptt_active = False                # GF G3：PTT 按住中（按钮高亮）

        # 跨线程消息（线程写、tick 主线程读）
        self._status_msg = ""
        self._fail_msg = ""
        self._file_progress: tuple[int, int] | None = None
        self._file_result: tuple[str, dict] | None = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(250, self._tick)

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _model_map(self) -> dict[str, str]:
        """显示名 -> 路径 映射；默认选中 f0G48k.pth（存在时）。

        P-RT-010：对"明显非合成器"文件（轻量键清单预检：无 TextEncoder 必备键
        ``enc_p.emb_phone.weight``，如判别器底模 f0D48k.pth）在显示名追加
        「（可能不是合成器）」提示。仅影响显示名，路径与加载路径完全不变；
        预检失败（None）不标记，绝不阻断扫描。
        """
        paths = scan_models() or ([str(DEFAULT_MODEL)] if DEFAULT_MODEL.is_file() else [])
        m: dict[str, str] = {}
        for p in paths:
            label = os.path.basename(p)
            if _probe_synth_like(p) is False:
                label += "（可能不是合成器）"
            m[label] = p
        return m

    def _build_ui(self) -> None:
        pad = {"padx": 6, "pady": 3}

        # ---- 顶部：模型 / 变声参数 ----
        frm_cfg = ttk.LabelFrame(self.root, text="模型 / 变声参数")
        frm_cfg.grid(row=0, column=0, columnspan=2, sticky="we", padx=8, pady=6)

        ttk.Label(frm_cfg, text="模型:").grid(row=0, column=0, sticky="e", **pad)
        self._model_var = tk.StringVar(value="")
        if self._models:
            # 显示名可能带「（可能不是合成器）」后缀（P-RT-010），用前缀匹配
            default = next(
                (k for k in self._models if k.startswith("f0G48k.pth")),
                next(iter(self._models)),
            )
            self._model_var.set(default)
        self._model_cb = ttk.Combobox(
            frm_cfg, textvariable=self._model_var, state="readonly",
            values=list(self._models) or ["（未找到 .pth）"], width=26,
        )
        self._model_cb.grid(row=0, column=1, sticky="w", **pad)

        ttk.Label(frm_cfg, text="说话人 ID:").grid(row=0, column=2, sticky="e", **pad)
        self._sid_sb = tk.Spinbox(frm_cfg, from_=0, to=9, width=4, value=0)
        self._sid_sb.grid(row=0, column=3, sticky="w", **pad)

        ttk.Label(frm_cfg, text="f0 方法:").grid(row=1, column=0, sticky="e", **pad)
        self._f0_var = tk.StringVar(value="rmvpe")
        ttk.Combobox(
            frm_cfg, textvariable=self._f0_var, state="readonly",
            values=list(F0_METHODS), width=10,
        ).grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(frm_cfg, text="变调(半音):").grid(row=1, column=2, sticky="e", **pad)
        self._pitch_sb = tk.Spinbox(frm_cfg, from_=-24, to=24, width=4, value=0)
        self._pitch_sb.grid(row=1, column=3, sticky="w", **pad)
        ttk.Label(
            frm_cfg, foreground="gray",
            text="（f0 引擎 rmvpe/pm/fcpe；说话人 ID 当前固定 0，占位）",
        ).grid(row=2, column=0, columnspan=4, sticky="w", **pad)

        # 采样率覆盖：无 config 模型（cfg 默认 48k）必须显式选实际采样率
        ttk.Label(frm_cfg, text="采样率:").grid(row=3, column=0, sticky="e", **pad)
        self._sr_var = tk.StringVar(value="自动")
        ttk.Combobox(
            frm_cfg, textvariable=self._sr_var, state="readonly",
            values=("自动", "48k", "40k", "32k"), width=8,
        ).grid(row=3, column=1, sticky="w", **pad)
        ttk.Label(
            frm_cfg, foreground="gray",
            text="（无 config 模型须选实际采样率，否则按 48k 输出音调/速度错乱）",
        ).grid(row=3, column=2, columnspan=3, sticky="w", **pad)

        # 静音门（GF 新增，R3/R4 参数用户可调；R5 语义变更）：静音阈值 = 块 RMS ≤ 阈值
        # 视为"静音候选"；静音判定时长 = 连续低能量达该时长才真正切静音（词间短停顿
        # 不切断）。滑块刻度 1..20（RMS = 刻度×0.001 ≈ -60~-34 dB）。
        # GF R5 自适应噪声地板：滑块**默认（未动）＝自适应模式**（silence_thresh=None
        # → 阈值 = clamp(噪声地板×K, 0.004, 0.05)，噪声地板自动跟踪麦克风底噪：底噪大
        # → 阈值自动抬高，底噪不再被当"语音"持续合成怪声）；**拖动滑块＝手动覆盖**
        # 固定阈值（关闭自适应，R3/R4 行为）。控件变更在下次「开始」/「文件流式模式」
        # 构建管线时生效。
        ttk.Label(frm_cfg, text="静音阈值:").grid(row=4, column=0, sticky="e", **pad)
        self._sil_thr_scale = tk.Scale(
            frm_cfg, from_=1, to=SIL_THRESH_STEPS, resolution=1,
            orient="horizontal", length=150, showvalue=False,
            command=self._on_sil_thr,
        )
        self._sil_thr_scale.set(int(round(SIL_THRESH_DEFAULT * 1000)))
        self._sil_thr_scale.grid(row=4, column=1, sticky="w", **pad)
        self._sil_thr_lbl = ttk.Label(
            frm_cfg, text="自适应（噪声地板×K）",
        )
        self._sil_thr_lbl.grid(row=4, column=2, sticky="w", **pad)
        ttk.Label(
            frm_cfg, foreground="gray",
            text="（默认=自适应：阈值随噪声地板自动跟踪底噪；"
                 "拖动滑块=手动固定，关闭自适应）",
        ).grid(row=4, column=3, columnspan=2, sticky="w", **pad)

        ttk.Label(frm_cfg, text="静音判定:").grid(row=5, column=0, sticky="e", **pad)
        self._sil_dur_var = tk.StringVar(value=SIL_DUR_DEFAULT)
        self._sil_dur_cb = ttk.Combobox(
            frm_cfg, textvariable=self._sil_dur_var, state="readonly",
            values=[label for label, _ in SIL_DUR_CHOICES], width=12,
        )
        self._sil_dur_cb.grid(row=5, column=1, sticky="w", **pad)

        # 灵敏度（GF G3）：自适应（默认）=当前行为；保守=抗视频背景误触
        # （阈值×3、静音块数≥4）；激进=安静环境快速响应（阈值×1.5、静音块数≤2）。
        # 透传：floor_k → RealtimeVC（K 系数）；静音块数按档位 clamp；
        # 手动覆盖（滑块被拖动）时对固定阈值乘相应倍数。下次「开始」生效。
        ttk.Label(frm_cfg, text="灵敏度:").grid(row=5, column=2, sticky="e", **pad)
        self._sens_var = tk.StringVar(value=SENS_AUTO)
        ttk.Combobox(
            frm_cfg, textvariable=self._sens_var, state="readonly",
            values=list(SENS_CHOICES), width=18,
        ).grid(row=5, column=3, sticky="w", **pad)
        ttk.Label(
            frm_cfg, foreground="gray",
            text="（连续低能量达该时长才切开；词间/换气短停顿不切断）",
        ).grid(row=5, column=4, columnspan=2, sticky="w", **pad)

        # 输入控制（GF G3 静音开关/PTT，"不说话也有输出"的人工可靠解）：
        # 自动（噪声门）=R5/R7 行为；按住说话（PTT）=按住按钮才合成、松开
        # 即静音（空格键 Toggle）；静音锁定=切到静音态直到手动解除。
        # ――――――――――――――――――――――――――――――――――――――――――――――
        # 物理边界：视频人声/音乐/生活声与用户语音能量·频谱不可分，自动
        # 模式无法保证不误触发；PTT/静音锁定为可靠解。模式**即时生效**（经
        # force_mute 传给处理线程，无需重启）。
        ttk.Label(frm_cfg, text="输入控制:").grid(row=7, column=0, sticky="e", **pad)
        self._mode_var = tk.StringVar(value=INPUT_MODE_AUTO)
        self._mode_cb = ttk.Combobox(
            frm_cfg, textvariable=self._mode_var, state="readonly",
            values=list(INPUT_MODES), width=14,
        )
        self._mode_cb.grid(row=7, column=1, sticky="w", **pad)
        self._mode_cb.bind("<<ComboboxSelected>>", self._on_mode_change)
        # PTT 按钮：tk.Button（支持 bg 高亮）；按下=说话（force_mute=False，
        # 绿色高亮），松开=静音（force_mute=True，恢复默认色）。初始禁用。
        self._ptt_btn = tk.Button(
            frm_cfg, text="按住说话（PTT）", width=14, state="disabled",
            bg="#e8e8e8", activebackground="#e8e8e8", relief="raised",
        )
        self._ptt_btn.grid(row=7, column=2, sticky="w", **pad)
        self._ptt_btn.bind("<ButtonPress-1>", self._ptt_press)
        self._ptt_btn.bind("<ButtonRelease-1>", self._ptt_release)
        self._mode_lbl = ttk.Label(
            frm_cfg, foreground="gray",
            text="（自动=噪声门；PTT=按住才说话、空格切换；锁定=静音直到解除）",
        )
        self._mode_lbl.grid(row=7, column=3, columnspan=3, sticky="w", **pad)
        self.root.bind("<space>", self._toggle_ptt_by_key)

        # 块长（GF R6 新增）：处理块时长，默认 0.5s。0.25s 块太细会横腰切断
        # 词（卡动感）、且单块处理 ~367ms > 块长 250ms 导致队列积压；加大到
        # 0.5s 后单块预算翻倍（500ms）、切词点减半。静音判定秒数按当前块长
        # 折算块数（见 _build_pipeline）。控件变更在下次「开始」/文件模式生效。
        ttk.Label(frm_cfg, text="块长:").grid(row=6, column=0, sticky="e", **pad)
        self._block_sec_var = tk.StringVar(value=str(BLOCK_SECONDS))
        self._block_sec_cb = ttk.Combobox(
            frm_cfg, textvariable=self._block_sec_var, state="readonly",
            values=["%g" % v for v in BLOCK_CHOICES], width=8,
        )
        self._block_sec_cb.grid(row=6, column=1, sticky="w", **pad)
        ttk.Label(
            frm_cfg, foreground="gray",
            text="（处理块时长；越长切词越少、单块预算越大，16k 样本须为 160 倍数）",
        ).grid(row=6, column=2, columnspan=3, sticky="w", **pad)

        # ---- 中部：音频设备 / 音量 ----
        frm_dev = ttk.LabelFrame(
            self.root,
            text="音频设备（双工 48000 Hz；模型采样率 48k/40k/32k 自适应）",
        )
        frm_dev.grid(row=1, column=0, columnspan=2, sticky="we", padx=8, pady=6)

        ttk.Label(frm_dev, text="输入设备:").grid(row=0, column=0, sticky="e", **pad)
        self._in_var = tk.StringVar(value="")
        in_names = [f"{i}: {n}" for i, n in self._in_devs] or ["（无输入设备）"]
        self._in_cb = ttk.Combobox(
            frm_dev, textvariable=self._in_var, state="readonly", values=in_names, width=34,
        )
        self._in_cb.grid(row=0, column=1, sticky="w", **pad)
        if self._in_devs:
            default_in = sd_default_index(self._in_devs, "in")
            self._in_var.set(f"{default_in}: {dict(self._in_devs)[default_in]}")

        ttk.Label(frm_dev, text="输出设备:").grid(row=1, column=0, sticky="e", **pad)
        self._out_var = tk.StringVar(value="")
        out_names = [f"{i}: {n}" for i, n in self._out_devs] or ["（无输出设备）"]
        self._out_cb = ttk.Combobox(
            frm_dev, textvariable=self._out_var, state="readonly", values=out_names, width=34,
        )
        self._out_cb.grid(row=1, column=1, sticky="w", **pad)
        if self._out_devs:
            default_out = sd_default_index(self._out_devs, "out")
            self._out_var.set(f"{default_out}: {dict(self._out_devs)[default_out]}")

        ttk.Label(frm_dev, text="输出音量:").grid(row=2, column=0, sticky="e", **pad)
        self._vol_scale = ttk.Scale(
            frm_dev, from_=0.0, to=2.0, value=1.0, length=220,
            command=lambda v: self._on_volume(float(v)),
        )
        self._vol_scale.grid(row=2, column=1, sticky="w", **pad)
        self._vol_lbl = ttk.Label(frm_dev, text="100%")
        self._vol_lbl.grid(row=2, column=2, sticky="w", **pad)

        # ---- 底部：控制按钮 + 状态 ----
        frm_ctl = ttk.Frame(self.root)
        frm_ctl.grid(row=2, column=0, columnspan=2, sticky="we", padx=8, pady=4)
        self._start_btn = ttk.Button(frm_ctl, text="开始", command=self._on_start)
        self._start_btn.pack(side="left", padx=4)
        self._stop_btn = ttk.Button(frm_ctl, text="停止", command=self._on_stop, state="disabled")
        self._stop_btn.pack(side="left", padx=4)
        self._file_btn = ttk.Button(
            frm_ctl, text="文件流式模式", command=self._on_file_mode,
        )
        self._file_btn.pack(side="left", padx=4)

        self._status_var = tk.StringVar(value="就绪。")
        ttk.Label(
            self.root, textvariable=self._status_var, justify="left", anchor="w",
            relief="sunken", padding=6, wraplength=620,
        ).grid(row=3, column=0, columnspan=2, sticky="we", padx=8, pady=8)

        # 无可用设备：降级到文件模式
        if not (self._in_devs and self._out_devs):
            self._start_btn.state(["disabled"])
            self._status_var.set(
                "未检测到可用的输入/输出设备（或 sounddevice 不可用）。\n"
                "请使用「文件流式模式」：选 wav → 逐块处理 → 保存输出。"
            )

    # ------------------------------------------------------------------
    # 参数构建
    # ------------------------------------------------------------------
    @staticmethod
    def _sil_thr_text(k: int) -> str:
        """滑块刻度(1..20) → 友好文案 "≈-48 dB (RMS 0.004)"（RMS = 刻度×0.001）。"""
        rms = k / 1000.0
        db = 20.0 * math.log10(rms)
        return "≈%.0f dB (RMS %.3f)" % (db, rms)

    def _build_pipeline(self) -> RealtimePipeline:
        model = self._models.get(self._model_var.get())
        if not model or not Path(model).is_file():
            raise ValueError("请选择有效的模型 .pth 文件")
        sr_map = {"48k": 48000, "40k": 40000, "32k": 32000}
        model_sr = sr_map.get(self._sr_var.get())  # "自动" → None（跟随 cfg）
        # 块长控件 → 透传（GF R6）：下拉秒值 0.25/0.5/0.75/1.0s，默认 0.5。
        # 全链路：控件 → RealtimePipeline(block_seconds) → RealtimeVC 生效，
        # 下次「开始」/「文件流式模式」构建管线时生效（与静音门控件一致）。
        block_seconds = float(self._block_sec_var.get())
        # 静音门控件值 → 透传（GF R5 语义变更）：滑块默认未动 = 自适应模式
        # （silence_thresh=None → RealtimeVC 动态阈值 = clamp(噪声地板×K, 0.004,
        # 0.05)，自动跟踪底噪）；用户拖动滑块 = 手动覆盖固定阈值（RMS = 刻度×0.001，
        # 关闭自适应，R3/R4 行为）。时长下拉显示名 → 秒 → 块数（秒/当前块长，
        # 四舍五入）。块长变大后同秒数折算块数变少，"真正静音达该时长才切"保持。
        sil_thresh = (
            None
            if self._sil_thr_default
            else int(float(self._sil_thr_scale.get())) / 1000.0
        )
        dur_s = SIL_DUR_BY_LABEL.get(self._sil_dur_var.get(), 0.75)
        sil_blocks = int(round(dur_s / block_seconds))
        # 灵敏度档（GF G3）：floor K（自适应 K 系数，仅自适应模式生效）＋
        # 静音块数按档位 clamp（保守 ≥4 / 激进 ≤2）＋ 手动覆盖阈值乘倍数
        #（手动覆盖时 K 不参与，改在 GUI 侧对固定阈值缩放，语义一致）。
        sens = self._sens_var.get()
        floor_k = SENS_FLOOR_K.get(sens, 3.0)
        blk_min, blk_max = SENS_BLOCKS_RANGE.get(sens, (0, 99))
        sil_blocks = int(min(max(sil_blocks, blk_min), blk_max))
        if sil_thresh is not None:
            sil_thresh = sil_thresh * SENS_THR_X.get(sens, 1.0)
        return RealtimePipeline(
            model_path=model,
            f0_method=self._f0_var.get(),
            f0_up_key=int(self._pitch_sb.get() or 0),
            speaker_id=int(self._sid_sb.get() or 0),
            block_seconds=block_seconds,
            model_sr=model_sr,
            silence_thresh=sil_thresh,
            silence_blocks=sil_blocks,
            floor_k=floor_k,
        )

    def _selected_devices(self) -> tuple[object, object]:
        """把设备下拉显示名解析为 (in_idx, out_idx)；'默认' 用 None。"""
        in_idx = self._parse_dev(self._in_var.get(), self._in_devs)
        out_idx = self._parse_dev(self._out_var.get(), self._out_devs)
        return in_idx, out_idx

    @staticmethod
    def _parse_dev(display: str, devs) -> object:
        if not devs or not display:
            return None
        idx = int(display.split(":", 1)[0].strip())
        return idx if any(i == idx for i, _ in devs) else None

    def _on_volume(self, v: float) -> None:
        self._out_gain = float(v)
        self._vol_lbl.config(text="%d%%" % int(round(v * 100)))

    def _on_sil_thr(self, v: str) -> None:
        """静音阈值滑块（刻度 1..20）变化 → 手动覆盖模式（关闭自适应）+ 更新文案。"""
        self._sil_thr_default = False
        self._sil_thr_lbl.config(text=self._sil_thr_text(int(float(v))))

    # ------------------------------------------------------------------
    # GF G3：输入控制模式 / PTT / 静音锁定（即时生效，无需重启）
    # ------------------------------------------------------------------
    def _on_mode_change(self, _evt=None) -> None:
        """模式下拉切换：自动（噪声门）/ PTT / 静音锁定。

        - 自动：解除一切强制静音，PTT 按钮禁用（当前 R5/R7 行为）。
        - PTT：解除强制静音（初始=未按住，force_mute=False 等用户按住时
          说话？否——PTT 语义为"松开=静音"：进入 PTT 模式即置 force_mute=True，
          按住按钮才 False）；PTT 按钮可用。
        - 静音锁定：force_mute=True，按钮变红，直到切回其它模式才解除。
        """
        mode = self._mode_var.get()
        if mode == INPUT_MODE_PTT:
            self._force_mute = True          # 未按住 = 静音
            self._ptt_active = False
            self._ptt_btn.config(state="normal", bg="#e8e8e8",
                                 activebackground="#e8e8e8", relief="raised")
            self._mode_lbl.config(foreground="black",
                                  text="按住按钮说话（绿色）；松开/空格=静音")
        elif mode == INPUT_MODE_MUTE:
            self._force_mute = True          # 锁定：静音直到手动解除
            self._ptt_active = False
            self._ptt_btn.config(state="disabled", bg="#d9534f",
                                 activebackground="#d9534f", relief="sunken")
            self._mode_lbl.config(foreground="#d9534f",
                                  text="已静音锁定（红色）——切回其它模式解除")
        else:  # INPUT_MODE_AUTO
            self._force_mute = False         # 噪声门逻辑（R5/R7）
            self._ptt_active = False
            self._ptt_btn.config(state="disabled", bg="#e8e8e8",
                                 activebackground="#e8e8e8", relief="raised")
            self._mode_lbl.config(foreground="gray",
                                  text="（自动=噪声门；PTT=按住才说话、空格切换；锁定=静音直到解除）")

    def _ptt_press(self, _evt=None):
        """PTT 按下（鼠标左键）：开始说话 → 解除强制静音（force_mute=False）。"""
        if self._mode_var.get() != INPUT_MODE_PTT:
            return
        self._ptt_active = True
        self._force_mute = False
        self._ptt_btn.config(bg="#5cb85c", activebackground="#4cae4c",
                             relief="sunken")

    def _ptt_release(self, _evt=None):
        """PTT 松开（鼠标左键）：停止说话 → 强制静音（force_mute=True，输出零）。"""
        if self._mode_var.get() != INPUT_MODE_PTT or not self._ptt_active:
            return
        self._ptt_active = False
        self._force_mute = True
        self._ptt_btn.config(bg="#e8e8e8", activebackground="#e8e8e8",
                             relief="raised")

    def _toggle_ptt_by_key(self, _evt=None):
        """空格键 Toggle PTT：PTT 模式下按一次=按住（说话），再按=松开（静音）。"""
        if self._mode_var.get() != INPUT_MODE_PTT:
            return "break"
        if self._ptt_active:
            self._ptt_release()
        else:
            self._ptt_press()
        return "break"

    # ------------------------------------------------------------------
    # 设备模式：开始 / 停止
    # ------------------------------------------------------------------
    def _on_start(self) -> None:
        if self.running or self._busy:
            return
        if not (_HAS_SD and self._in_devs and self._out_devs):
            messagebox.showwarning("无法开始", "无可用音频设备，请使用文件流式模式")
            return
        self._busy = True
        self._start_btn.state(["disabled"])
        self._file_btn.state(["disabled"])
        self.running = True  # 先置位：_prepare_and_run 中据此决定是否开流
        self._set_status_via("正在准备：加载模型并打开设备…（首次加载需数十秒）")
        threading.Thread(target=self._prepare_and_run, daemon=True).start()

    def _prepare_and_run(self) -> None:
        """后台：构建管线 → warmup → 打开流 → 启动处理线程。

        P-RT-004：所有 return/异常路径统一走 ``finally: self._busy = False``，
        准备期点停止后按钮不再永久禁用（_tick 另有自愈分支兜底）。
        """
        try:
            pipe = self._build_pipeline()
            try:
                load_s = pipe.warmup()
            except Exception as e:  # noqa: BLE001 - 模型加载异常转用户可读文案
                raise ModelLoadError(friendly_model_error(e, pipe.model_path)) from e
            self._set_status_via("模型加载完成（%.1fs），打开音频流…" % load_s)
            if not self.running:  # 准备期间用户点了停止
                return
            stream = _sd.Stream(
                device=self._selected_devices(),
                samplerate=SR_IO,
                blocksize=0,               # 设备默认块（回调内自行拼块）
                channels=(1, 1),
                dtype="float32",
                callback=self._audio_cb,
            )
            stream.start()
            if not self.running:
                stream.close()
                return
            self.stream = stream
            self.pipeline = pipe
            pipe.reset_stats()
            self._in_parts, self._in_len = [], 0
            self._out_accum = np.zeros(0, dtype=np.float32)
            self._cb_errors.clear()
            self._cb_tracebacks.clear()
            self._drain_queues()
            self.worker = threading.Thread(target=self._worker_loop, daemon=True)
            self.worker.start()
            self._set_status_via("运行中（CPU 受限时延迟会较大）")
        except ModelLoadError as e:
            self.running = False
            self._fail_msg = str(e)  # 友好中文文案（P-RT-010），_tick 展示
        except Exception as e:  # noqa: BLE001
            self.running = False
            self._fail_msg = "启动失败：%s" % e
        finally:
            self._busy = False  # 所有路径复位（含准备期提前 return）
        # 按钮恢复统一交给主线程 _tick（后台线程不碰 Tk 控件）

    def _on_stop(self) -> None:
        self.running = False
        self._stop_btn.state(["disabled"])
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None
        w, self.worker = self.worker, None
        if w is not None:
            w.join(timeout=2)  # 处理线程以 0.2s 轮询退出标志，可及时返回
            if w.is_alive():   # P-RT-005：单块推理可能 >2s，线程未真退出
                self._stopped_worker = w   # 延后清理：不 reset，等线程退出后由 _tick 执行
                self._pending_reset = True
                self._set_status_via("正在停止…（等待当前块处理完成）")
            else:
                self._pending_reset = False
                if self.pipeline is not None:
                    self.pipeline.vc.reset()  # 线程已退出，可安全清内部缓冲
        self._drain_queues()
        self._in_parts, self._in_len = [], 0
        self._out_accum = np.zeros(0, dtype=np.float32)
        if not self._pending_reset:
            self._set_status_via("已停止。")

    def _drain_queues(self) -> None:
        for q in (self._in_q, self._out_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    # ------------------------------------------------------------------
    # 线程：音频回调（sounddevice 专用线程，绝不阻塞）
    # ------------------------------------------------------------------
    def _audio_cb(self, indata, outdata, frames, time_info, status) -> None:
        """sounddevice 双工回调：入队输入块 / 出队输出块。

        P-RT-006：try 之前先 ``outdata.fill(0.0)``，回调内异常时不会把
        未初始化/残留数据送进声卡；异常记录完整 traceback 供定位。
        """
        outdata.fill(0.0)
        try:
            if self.running and self.pipeline is not None:
                self._input_cb(indata, frames)
                self._output_cb(outdata, frames)
        except Exception as e:  # noqa: BLE001
            self._cb_error_count += 1
            self._cb_errors.append("回调：%s" % e)
            self._cb_tracebacks.append(traceback.format_exc())

    def _input_cb(self, indata, frames) -> None:
        x = np.asarray(indata, dtype=np.float32).reshape(-1)  # (frames, 1) -> (frames,)
        self._in_parts.append(x)
        self._in_len += x.size
        bs = self.pipeline.block_48k
        if self._in_len >= bs:
            buf = np.concatenate(self._in_parts)
            rest = buf.size - bs
            self._in_parts = [buf[bs:]] if rest > 0 else []
            self._in_len = rest
            try:
                self._in_q.put_nowait(buf[:bs])
            except queue.Full:
                pass  # 处理落后：丢块，实时优先

    def _output_cb(self, outdata, frames) -> None:
        need = frames
        out = np.zeros(need, dtype=np.float32)
        filled = 0
        if self._out_accum.size > 0:
            take = min(need, self._out_accum.size)
            out[:take] = self._out_accum[:take]
            self._out_accum = self._out_accum[take:]
            filled = take
        while filled < need:
            try:
                blk = self._out_q.get_nowait()
            except queue.Empty:
                break
            take = min(need - filled, blk.size)
            out[filled : filled + take] = blk[:take]
            self._out_accum = blk[take:]
            filled += take
        out *= self._out_gain
        outdata[:, 0] = out

    # ------------------------------------------------------------------
    # 线程：处理循环（唯一调用 RealtimeVC 的线程）
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while self.running:
            try:
                block = self._in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                # GF G3：每块前把主线程的强制静音状态同步到引擎（PTT/静音
                # 锁定即时生效；GIL 原子 bool，单字节写安全，无锁）
                if self.pipeline is not None:
                    self.pipeline.vc.force_mute = self._force_mute
                # process_block 内部：48k 输入块 → 16k → 模型采样率合成 →
                # 重采样回 48k int16（长度恒 = 12000）
                out_i16 = self.pipeline.process_block(block)
                out_f32 = out_i16.astype(np.float32) / 32768.0
                try:
                    self._out_q.put_nowait(out_f32)
                except queue.Full:
                    pass
            except Exception as e:  # noqa: BLE001
                # P-RT-008：process_block 内失败时 RealtimeVC 内部缓冲已 concat 且
                # 不回滚（错误状态会带进后续每一块，时间轴持续错位）——这里
                # reset + 清空队列 + 计数"已降级"，丢弃脏块后干净继续。
                self._cb_error_count += 1
                self._cb_errors.append("处理线程：%s" % e)
                self._cb_tracebacks.append(traceback.format_exc())
                try:
                    if self.pipeline is not None:
                        self.pipeline.vc.reset()
                        self.pipeline.reset_stats()
                except Exception:  # noqa: BLE001
                    pass
                self._drain_queues()
                self._in_parts, self._in_len = [], 0
                self._out_accum = np.zeros(0, dtype=np.float32)
                self._degraded_count += 1
                time.sleep(0.2)

    # ------------------------------------------------------------------
    # 文件流式模式
    # ------------------------------------------------------------------
    def _on_file_mode(self) -> None:
        if self.running or self._busy:
            return
        path_in = filedialog.askopenfilename(
            title="选择输入音频（wav/flac/ogg/opus 等）",
            filetypes=[("音频", "*.wav *.flac *.ogg *.opus *.mp3"), ("所有文件", "*.*")],
        )
        if not path_in:
            return
        path_out = filedialog.asksaveasfilename(
            title="保存输出 wav",
            defaultextension=".wav",
            initialfile="_tmp_realtime_out.wav",
            filetypes=[("WAV", "*.wav")],
        )
        if not path_out:
            return
        self._busy = True
        self._start_btn.state(["disabled"])
        self._file_btn.state(["disabled"])
        self._file_progress = (0, 0)
        self._file_result = None
        self._set_status_via("文件模式：加载模型并逐块处理…（首次加载需数十秒）")

        def run() -> None:
            try:
                pipe = self._build_pipeline()
                try:
                    pipe.warmup()
                except Exception as e:  # noqa: BLE001 - 模型加载异常转用户可读文案
                    raise ModelLoadError(friendly_model_error(e, pipe.model_path)) from e
                pipe.reset_stats()
                stats = process_audio_file(
                    pipe, path_in, path_out,
                    progress=lambda i, n, ms: self._set_file_progress(i, n),
                )
                self._file_result = (os.path.basename(path_in), stats)
            except ModelLoadError as e:
                self._fail_msg = str(e)  # 友好中文文案（P-RT-010）
            except Exception as e:  # noqa: BLE001
                self._fail_msg = "文件处理失败：%s" % e
            finally:
                self._busy = False

        threading.Thread(target=run, daemon=True).start()

    def _set_file_progress(self, i: int, n: int) -> None:
        self._file_progress = (i, n)

    # ------------------------------------------------------------------
    # 状态刷新（主线程）
    # ------------------------------------------------------------------
    def _set_status_via(self, msg: str) -> None:
        self._status_msg = msg

    def _tick(self) -> None:
        # 0) P-RT-005：延后清理——_on_stop join 超时未退出的 worker 现已退出，
        #    此时才安全 reset（避免 worker 还在写 _buf 时被换掉）
        if self._pending_reset and self._stopped_worker is not None \
                and not self._stopped_worker.is_alive():
            self._stopped_worker = None
            self._pending_reset = False
            if self.pipeline is not None:
                self.pipeline.vc.reset()
            self._set_status_via("已停止。")
        # 0b) P-RT-004 自愈：running 已停且无活跃任务，但 _busy 残留（异常路径
        #     遗漏）→ 复位，按钮恢复可用，不再需要重启 GUI
        if self._busy and not self.running and self.worker is None \
                and self._file_progress is None:
            self._busy = False
        # 0c) 按钮状态统一恢复（主线程）：空闲时可用，运行/忙时禁用
        if not self._busy and not self.running:
            self._start_btn.state(["!disabled"])
            self._file_btn.state(["!disabled"])
        # 1) 处理线程/回调异常优先显示（P-RT-007：计数 + 首条 + 最新 + 降级次数）
        if self._cb_errors:
            extra = "｜已降级 %d 次" % self._degraded_count if self._degraded_count else ""
            self._status_var.set(
                "异常 %d 条（最近 %d 条）｜最新：%s\n首条：%s%s"
                % (self._cb_error_count, len(self._cb_errors),
                   self._cb_errors[-1], self._cb_errors[0], extra)
            )
        elif self._fail_msg:
            self._status_var.set(self._fail_msg)
            self._fail_msg = ""
            self._stop_btn.state(["disabled"])
        elif self._file_result is not None:
            name, st = self._file_result
            self._file_result = None
            self._file_progress = None
            self._status_var.set(
                "文件模式完成：%s\n  输出：%s（%.2fs @%dk，%d 块）\n"
                "  单块耗时：平均 %.0f ms | 最大 %.0f ms，总处理 %.1fs"
                % (
                    name, st["out_path"],
                    st["out_samples"] / st.get("out_sr", SR_OUT),
                    st.get("out_sr", SR_OUT) // 1000,
                    st["blocks"], st["avg_ms"], st["max_ms"], st["total_s"],
                )
            )
        elif self._file_progress is not None and self._file_progress[1] > 0:
            i, n = self._file_progress
            self._status_var.set(f"文件模式：正在处理 {i}/{n} 块…（单块可能耗时数秒）")
        elif self.running and self.pipeline is not None:
            p = self.pipeline
            self._stop_btn.state(["!disabled"])
            self._status_var.set(
                "运行中 | 已处理 %d 块\n"
                "单块耗时：当前 %.0f ms | 平均 %.0f ms | 最大 %.0f ms\n"
                "队列：输入 %d/%d | 输出 %d/%d"
                % (
                    p.blocks_processed,
                    p.last_ms, p.avg_ms, p.max_ms,
                    self._in_q.qsize(), QUEUE_MAX,
                    self._out_q.qsize(), QUEUE_MAX,
                )
            )
        elif self._status_msg:
            self._status_var.set(self._status_msg)
            self._status_msg = ""
        self.root.after(250, self._tick)

    # ------------------------------------------------------------------
    def close(self) -> None:
        """关闭窗口：停止流、join 处理线程（后台准备线程为 daemon 由进程回收）。"""
        self.running = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None
        w, self.worker = self.worker, None
        if w is not None:
            w.join(timeout=2)
            if w.is_alive():  # P-RT-005：线程未真退出，延后清理（进程将退出，由 daemon 回收）
                self._stopped_worker = w
                self._pending_reset = True
            elif self.pipeline is not None:
                self.pipeline.vc.reset()
        self.root.destroy()


def sd_default_index(devs, kind: str = "in"):
    """返回设备列表中的默认设备索引（sounddevice.default.device 优先）。

    Args:
        devs: ``enumerate_devices`` 返回的 ``[(idx, name), ...]``。
        kind: ``"in"`` 取默认输入，``"out"`` 取默认输出。
    """
    if not devs:
        return None
    idxs = [i for i, _ in devs]
    try:
        default = _sd.default.device  # (in, out) _InputOutputPair，支持 [0]/[1]
        if isinstance(default, (tuple, list)) or hasattr(default, "__getitem__"):
            idx = default[0] if kind == "in" else default[1]
        else:
            idx = default
        if idx in idxs:
            return idx
    except Exception:  # noqa: BLE001
        pass
    return idxs[0]


def main() -> int:
    """启动 GUI（``python runtime/realtime_gui.py``）。"""
    root = tk.Tk()
    RealtimeGUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())