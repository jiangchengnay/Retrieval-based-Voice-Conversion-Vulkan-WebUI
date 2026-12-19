# -*- coding: utf-8 -*-
"""RVC 实时流式变声引擎（T52，最小可行版）——纯 numpy，零 torch/faiss/librosa 依赖。

对齐 ``infer/rtrvc.py`` 的 RVC 类流式语义（skip_head/return_length/前后文缓存），
但其在 "整块合成 + 窗口裁剪" 层面实现，不依赖 torch 的 Synthesizer infer 的
skip/return_length 参数：

    1. 输入块（16k f32）追加到内部缓冲；不足 ``block_seconds`` 直接返回空。
    2. 处理单位 = **最先到达** 的一个 block（FIFO）+ 前 ``extra_seconds`` 历史
       上下文（hubert 需要上下文帧才有语义）。窗口 = ``extra_seconds`` + 固定
       overlap（``_WIN_OVERLAP_S``=0.3s，P-RT-001）≈ 1.3s = 20800 样本 @16k，
       **长度恒定、不随块长增长**（改动前 = extra + 块长，随块增长）；已处理
       历史尾部保留在 ``self._ctx``（≤ ``extra + overlap − block`` 样本），
       多块喂入按到达顺序各处理一次，输出顺序 = 输入顺序（P-RT-002/003）。
    3. hubert encode → 20ms 帧；f0（rmvpe/pm）→ 10ms 帧；hubert 2× 线性插值
       对齐到 10ms 帧。
    4. 检索混合（可选）→ pitchff 保护掩码 → vits.infer 全量合成 ``[upp·P]``。
    5. 裁剪：只取 "当前块" 对应的输出样本段 ``[start_f0*upp, (start_f0+块帧数)*upp]``，
       多余丢弃 —— 即 rtrvc 的 skip_head / return_length 语义。
    6. 跨块连续性：hubert 特征每块重算**固定长度窗口**（P-RT-001：窗口恒定、
       不随块长增长 → 每块计算量与块长解耦；特征 = 同窗口全窗一次，逐位一致）；
       f0 帧在块衔接处取上一块窗口尾帧（缓存），避免帧对齐跳动；输出段拼接处
       做 64 样本短重叠保持（块头沿用上块尾帧，见 ``_process_one_block``），
       消除 vits 逐块独立合成的激励相位/噪声不连续造成的边界跳变。

输出采样率：**跟随模型**（``synth.cfg.sr``，48k/40k/32k 等任意 RVC 模型）；
无 config 的纯权重模型 cfg 默认 48k，需构造时传 ``model_sr`` 显式指定
（40k/32k 权重无法从结构区分，见 VitsConfig）。
输出长度约定：块长为 160 的倍数时输出**严格**等于 输入样本数 × (sr/16k)。
非 160 倍数块长时输出 = ``floor(n/160)*upp``，与 n×(sr/16k) 的偏差 ≤ 1 帧
（±~0.4%），完全落在任务允许的 ±3% 内。
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from runtime.models.hubert import load_hubert_model
from runtime.models.rmvpe import load_rmvpe
from runtime.models.vits import load_synthesizer
from runtime.nn import interpolate_linear
from runtime.pipeline import Pipeline
from runtime.retrieval import FeatureIndex, load_faiss_index, search_l2

__all__ = ["RealtimeVC"]

_SR_16K = 16000          # hubert / f0 输入采样率（与模型采样率无关）
_HOP = 160               # 10ms 帧移 @16k（f0 / pitch 帧）
_K_SEARCH = 8            # 检索近邻数（与原版一致）
_TAIL_FRAMES = 3         # 跨块 f0 尾帧缓存长度（将被 P0-1 f0 环形缓存取代，暂保留）
# P0-2/3 SOLA 拼接（对齐官方 realtime_gui.py：sola_buffer=40ms、sola_search=10ms）：
#   * return_length = 块帧数 + SOLA 帧 + 搜索帧（vits 多合成 50ms 素材供 SOLA 使用）
#   * SOLA = 归一化互相关（与上块 sola_buffer 在 10ms 搜索窗内找最佳对齐偏移）
#           + sin² 交叉淡化（40ms）拼接，吸收 vits 块边界激励相位/噪声不连续。
#   帧域（10ms/帧）：SOLA 4 帧=40ms、搜索 1 帧=10ms（与官方 zc 语义一致）。
_SOLA_FRAMES = 4         # SOLA 交叉淡化缓冲帧数（40ms @10ms 帧）
_SOLA_SEARCH_FRAMES = 1  # SOLA 搜索窗帧数（10ms）
_HUBERT_LN_EPS = 1e-5    # hubert 整段 LayerNorm eps（调用方约定）
# P-RT-001 固定窗口（增量缓存安全方案）：窗口 = extra + _WIN_OVERLAP_S（恒定），
# 不随块长增长 → hubert/f0 每块计算量与"块长"解耦（仅剩 vits 部分合成随块长）。
# 帧级增量不可行（已实证）：hubert 整段 LN（调用方）＋12 层全窗 attention＋conv 栈
# 第 0 层 GroupNorm（整段时间维归一）；rmvpe 含双向 BiGRU（尾块帧无未来、前暖机
# 需整段）→ 任何"只算新增帧 + 拼接缓存"都与"全窗一次"不一致。固定窗口保证
# 特征 = 同一窗口全窗一次（确定性前向，逐位一致）；与改动前（窗口 = extra +
# 块长，随块增长）的差异仅来自窗口内容不同，见 _diag/gf_rt_incr_cache.md。
_WIN_OVERLAP_S = 0.3
# 环境变量覆盖（测试/调参用）：RVC_RT_WIN_OVERLAP=0.5 时窗口 = extra+0.5s，
# 对 0.5s 块与改动前（窗口=extra+块长）逐位一致（身份验证锚点）。
if os.environ.get("RVC_RT_WIN_OVERLAP"):
    _WIN_OVERLAP_S = float(os.environ.get("RVC_RT_WIN_OVERLAP"))

# 语音活动状态机（GF R4 修复：真正的静音才切片；基础阈值沿 R3 数据依据）。
# R3 静音门成因（_diag/diag_silence.log + _tmp/gf_feat_probe.py，16k f32 块 4000 样本）：
#   vits 对静音/低电平输入产生强音调性合成噪声（"不出声也怪声"）→ 需输入门控；
#   纯静音 RMS=0.00000 → 怪声 out_rms≈988（~1006Hz）；底噪 -50dB RMS=0.00300 →
#   怪声 out_rms≈1736（~195Hz）；真实语音内容 RMS≥0.0071（min；多数≥0.02）。
#   开店阈值 0.004 落在 底噪(0.003) 与 最弱语音(0.0071) 之间，干净区分（两侧 ~1.8× 余量）。
# R4 状态机（修复 R3"语音不许停顿 0.25s 即被切断 → 碎片化/机械停顿感"）：
#   * 静音判定 = 能量 × 持续时间：语音态内单块/连续 ≤_sil_need 块 RMS 低（词间停顿、
#     换气、辅音间隙）**不切断**，只累计；连续低能量块数 ≥ _SIL_BLOCKS（0.75s 真正
#     静音）才进入静音态（跳过合成输出零）。任一块 RMS > 阈值立即回语音态。
#   * 语音态内保持输出连续（短停顿照常合成）→ 一句话不再被切成碎片。
#   * 切换平滑各一次：语音→静音 首块淡出到 0；静音→语音 恢复首块从 0 淡入
#     （48k 覆盖路径同改淡入防吞词头，见 8a）。
#   * 静音期间上下文冻结为进入静音态前的最后语音段尾部（静音不污染模型上下文，
#     恢复后声音正常、词头完整）。
_SIL_CLOSE_THR = 0.004   # RMS（float32 域，≈ -48 dBFS）：判定"低于此=静音候选"
_SIL_BLOCKS = 3          # 进入静音态所需连续低能量块数（默认 3×0.25s=0.75s 真正静音）

# GF R5 自适应噪声地板（修复用户实测：真实麦克风底噪可能 > 0.004（-48dB）→ 底噪被当
# "语音"→ 每块都合成 → 不说话也持续吐怪声；虚拟静音源则静音正常但门阈值不随底噪自适应）。
# 方案（任务"自适应噪声地板"）：
#   * 噪声地板估计：跟踪最近 _FLOOR_N 块输入 RMS 的**低分位数 P10**（_FLOOR_P），作为
#     noise_floor —— 低分位数对瞬时尖峰/语音弱段鲁棒（P10 而不是 min，防单块偶发低点
#     把地板拉太低；取 P10 而非均值/高分位，防语音主体抬高地板）。
#   * 候选门限 _FLOOR_CAND_MAX = 0.05：只有 RMS < 0.05 的块才参与地板估计（静音/底噪
#     块更新、语音块不更新——任务要求"语音段不污染"；≥0.05 必为语音/强信号，直接排除）。
#     自举无死锁：初始阈值 0.004 时，实际底噪 0.02（>0.004 被旧阈值判"语音"而不合成）
#     仍 < 0.05 进 ring → 地板上升 → 阈值自适应越过底噪（初版误判"语音块不更新地板"会
#     死锁：地板永远停在初值 → 改为绝对低电平候选门，见报告 §取舍）。
#   * 动态阈值：thresh = clamp(noise_floor × K, floor_min, 0.05) —— K=3（语音需显著
#     高于底噪才触发合成）；floor_min=0.004（无底噪环境默认行为不变，R3/R4 回归）；
#     上限 0.05 双保险：a) 防持续语音/异常把阈值抬过说话电平（≥0.05 的语音块永不误伤），
#     b) 与候选门一致防估计污染。
#   * 环境变量覆盖：RVC_RT_FLOOR_K（系数，默认 3）／RVC_RT_FLOOR_MIN（下限，默认 0.004）。
#   * 手动覆盖（silence_thresh 显式参数 / RVC_RT_SILENCE_THRESH 环境变量）：关闭自适应，
#     阈值固定为覆盖值，行为与 R3/R4 一致（ring 不更新、地板不漂移）。
_FLOOR_N = 50            # 地板估计窗口块数（50×0.25s ≈ 12.5s 输入）
_FLOOR_P = 0.10          # 低分位数：P10
_FLOOR_CAND_MAX = 0.05   # 候选门限：RMS < 此值才进地板估计（防语音污染 + 自举）
_FLOOR_K = 3.0           # 动态阈值系数（语音需高于底噪 K 倍才触发合成）
_FLOOR_MIN = _SIL_CLOSE_THR  # 动态阈值下限（无底噪环境 = R3/R4 默认阈值）
_FLOOR_THRESH_MAX = 0.05     # 动态阈值上限（防污染 + ≥0.05 语音永不误伤）

# GF G2 瞬态 VAD 过滤（过滤"非语音瞬态"：碗碟/键盘/拍桌/咔哒等宽带噪声）。
# 背景：R5 自适应噪声门已挡掉稳态环境噪声（风扇/隆隆），剩余误触发 =
# 非稳态环境声（RMS > 0.05 的瞬态）。能量法在物理上无法区分"环境瞬态"与
# "语音"，需在能量门之上加轻量频谱/时长辅助（**可开关、低风险**）：
#   * 判定指标（帧级，任务建议 40ms 帧粒度）：把块切成 40ms 帧（640 样本
#     @16k，0.25s 块 = 7 帧），帧"宽带" = 帧过零率（ZCR）≥ 阈值 **且**
#     帧能量 ≥ 0.5×块 RMS。**帧级而非整块 ZCR**：单块级 ZCR 会被瞬态前后
#     的静音段稀释（0.1s 咔哒+0.15s 静音 → 整块 zcr≈0.2 但宽带帧 zcr≈0.5），
#     帧级才能命中"短时宽带"；**能量门防清音帧误伤**（语音 s/sh/f 清音帧
#     ZCR 高但能量低，不计入）。
#   * 规则（保守：宁可把瞬态当噪声、不放语音）：宽带帧数 n_hi——
#     0 < n_hi ≤ _VAD_HI_MAX（3 帧 ≈120ms）→ 非语音瞬态（碗碟/键盘/拍桌/
#     咔哒）：跳过合成、输出零、上下文冻结（_ctx 不推进，不污染模型上下文）、
#     状态机不动（不进入语音态、不累计静音块 → 单块瞬态不触发怪声、不干扰
#     真静音计时）；n_hi > _VAD_HI_MAX（持续宽带 ≥160ms，如持续机器噪声/
#     擦音多的语音）→ 放行正常路径（**持续时长辅助**：瞬时 ≠ 持续）。
#   * 跨块持续辅助：连续 _VAD_TRANSIENT_BLOCKS（默认 2）块均判瞬态 → 放行。
#   * 物理边界（写入 docstring）：人声背景（视频说话声/音乐/生活声）与用户
#     语音在能量/频谱/ZCR 上**无法可靠区分**（同为窄带谐波结构）→ 需 G3
#     人工开关（PTT / 静音锁定）作为可靠解。
#   * 环境变量：RVC_RT_VAD_ZCR（帧级 ZCR 阈值，归一化 0~1，默认 0.35）；
#     RVC_RT_VAD_TRANSIENT=0 关闭瞬态过滤（行为回到 R5/R7）；构造参数
#     vad_zcr_thresh / vad_transient 优先于环境变量。
_VAD_ZCR_THR = 0.35           # 帧级瞬态 ZCR 阈值（归一化；白噪帧≈0.5）
_VAD_FRAME_SAMPLES = 640      # 40ms @16k（任务建议 FFT 40ms 帧粒度）
_VAD_HI_MAX = 3               # 宽带帧数 ≤3（≈120ms）判瞬态；>3（持续≥160ms）放行
_VAD_HI_RATIO = 0.5           # 帧能量 ≥0.5×块 RMS 才算宽带帧（防语音清音帧误伤）
_VAD_TRANSIENT_BLOCKS = 2     # 连续瞬态特征块数 ≥ 此值 → 判"持续宽带"放行

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # projects/rvc-vulkan
_DEFAULT_HUBERT_DIR = str(PROJECT_ROOT / "assets" / "hubert_base")
_DEFAULT_RMVPE_PATH = str(PROJECT_ROOT / "assets" / "rmvpe" / "rmvpe.pt")


def _normalize_for_hubert(x: np.ndarray) -> np.ndarray:
    """hubert 输入预处理：整段 LayerNorm（无仿射，eps=1e-5，biased var）。

    与 ``runtime.pipeline`` 的调用方约定一致（hubert.encode 不自行归一化）。
    """
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean()
    var = x.var()  # ddof=0，与 pipeline 一致
    return ((x - mean) / np.sqrt(var + _HUBERT_LN_EPS)).astype(np.float32)


def _pad_tail(x: np.ndarray, n: int) -> np.ndarray:
    """沿帧维（第 0 维）把 ``x`` 复制尾帧 pad 到长度 ``n``（不足时）。

    1D（f0/pitch 向量）与 2D（[帧, 特征]）均适用。
    """
    x = np.asarray(x)
    if x.shape[0] >= n:
        return x
    pad = n - x.shape[0]
    tail = np.repeat(x[-1:], pad, axis=0)
    return np.concatenate([x, tail], axis=0)


class RealtimeVC:
    """实时流式变声引擎。

    用法::

        vc = RealtimeVC("assets/pretrained_v2/f0G48k.pth")
        while True:
            chunk = mic.read(4000)                 # 16k mono float32
            out = vc.process_chunk(chunk)          # 模型采样率 int16，长度≈输入×sr/16k
            speaker.write(out)

    ``process_chunk`` 一次性传入任意长度（可多块），引擎按 block 循环处理；
    不到一个 block 的输入会暂存在内部缓冲里，积累足够后一次性输出。

    支持任意采样率的 RVC 模型（48k/40k/32k 等：``synth.cfg.sr`` 决定输出
    采样率，``synth.cfg.upp`` 决定每帧输出样本数 sr/100）；输出采样率在
    ``_ensure_models``（首次处理时）后由 ``self.out_sr`` 给出。

    参数:
        model_path: vits 合成器 .pth 权重路径。
        config: ``runtime.native_config.Config``（默认自动创建）。
        model_sr: 可选显式模型采样率（48k/40k/32k 等）。非 None 时覆盖
            ``cfg.sr`` 推断：无 config 的纯权重模型（cfg 默认 48k）必须显式
            指定（如 40k 模型传 40000），同时 ``upp = sr//100`` 一并修正；
            None 时维持现状（有 config 用 ``cfg.sr``，无 config 回退默认
            48k）。
        block_seconds: 处理块时长（默认 0.25s = 4000 样本 @16k；GUI
            runtime/realtime_gui.py 侧默认已加大到 0.5s 并可下拉
            0.25/0.5/0.75/1.0s——GF R6 修复"0.25s 块太细切词/单块耗时超
            块长预算致队列积压"，16k 样本数须为 160 的倍数，四档均满足）。
        extra_seconds: 块前上下文时长（默认 1.0s = 16000 样本，hubert 语义窗口）。
            稳态窗口 = extra + 固定 overlap 0.3s（``_WIN_OVERLAP_S``，P-RT-001），
            长度恒定、不随块长增长。
        f0_method: "rmvpe"（默认）或 "pm"。
        index_rate: 检索混合率 0~1（>0 且 index_path 有效时启用）。
        index_path: FeatureIndex 的 .npz 路径或 faiss .index 路径。
        protect: 清辅音保护（<0.5 时启用 pitchff 掩码，默认 0.33）。
        f0_up_key: 移调半音数（默认 0）。
        silence_thresh: 语音活动状态机的低能量判定阈值（RMS，float32 域）。
            **None（默认）＝自适应模式**：阈值 = clamp(噪声地板×K, floor_min, 0.05)
            （K=3、floor_min=0.004，可用环境变量 RVC_RT_FLOOR_K/RVC_RT_FLOOR_MIN
            覆盖），噪声地板 = 最近 50 块输入 RMS 的 P10（仅 RMS<0.05 的低电平块
            参与估计，语音块不污染；无底噪环境地板≈0 → 阈值=0.004，与固定默认
            行为一致）。块 RMS ≤ 该值视为"低能量静音候选"。仅在连续 ≥
            ``silence_blocks`` 块低能量（真正静音）时才进入静音态并跳过 f0/vits
            合成（输出零数组），消除 vits 对静音/底噪输入的强音调性合成噪声
            （"不出声也怪声"）。**显式传值＝手动覆盖**：阈值固定为该值、关闭
            自适应（行为与 R3/R4 一致）；也可用环境变量
            ``RVC_RT_SILENCE_THRESH`` 覆盖（构造参数优先）。
        silence_blocks: 进入静音态所需的连续低能量块数（默认 3 = 0.75s 真正静音，
            block_seconds=0.25 时）：语音态内更短的停顿（词间/换气/辅音间隙）
            **不切断**，保持语音连贯；连续低能量达到该数后才进入静音态（跳过
            合成输出零，切换淡出/淡入各一次）。也可用环境变量
            ``RVC_RT_SILENCE_BLOCKS`` 覆盖（构造参数优先）。
        vad_transient: 是否启用瞬态 VAD 过滤（GF G2，默认开启）：高能量
            （rms > 当前阈值）但频谱宽带（40ms 帧级 ZCR ≥ ``vad_zcr_thresh``
            且帧能量 ≥ 0.5×块 RMS，宽带帧数 ≤3 ≈120ms）的块判为
            "非语音瞬态"（碗碟/键盘/拍桌/咔哒）→ 跳过合成、输出零、
            上下文冻结；块内宽带帧 >3（持续 ≥160ms）或连续 ≥2 块瞬态特征
            视为"持续宽带信号"放行。**物理边界**：人声背景（视频说话声/
            音乐）与用户语音同为窄带谐波结构，无法用能量/频谱/ZCR 可靠
            区分——此类场景请用 G3 人工开关（PTT / 静音锁定）。
            环境变量 ``RVC_RT_VAD_TRANSIENT=0`` 可关闭。
        vad_zcr_thresh: 瞬态 ZCR 阈值（归一化 0~1，默认 0.35；白噪 ≈0.5、
            语音典型 <0.25）。保守取值：宁可把瞬态当噪声、不放语音。
            环境变量 ``RVC_RT_VAD_ZCR`` 覆盖（构造参数优先）。
        force_mute: 强制静音开关（GF G3，PTT/静音锁定用；默认 False）。
            True 时跳过一切合成、输出零数组（长度契约不变 block_frames×upp）、
            状态机与上下文冻结（恢复时无缝衔接）。属性可在处理线程外赋值
            （GIL 原子 bool，单字节写安全），GUI 处理线程每块读取。
    """

    def __init__(
        self,
        model_path: str,
        config=None,
        block_seconds: float = 0.25,
        extra_seconds: float = 1.0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.0,
        index_path: Optional[str] = None,
        protect: float = 0.33,
        f0_up_key: int = 0,
        model_sr: Optional[int] = None,
        silence_thresh: Optional[float] = None,
        silence_blocks: Optional[int] = None,
        vad_transient: Optional[bool] = None,
        vad_zcr_thresh: Optional[float] = None,
        force_mute: bool = False,
        floor_k: Optional[float] = None,
    ):
        self._model_path = str(model_path)
        if config is None:
            from runtime.native_config import Config

            config = Config()
        self._config = config
        self.block = int(round(block_seconds * _SR_16K))
        self.extra = int(round(extra_seconds * _SR_16K))
        if self.block <= 0 or self.block % _HOP != 0:
            raise ValueError(
                "block_seconds 生成的块长必须为 160 样本的倍数（当前 %d 样本）" % self.block
            )
        if self.extra <= 0:
            raise ValueError("extra_seconds 必须为正")
        if f0_method not in ("rmvpe", "pm", "fcpe"):
            raise ValueError(f"f0_method 仅支持 rmvpe/pm/fcpe，实际 {f0_method!r}")
        self.f0_method = f0_method
        self.index_rate = float(index_rate)
        self.index_path = index_path
        self.protect = float(protect)
        self.f0_up_key = int(f0_up_key)
        self.model_sr = int(model_sr) if model_sr is not None else None
        self.block_frames = self.block // _HOP  # 每块 10ms 帧数
        # P-RT-001 固定窗口：稳态窗口样本数 = extra + _WIN_OVERLAP_S（对齐 160 样本
        # 帧），**不随块长增长**（改动前 = extra + block）。窗口所需前文样本数 =
        # 窗口长 − 块长（块越大所需前文越少）；_ctx 容量取 max(extra, 所需前文)，
        # 保证小块（0.25s）也能凑满固定窗口。
        self.win_overlap = int(round(_WIN_OVERLAP_S * _SR_16K)) // _HOP * _HOP
        self._win_len = self.extra + self.win_overlap
        self._need_ctx = max(self._win_len - self.block, 0)
        self._ctx_cap = max(self.extra, self._need_ctx)
        # 输出采样率（懒加载后由模型 cfg 确定；加载前为 None）
        self.out_sr: Optional[int] = None
        self.upp: Optional[int] = None

        # 输入能量静音门参数（构造参数 > 环境变量 > 内置默认；闭区间判定）。
        # GF R5：None → 自适应模式（阈值随噪声地板动态变化）；显式传值 → 手动覆盖
        # （固定阈值，关闭自适应，行为与 R3/R4 一致）。
        env_thr = os.environ.get("RVC_RT_SILENCE_THRESH")
        if silence_thresh is not None:
            self._sil_close = float(silence_thresh)
        elif env_thr is not None and float(env_thr) > 0:
            self._sil_close = float(env_thr)
        else:
            self._sil_close = None  # 自适应模式
        env_blk = os.environ.get("RVC_RT_SILENCE_BLOCKS")
        if silence_blocks is not None:
            self._sil_need = int(silence_blocks)
        elif env_blk is not None and int(env_blk) > 0:
            self._sil_need = int(env_blk)
        else:
            self._sil_need = _SIL_BLOCKS

        # GF G2 瞬态 VAD 过滤参数（构造参数 > 环境变量 > 内置默认；可开关）。
        # vad_transient=False（或 RVC_RT_VAD_TRANSIENT=0）→ 关闭，行为回到 R5/R7
        #（零回归锚点）；开启时用 ZCR 过滤"高能量+宽带"单块瞬态（见模块注释）。
        if vad_transient is not None:
            self._vad_transient = bool(vad_transient)
        else:
            env_t = os.environ.get("RVC_RT_VAD_TRANSIENT")
            self._vad_transient = env_t != "0"
        if vad_zcr_thresh is not None:
            self._vad_zcr = float(vad_zcr_thresh)
        else:
            env_z = os.environ.get("RVC_RT_VAD_ZCR")
            self._vad_zcr = float(env_z) if env_z is not None else _VAD_ZCR_THR
        self._vad_tblocks = _VAD_TRANSIENT_BLOCKS   # 连续瞬态特征达此值 → 放行
        self._trans_blocks = 0                      # 连续瞬态特征块计数
        # GF G3 强制静音（PTT 松开 / 静音锁定）：True → 跳过合成、输出零。
        # 由 GUI 处理线程赋值（GIL 原子 bool），引擎单线程内每块读取无竞争。
        self.force_mute = bool(force_mute)

        # 自适应噪声地板状态（GF R5；手动覆盖模式不启用）：噪声地板 = 最近
        # _FLOOR_N 块低电平候选（RMS<_FLOOR_CAND_MAX）的 P10；当前生效阈值
        # _sil_thr_cur 在 _process_one_block 每块更新（自适应）或固定（覆盖）。
        # GF G3：floor_k 构造参数（GUI 灵敏度档透传）> 环境变量 > 内置默认 3。
        if floor_k is not None:
            self._floor_k = float(floor_k)
        else:
            self._floor_k = float(os.environ.get("RVC_RT_FLOOR_K") or _FLOOR_K)
        self._floor_min = float(os.environ.get("RVC_RT_FLOOR_MIN") or _FLOOR_MIN)
        self._floor_ring: deque = deque(maxlen=_FLOOR_N)
        self._floor = self._floor_min      # 当前噪声地板估计（初始 = 下限）
        self._sil_thr_cur = (
            self._sil_close if self._sil_close is not None else self._floor_min
        )  # 当前生效阈值：手动覆盖 → 覆盖值；自适应 → 下限（每块随地板更新）

        # 模型懒加载
        self._synth = None
        self._pipe = None
        self._hubert = None
        self._rmvpe = None
        self._index_vectors = None

        # 流式状态
        self._buf = np.zeros(0, dtype=np.float32)          # 16k 未处理输入缓冲（按到达顺序）
        self._ctx = np.zeros(0, dtype=np.float32)          # 已处理历史尾部（≤ extra 样本，作上下文；P-RT-002）
        self._prev_tail_pitch = None                       # 上一块窗口尾帧 f0 coarse
        self._prev_tail_pitchf = None                      # 上一块窗口尾帧 f0 bak(Hz)
        # P0-1 f0 跨块环形缓存（对齐官方 rtrvc.py cache_pitch 1024 帧）：
        #   每块只对"窗口尾部 block+800 样本"做增量 f0 提取，结果填缓存尾部
        #   （丢头 3 尾 1），缓存整体左移 shift=块帧数，旧帧滚动继承 →
        #   f0 逐帧唯一、跨块天然连续（替代原"整窗重算+3 帧尾帧覆盖"）。
        self._cache_pitch = np.zeros(1024, dtype=np.int32)      # [1024] 10ms 帧
        self._cache_pitchf = np.zeros(1024, dtype=np.float32)   # [1024] f32
        self._prev_out_tail = None                         # 上一块输出段尾帧（语音→静音淡出用）
        self._sola_buffer = None                           # P0-2：上一块输出尾 SOLA 缓冲（float32，长 sola_n）
        self._sil_blocks = 0                          # 语音态内连续低能量块计数（达到 _sil_need 进静音态）
        self._sil_active = False                       # 语音活动状态机：False=语音态，True=静音态（跳过合成）
        self._seg_had_speech = False                   # 本语音段是否已输出过语音（段首静音不合成防怪声；词间停顿照常合成）
        self.sil_enter_count = 0                       # 语音→静音 切换次数（诊断统计）
        self.sil_exit_count = 0                        # 静音→语音 切换次数（诊断统计）

        # 统计（性能自测用）
        self.processed_blocks = 0

    # ------------------------------------------------------------------
    # 静音门生效值只读镜像（GF 静音门 GUI 控件回显/测试用；合并规则：
    # 显式参数 > 环境变量 > 内置默认，见 __init__ 的 _sil_close/_sil_need）
    # ------------------------------------------------------------------
    @property
    def silence_thresh(self) -> float:
        """**当前生效**的低能量静音阈值（RMS）：块 RMS ≤ 此值视为"静音候选"。

        自适应模式（未显式传 silence_thresh）下随噪声地板动态变化
        （clamp(noise_floor×K, floor_min, 0.05)），初始 = floor_min（0.004），
        无底噪环境下恒为 0.004 → 与 R3/R4 固定默认行为一致。
        """
        return self._sil_thr_cur

    @property
    def silence_thresh_override(self) -> Optional[float]:
        """手动覆盖阈值（None=自适应模式，阈值随噪声地板动态变化）。"""
        return self._sil_close

    @property
    def noise_floor(self) -> float:
        """当前噪声地板估计（RMS）：最近 50 块低电平候选（RMS<0.05）的 P10。

        自适应模式唯一数据源（GUI/测试可见）；手动覆盖模式下恒为初值
        ``floor_min``（不更新）。无底噪环境（零输入）地板收敛到 ≈0。
        """
        return self._floor

    @property
    def floor_k(self) -> float:
        """动态阈值系数 K（语音需高于底噪 K 倍才触发合成；RVC_RT_FLOOR_K 覆盖）。"""
        return self._floor_k

    @property
    def floor_min(self) -> float:
        """动态阈值下限（无底噪环境默认阈值；RVC_RT_FLOOR_MIN 覆盖）。"""
        return self._floor_min

    @property
    def silence_blocks(self) -> int:
        """生效的进入静音态所需连续低能量块数（真正静音时长 = 块数 × block_seconds）。"""
        return self._sil_need

    @property
    def transient_filter(self) -> bool:
        """瞬态 VAD 过滤是否启用（GF G2；False → 行为与 R5/R7 一致）。"""
        return self._vad_transient

    @property
    def vad_zcr_thresh(self) -> float:
        """瞬态 ZCR 阈值（归一化 0~1；rms>阈值 且 ZCR≥此值 → 判非语音瞬态）。"""
        return self._vad_zcr

    # ------------------------------------------------------------------
    # 模型初始化（懒加载）
    # ------------------------------------------------------------------
    def _ensure_models(self):
        """首次调用时加载 hubert / rmvpe / vits / 索引（均为进程级懒加载缓存）。

        输出采样率跟随模型：``self.out_sr = synth.cfg.sr``、``self.upp =
        synth.cfg.upp``（48k=480 / 40k=400 / 32k=320，任意 RVC 采样率均支持；
        构造时传 ``model_sr`` 则覆盖为显式值，``upp = sr//100``）。
        """
        if self._synth is not None:
            return
        self._synth = load_synthesizer(self._model_path)
        if self.model_sr is not None and int(self._synth.cfg.sr) != self.model_sr:
            # 显式采样率覆盖：cfg 推断与 model_sr 不一致（无 config 模型 cfg
            # 默认 48k，40k/32k 纯权重无法区分）。绕开 load_synthesizer 的
            # path 缓存独立构造（VitsConfig(sr=...) 会同时修正 cfg.sr/upp），
            # 不污染共享缓存实例的 cfg（同 path 混用 sr 的其它实例不受影响）。
            from runtime.models.vits import SynthesizerTrn  # noqa: PLC0415

            self._synth = SynthesizerTrn(self._model_path, sr=self.model_sr)
        if self.model_sr is not None:
            self.out_sr = int(self.model_sr)       # 显式覆盖的模型输出采样率
            self.upp = int(self.model_sr) // 100   # 每帧输出样本数（sr/100）
        else:
            self.out_sr = int(self._synth.cfg.sr)     # 模型输出采样率（跟随模型）
            self.upp = int(self._synth.cfg.upp)       # 每帧输出样本数（sr/100）
        self._pipe = Pipeline(self.out_sr, self._config)
        self._version = 2 if self._synth.cfg.phone_dim == 768 else 1
        self._hubert = load_hubert_model(_DEFAULT_HUBERT_DIR)
        if self.f0_method == "rmvpe":
            self._rmvpe = load_rmvpe(_DEFAULT_RMVPE_PATH)  # 与 pipeline 共享缓存
        if self.index_rate != 0:
            self._index_vectors = self._resolve_index()

    def _resolve_index(self):
        """解析索引为 ``[N, D]`` 向量矩阵；无效时抛清晰错误。"""
        path = str(self.index_path or "").strip()
        if path and (
            (path.lower().endswith(".npz") and not path.lower().endswith("trained.npz"))
            or path.lower().endswith(".index")
        ):
            if not Path(path).is_file():
                raise ValueError("index_path 不存在: %s" % path)
            try:
                idx = FeatureIndex.load(path)
            except Exception:  # noqa: BLE001  # 可能是 faiss 二进制 .index
                idx = load_faiss_index(path)
            if idx.ntotal <= 0:
                raise ValueError("索引为空: %s" % path)
            return np.asarray(idx.reconstruct_n(0, idx.ntotal), dtype=np.float32)
        if isinstance(self.index_path, FeatureIndex) and self.index_path.ntotal > 0:
            return np.asarray(self.index_path.reconstruct_n(0, self.index_path.ntotal),
                              dtype=np.float32)
        raise ValueError(
            "index_rate=%s > 0 但未提供有效索引（index_path=%r）："
            "请传 .npz 或 faiss .index 路径，或设 index_rate=0"
            % (self.index_rate, self.index_path)
        )

    # ------------------------------------------------------------------
    # 流式入口
    # ------------------------------------------------------------------
    def process_chunk(self, chunk16k: np.ndarray) -> np.ndarray:
        """处理一"任意长度"的 16k 单声道 float32 输入块。

        返回模型采样率 int16 输出（长度 ≈ 输入样本数 × out_sr/16k，即 48k
        模型 ×3、40k 模型 ×2.5、32k 模型 ×2；非 160 倍数块长允许 ±3% 偏差，
        见模块 docstring）。输入不足一个 block 时返回空 int16 数组。
        输出采样率见 ``self.out_sr``（首次处理后确定）。
        """
        chunk = np.asarray(chunk16k, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return np.zeros(0, dtype=np.int16)
        self._buf = np.concatenate([self._buf, chunk])
        self._ensure_models()
        if self._buf.size < self.block:
            return np.zeros(0, dtype=np.int16)
        outs = []
        while self._buf.size >= self.block:
            outs.append(self._process_one_block())
        if len(outs) == 1:
            return outs[0]
        return np.concatenate(outs)

    # ------------------------------------------------------------------
    # 单块处理
    # ------------------------------------------------------------------
    def _process_one_block(self) -> np.ndarray:
        """处理缓冲中最先到达的一个 block，返回该 block 对应的 int16 输出段。

        缓冲语义（P-RT-002/003 修复，处理段与丢弃段方向一致，首部先行）：
        - ``self._ctx``：已处理历史尾部（≤ extra 样本），作为本块的上下文，
          修复 P-RT-002（extra_seconds 真正生效，不再恒等于一块）。
        - ``self._buf``：未处理输入（按到达顺序）。本块 = buf 首部 block
          样本（FIFO）；多块喂入时每块恰好处理一次、输出顺序 = 输入顺序，
          修复 P-RT-003（不再"处理尾部块、丢弃首部块"导致重复/丢失）。
        - 窗口 = ctx 尾部（固定长度 _need_ctx = extra + overlap − block）+ 本块；
          ``start_f0``/``need`` 对齐窗口内帧号，P 收敛到 need（P-RT-001：窗口
          长度恒定 → hubert/f0 每块计算量恒定；vits 部分合成只算本块对应段 +
          dec 边界上下文，量化见 _diag/vk03_latency.md 与 _diag/gf_rt_incr_cache.md）。
        """
        block = self.block
        buf = self._buf
        if buf.size < block:  # 内部不变量保护（process_chunk 的 while 已保证）
            raise ValueError("内部不变量被破坏：_buf 不足一个 block")
        need_ctx = self._need_ctx
        # 窗口 = 固定长度前文（_need_ctx 样本，稳态窗口长 = extra + _WIN_OVERLAP_S）
        #        + 本块（buf 首部 block，最先到达）。
        # P-RT-001（增量缓存安全方案）：窗口长度**恒定**、不随块长增长 —— 每块
        # hubert/f0 计算量恒定（与块长解耦）；特征 = "同一窗口全窗一次"的结果
        # （确定性前向，逐位一致）。改动前窗口 = extra + block（随块长增长，
        # 0.5s 块 1.5s → 1.0s 块 2.0s），见 _diag/gf_rt_incr_cache.md。
        ctx_tail = self._ctx[-need_ctx:] if self._ctx.size > need_ctx else self._ctx
        # GF D3b：窗口前文不足（首块 / 静音与 PTT 恢复后 _ctx 为空或不足）时前置补零，
        # 使窗口达到设计长度 need_ctx + block → hubert/f0 特征完整，首块/恢复块也能正常
        # 合成（否则窗口短于设计长度 → need > 可用帧 → 输出静音：PTT 按住/恢复说话前
        # 0.25-0.5s 无声）。
        if ctx_tail.size < need_ctx:
            ctx_tail = np.concatenate(
                [np.zeros(need_ctx - ctx_tail.size, dtype=self._buf.dtype), ctx_tail]
            )
        win = np.concatenate([ctx_tail, buf[:block]])
        # 块在窗口内的起始样本偏移（= 窗口内属于"本块"之前的部分，稳态 = _need_ctx）
        block_off = win.size - block
        start_f0 = block_off // _HOP
        # P0-3：need 含 SOLA 输出余量（块 + 40ms 淡化 + 10ms 搜索）→ vits 多合成
        # 素材帧，供 P0-2 SOLA 使用（对齐官方 realtime_gui.py return_length 语义）。
        need = start_f0 + self.block_frames + _SOLA_FRAMES + _SOLA_SEARCH_FRAMES

        # -- 0) 语音活动状态机（GF R4：能量 × 持续时间判"真正静音"才切片，
        #       修复 R3"词间/字间短停顿被当静音切断 → 碎片化/机械停顿感"）--
        #   两态：
        #   * 语音态（self._sil_active == False）：正常合成。单块/连续 ≤_sil_need-1
        #     块 RMS 低（词间停顿、换气、辅音间隙）只累计 self._sil_blocks，
        #     **不切断**，保持语音连贯（输出连续、无机械停顿）。其中：
        #     - 若本语音段尚未输出过语音（_seg_had_speech == False，如录音
        #       开头的引导静音/段首静音），低能量块**不合成**、输出零（防
        #       vits 对静音输入吐怪声，保持 R3 静音怪声修复成果）；
        #     - 若已输出过语音（词间/字间停顿），低能量块照常走合成路径
        #       （窗口含语音上下文，停顿处自然弱化，保持语音连贯）。
        #   * 静音态（self._sil_active == True）：仅当语音态内连续低能量块数
        #     ≥ self._sil_need（默认 3 = 0.75s 真正静音；环境变量
        #     RVC_RT_SILENCE_BLOCKS / 参数 silence_blocks 覆盖）才进入。
        #     跳过 f0/vits 合成（消除 R3 已解决的静音怪声、省算力）、输出零数组
        #     （长度契约不变 block_frames × upp）；**上下文冻结**：_ctx 保持
        #     为进入静音态前的最后语音段尾部（静音输入不进上下文 → 恢复时模型
        #     上下文不被长时间静音污染，"恢复后声音很怪"不再发生，词头完整）；
        #     _buf 照常前移。任一块 RMS ≥ 阈值立即回语音态（开口音头不被吞）。
        #   切换平滑各只做一次：语音→静音 的进入块把上一输出尾帧交叉淡化到 0
        #     （淡出，吸收语音尾音、无爆音）；静音→语音 的恢复块 _prev_out_tail
        #     为 0，8a 交叉淡化即从 0 淡入（48k 覆盖路径同改淡入，见 8a）。
        #     静音态内部不逐块淡入淡出。
        #   阈值：R3/R4 固定 0.004（距底噪 0.003 与最弱语音 0.0071 各 ~1.8× 余量）；
        #   GF R5 起默认**自适应**：thresh = clamp(noise_floor×K, floor_min, 0.05)，
        #   噪声地板 = 最近 50 块低电平候选（RMS<0.05）的 P10（见下 0.5 节）。
        # -- 0.0) 强制静音（GF G3：PTT 松开 / 静音锁定）--
        #   PTT inactive（松开）或静音锁定时 force_mute=True → 跳过一切合成、
        #   输出零（长度契约不变 = block_frames × upp）、状态机/上下文/地板估计
        #   全部冻结（恢复时从冻结点无缝衔接；静音输入不进 _ctx 不污染模型）。
        #   _buf 照常 FIFO 前移。零额外算力（连 RMS 都不算）。
        if self.force_mute:
            out16 = np.zeros(self.block_frames * self.upp, dtype=np.int16)
            self._buf = buf[block:]
            self._prev_out_tail = np.zeros(
                max(16, int(round(64 * self.upp / 480))), dtype=np.int16
            )
            self._sola_buffer = np.zeros(
                _SOLA_FRAMES * self.upp, dtype=np.float32
            )
            self.processed_blocks += 1
            return out16

        cur = buf[:block]
        cur_rms = float(np.sqrt(np.mean(np.square(cur))) if cur.size else 0.0)

        # -- 0.5) 噪声地板自适应更新（GF R5）＋ 当前生效阈值计算 --
        #   候选规则：仅 RMS < _FLOOR_CAND_MAX(0.05) 的块参与估计（静音/底噪块更新、
        #   语音块不更新 → "语音段不污染"；同时天然自举：实际底噪 0.02 > 初始阈值
        #   0.004 也能进 ring，地板可上升，无"鸡生蛋"死锁）。地板 = ring 的 P10
        #   （低分位数：抗单块偶发低点把地板拉太低、抗语音弱段抬高地板）。
        #   手动覆盖模式（_sil_close 非 None）不更新地板（行为与 R3/R4 逐位一致）。
        #   语音态/静音态**每块都执行**本更新与判定——静音态开销 = 一次 4000 样本
        #   RMS（~1µs）＋ P10 排序（50 元素），不调用 hubert/f0/vits（R3 已跳过
        #   合成，"切片继续"仅剩轻量判定，可接受，见报告 §静音态开销）。
        if self._sil_close is None and cur_rms < _FLOOR_CAND_MAX:
            self._floor_ring.append(cur_rms)
            arr = np.asarray(self._floor_ring, dtype=np.float32)
            arr = arr[np.isfinite(arr)]  # 防 NaN 输入污染估计
            self._floor = (
                float(np.quantile(arr, _FLOOR_P)) if arr.size else self._floor_min
            )
        if self._sil_close is not None:
            self._sil_thr_cur = self._sil_close          # 手动覆盖：固定阈值
        else:
            self._sil_thr_cur = min(
                max(self._floor * self._floor_k, self._floor_min),
                _FLOOR_THRESH_MAX,
            )
        low = cur_rms <= self._sil_thr_cur

        # -- 0.7) 瞬态 VAD 过滤（GF G2：高能量 + 高 ZCR → 非语音瞬态）--
        #   仅评估"能量够语音"（not low）的块：低能量块仍走原始静音门逻辑
        #   （瞬态过滤不改变静音判定）。帧级判定（40ms 帧 = 640 样本 @16k，
        #   0.25s 块 = 7 帧）：帧"宽带" = 帧 ZCR ≥ 阈值 且 帧能量 ≥ 0.5×块 RMS
        #   （高 ZCR 但低能量的语音清音帧不计 → 不误伤 s/sh/f）。
        #   瞬态块行为：输出零、跳过合成、上下文冻结（_ctx 不推进）、状态机
        #   不动（不进入语音态、不累计静音块、不重置 _sil_blocks）→ 单块咔哒
        #   既不触发怪声合成、也不干扰"真静音→静音态"的计时。
        #   持续时长辅助（两处）：a) 块内宽带帧数 > _VAD_HI_MAX（≥160ms
        #   持续宽带）→ 放行；b) 连续 _vad_tblocks（默认 2）块均判瞬态 →
        #   放行（瞬时 ≠ 持续，避免把持续机器噪声/擦音多的语音全拦）。
        if (not low) and self._vad_transient and cur.size > 1:
            n_hi = 0
            fr = _VAD_FRAME_SAMPLES
            for s in range(0, cur.size, fr):
                f = cur[s:s + fr]
                if f.size < 2:
                    continue
                zf = float(np.count_nonzero(f[1:] * f[:-1] < 0) / (f.size - 1))
                rf = float(np.sqrt(np.mean(np.square(f))))
                if zf >= self._vad_zcr and rf >= _VAD_HI_RATIO * cur_rms:
                    n_hi += 1
            if 0 < n_hi <= _VAD_HI_MAX:
                self._trans_blocks += 1
                if self._trans_blocks < self._vad_tblocks:
                    out16 = np.zeros(self.block_frames * self.upp, dtype=np.int16)
                    self._buf = buf[block:]
                    self._prev_out_tail = np.zeros(
                        max(16, int(round(64 * self.upp / 480))), dtype=np.int16
                    )
                    self._sola_buffer = np.zeros(
                        _SOLA_FRAMES * self.upp, dtype=np.float32
                    )
                    self.processed_blocks += 1
                    return out16
                # 连续多块瞬态特征：判持续宽带，放行（落到正常合成路径）
            else:
                self._trans_blocks = 0
        else:
            self._trans_blocks = 0

        if self._sil_active:
            if low:
                # 静音态中持续静音：输出零；_ctx 冻结（最后语音段尾部）、buf 前移
                out16 = np.zeros(self.block_frames * self.upp, dtype=np.int16)
                self._buf = buf[block:]
                self._prev_out_tail = np.zeros(
                    max(16, int(round(64 * self.upp / 480))), dtype=np.int16
                )
                self._sola_buffer = np.zeros(
                    _SOLA_FRAMES * self.upp, dtype=np.float32
                )
                self.processed_blocks += 1
                return out16
            # 静音→语音：任一块 RMS ≥ 阈值立即恢复合成（_ctx 保持进入静音前
            #   的语音段尾部；f0 跨块缓存未 reset → 恢复块词头完整、无缝衔接）。
            #   淡入由 8a 对零 prev_out_tail 的交叉淡化完成（仅此一次）。
            self._sil_active = False
            self._sil_blocks = 0
            self.sil_exit_count += 1
        else:
            if low:
                self._sil_blocks += 1
                if self._sil_blocks >= self._sil_need:
                    # 语音→静音：连续低能量达"真正静音"时长 → 进入静音态。
                    #   本块（静音态首块）做一次淡出：上块输出尾帧交叉淡化到 0。
                    out_len = self.block_frames * self.upp
                    n_fade = max(16, int(round(64 * self.upp / 480)))
                    self._sil_active = True
                    self._seg_had_speech = False  # 新语音段开始（恢复后重新累计）
                    self.sil_enter_count += 1
                    if (
                        self._prev_out_tail is not None
                        and self._prev_out_tail.size > 0
                        and self._prev_out_tail.any()
                    ):
                        n = min(n_fade, out_len)
                        ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)
                        tail = self._prev_out_tail[:n].astype(np.float32)
                        out16 = np.zeros(out_len, dtype=np.int16)
                        out16[:n] = (tail * ramp).astype(np.int16)
                    else:
                        out16 = np.zeros(out_len, dtype=np.int16)
                    self._buf = buf[block:]
                    # 上下文冻结：静音输入不进 _ctx，保留进入静音态前的语音段尾部
                    self._prev_out_tail = np.zeros(n_fade, dtype=np.int16)
                    self._sola_buffer = np.zeros(
                        _SOLA_FRAMES * self.upp, dtype=np.float32
                    )
                    self.processed_blocks += 1
                    return out16
                if not self._seg_had_speech:
                    # 段首静音（本语音段尚未出过语音）：不合成（防 vits 静音
                    #   怪声，保持 R3 成果），输出零；计数已在上面累计
                    out16 = np.zeros(self.block_frames * self.upp, dtype=np.int16)
                    self._buf = buf[block:]
                    self._prev_out_tail = np.zeros(
                        max(16, int(round(64 * self.upp / 480))), dtype=np.int16
                    )
                    self._sola_buffer = np.zeros(
                        _SOLA_FRAMES * self.upp, dtype=np.float32
                    )
                    self.processed_blocks += 1
                    return out16
                # 语音态内短停顿（本语音段已出过语音）：照常合成（保持连贯）
            else:
                self._sil_blocks = 0
                self._seg_had_speech = True  # 出过语音：后续停顿走合成不切断
        # 落到下方正常合成路径（语音态块 / 语音态内停顿块 / 静音→语音 恢复块）

        # -- 1) hubert 特征（20ms 帧）--
        feats = self._hubert.encode(
            _normalize_for_hubert(win)[None, :], version=self._version
        )[0]  # [L, D]
        feats0 = feats.copy() if self.protect < 0.5 else None  # 保护用原始特征备份

        # -- 2) f0（10ms 帧）：整窗提取（P0-1 增量缓存已定案不可行——见模块注释与
        #       03-实时问题追踪.md §8：官方增量缓存依赖 vits TextEncoder skip_head
        #       截断（前文 f0 不参与注意力、f0=0 无影响）；我们 vits 部分合成为
        #       TextEncoder 全量编码（对齐离线语义），增量缓存预热期前文 f0=0
        #       污染注意力 → 每块 start_f0 处音高跳变（边界 diff 74% 复现）。
        #       整窗重算前文 f0 真实 → 无此问题。P0-1 收益仅为 f0 算力节省，
        #       非用户问题根因，回退保持）
        coarse, pitchf = self._pipe.get_f0(
            win, win.size // _HOP, self.f0_up_key, self.f0_method
        )
        coarse = np.asarray(coarse, dtype=np.int32).reshape(-1)
        pitchf = np.asarray(pitchf, dtype=np.float32).reshape(-1)

        # -- 3) 检索混合（20ms 帧，与 pipeline.vc 一致：检索在插值前，用原始帧）--
        if self._index_vectors is not None:
            npy = np.asarray(feats, dtype=np.float32)  # [L, D]
            score, ix = search_l2(npy, self._index_vectors, k=_K_SEARCH)
            weight = np.square(1.0 / np.maximum(score, 1e-6))
            weight /= weight.sum(axis=1, keepdims=True)
            valid = ix >= 0
            blended = np.zeros_like(npy)
            rows = np.arange(npy.shape[0])
            for r in np.where(valid[:, 0])[0]:
                blended[r] = weight[r, valid[r]] @ self._index_vectors[ix[r, valid[r]]]
            feats = blended * self.index_rate + feats * (1.0 - self.index_rate)

        # -- 4) hubert 2× 插值到 10ms 帧，并 pad 到尾帧到合成长度 P --
        feats2 = interpolate_linear(feats[None].transpose(0, 2, 1), scale_factor=2)
        feats2 = feats2.transpose(0, 2, 1)[0]  # [2L, D]
        if feats0 is not None:
            feats0 = interpolate_linear(feats0[None].transpose(0, 2, 1), scale_factor=2)
            feats0 = feats0.transpose(0, 2, 1)[0]
        P = max(feats2.shape[0], coarse.size, need)
        feats2 = _pad_tail(feats2, P)
        coarse = _pad_tail(coarse, P)
        pitchf = _pad_tail(pitchf, P)
        if feats0 is not None:
            feats0 = _pad_tail(feats0, P)

        # -- 5) pitchff 保护掩码（protect < 0.5 时，同 pipeline.vc）--
        if feats0 is not None:
            pitchff = pitchf.copy()
            pitchff[pitchf > 0] = 1.0
            pitchff[pitchf < 1] = self.protect
            feats2 = feats2 * pitchff[:, None] + feats0 * (1.0 - pitchff[:, None])

        # -- 6) 跨块 f0 连续性：块衔接处取上一块窗口尾帧（避免帧对齐跳动）--
        n_tail = min(_TAIL_FRAMES, P - start_f0)
        if self._prev_tail_pitch is not None and n_tail > 0:
            coarse[start_f0:start_f0 + n_tail] = self._prev_tail_pitch[:n_tail]
            pitchf[start_f0:start_f0 + n_tail] = self._prev_tail_pitchf[:n_tail]
        self._prev_tail_pitch = coarse[-_TAIL_FRAMES:].copy()
        self._prev_tail_pitchf = pitchf[-_TAIL_FRAMES:].copy()

        # -- 7) vits 部分合成（skip_head/return_length）：只合成本块对应段 +
        #       SOLA 输出余量（P0-3），避免全窗口合成的 ~70% 浪费（T52 优化，
        #       vits.py 06bfb6b）。return_length = 块帧 + _SOLA_FRAMES +
        #       _SOLA_SEARCH_FRAMES（对齐官方 realtime_gui.py：块 + 40ms 淡化
        #       缓冲 + 10ms 搜索窗）——多合成的素材帧供 8a SOLA 使用。
        phone = np.asarray(feats2, dtype=np.float32)[None]            # [1, P, D]
        pitch = np.asarray(coarse, dtype=np.int64)[None]              # [1, P]
        nsff0 = np.asarray(pitchf, dtype=np.float32)[None]            # [1, P]
        sid = np.asarray([0], dtype=np.int64)                         # 固定单说话人
        ret_len = self.block_frames + _SOLA_FRAMES + _SOLA_SEARCH_FRAMES
        synth = self._synth.infer(
            phone, pitch, nsff0, sid,
            skip_head=start_f0, return_length=ret_len,
        )[0, 0]                                                       # [ret_len*upp] f32
        block_out = self.block_frames * self.upp                      # 本块输出样本数
        sola_n = _SOLA_FRAMES * self.upp                              # 40ms 淡化样本
        search_n = _SOLA_SEARCH_FRAMES * self.upp                     # 10ms 搜索样本
        # -- 8a) SOLA 拼接（P0-2，对齐官方 realtime_gui.py L992-1016 / DDSP-SVC）--
        #   背景：每块 vits 独立合成（激励相位从窗口起点重新累积、噪声独立
        #   生成），块边界两侧波形因激励/噪声不连续而跳变。原实现（T52-07651c6
        #   前的固定 64 样本交叉淡化 / 48k 覆盖）窗短（1.3ms）且无对齐搜索，
        #   只能部分吸收相位不连续 → 边界"重复音节/气泡感"（P-RT-020）。
        #   SOLA：对"上一块输出尾 40ms（sola_buffer）"与"本块合成段开头
        #   40+10ms"做归一化互相关，在 10ms 搜索窗内找最佳对齐偏移（argmax），
        #   再以 sin² 交叉淡化 40ms 无缝衔接 —— 从根上吸收激励相位不连续。
        #   素材来源：vits 多合成的 ret_len−block_frames 帧（P0-3）。
        #   首块（_sola_buffer=None）或静音态（缓冲冻结为语音尾）正常衔接。
        _SOLA_EPS = 1e-8
        if self._sola_buffer is not None and self._sola_buffer.size == sola_n:
            conv_in = synth[: sola_n + search_n]                       # 本块段开头 50ms
            cor_nom = np.correlate(conv_in, self._sola_buffer, "valid")
            cor_den = np.sqrt(
                np.correlate(conv_in * conv_in,
                             np.ones(sola_n, dtype=np.float32), "valid")
                + _SOLA_EPS
            )
            sola_offset = int(np.argmax(cor_nom / cor_den))           # 0..search_n
            # 对齐后块段：官方语序为"裁剪偏移后取 [0, block_out)" + 前
            # sola_n 与 sola_buffer（上块尾 40ms）交叉淡化。
            seg = synth[sola_offset: sola_offset + block_out].copy()
            n = min(sola_n, block_out)
            ramp = (np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n,
                                                     dtype=np.float32)) ** 2)
            seg[:n] = seg[:n] * ramp + self._sola_buffer[:n] * (1.0 - ramp)
            # 更新 SOLA 缓冲（官方：裁剪后坐标 [block_frame, block_frame+sola)，
            #   即原始 synth 的 [sola_offset+block_out, +sola_n) —— 块后 40ms 素材）
            new_tail = synth[sola_offset + block_out:
                             sola_offset + block_out + sola_n].copy()
        else:
            seg = synth[:block_out].copy()
            new_tail = synth[block_out: block_out + sola_n].copy()
            if new_tail.size < sola_n:                                # 尾部兜底
                new_tail = np.pad(new_tail, (0, sola_n - new_tail.size))
        self._sola_buffer = new_tail
        out16 = np.clip(seg, -1.0, 1.0)
        out16 = (out16 * 32767.0).astype(np.int16)
        # 尾帧保留（供语音→静音切换块的淡出用，GF R4；SOLA 拼接不再用此值）
        _SPLICE_NSAMP = max(16, int(round(64 * self.upp / 480)))
        self._prev_out_tail = out16[-_SPLICE_NSAMP:].copy()

        # -- 8b) 缓冲前移：丢弃已处理的"最先到达"块（FIFO，P-RT-003）；
        #       上下文更新为 (旧 ctx + 本块) 尾部 _ctx_cap 样本
        #       （P-RT-002：≥ extra；P-RT-001 固定窗口下小块所需前文可达
        #       extra+overlap−block，故容量取 max(extra, _need_ctx)）--
        merged = np.concatenate([self._ctx, buf[:block]])
        self._ctx = merged[-self._ctx_cap:] if merged.size > self._ctx_cap else merged
        self._buf = buf[block:]
        self.processed_blocks += 1
        return out16

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """清空输入缓冲、上下文与跨块 f0 缓存（模型保持加载）。"""
        self._buf = np.zeros(0, dtype=np.float32)
        self._ctx = np.zeros(0, dtype=np.float32)
        self._prev_tail_pitch = None
        self._prev_tail_pitchf = None
        self._prev_out_tail = None
        self._sola_buffer = None                      # P0-2 SOLA 缓冲重置（首块语义）
        self._sil_blocks = 0
        self._sil_active = False
        self._seg_had_speech = False
        self.sil_enter_count = 0
        self.sil_exit_count = 0
        self.processed_blocks = 0
        # GF R5：自适应噪声地板重置（ring 清空、地板回到下限、当前阈值回到下限）
        self._floor_ring.clear()
        self._floor = self._floor_min
        self._sil_thr_cur = self._floor_min
        # GF G2：连续瞬态特征计数重置（force_mute 是外部控制信号，reset 不清，
        # PTT/静音锁定状态在停止后保持不变，下次「开始」由 GUI 重新同步）
        self._trans_blocks = 0

    # ------------------------------------------------------------------
    def buffered_seconds(self) -> float:
        """当前内部缓冲的输入时长（秒@16k），调试用。"""
        return self._buf.size / _SR_16K