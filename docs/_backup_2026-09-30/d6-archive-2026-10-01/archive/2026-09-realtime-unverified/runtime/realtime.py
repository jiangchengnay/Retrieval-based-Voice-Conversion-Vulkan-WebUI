# -*- coding: utf-8 -*-
"""RVC 实时流式变声引擎（重写 v2，对齐 docs/参考/06-实时流式推理规格.md）。

用法::

    vc = RealtimeVC("assets/weights/gan1_e50_s4100.pth")   # 默认块长 1.0s
    while True:
        chunk = mic.read(16000)             # 16k mono float32
        out = vc.process_chunk(chunk)       # 模型采样率 int16（长度 = 输入×sr/16k）
        speaker.write(out)

``process_chunk`` 每次传入任意长度（16k 采样率），引擎在内部缓冲并按 block
循环处理；不足一个 block 的输入暂存，积累足够后一次性输出。输出采样率由
模型决定（48k/40k/32k 等：``out_sr = synth.cfg.sr``、每帧输出样本数
``upp = sr//100``），并在首次处理后可由 ``vc.out_sr`` 查询。

机制清单（全部沿用旧实现已验证结论，见
docs/archive/2026-09-realtime-deprecated/runtime/realtime.py 与规格 §2.1）：
  * 固定窗口（P-RT-001）：窗口长 = extra + 0.3s（不随块长增长），
    每块 hubert/f0 计算量恒定。
  * f0 整窗提取（M2，P0-1 增量缓存已定案不可行——vits 部分合成为
    TextEncoder 全量编码，增量缓存预热期前文 f0=0 污染注意力）＋跨块
    尾帧连续（_TAIL_FRAMES=3，块衔接处取上一块窗口尾帧）。
  * vits 部分合成（skip_head/return_length）：只合成本块段 + SOLA 输出
    余量，TextEncoder 保持全量编码（对齐离线语义，勿改）。
  * SOLA 拼接（M4）：40ms sola_buffer + 10ms 搜索窗归一化互相关 +
    sin² 交叉淡化（P0-2/3）。
  * 静音门（M6）：能量×时长状态机（GF R4）＋自适应噪声地板（GF R5，
    P10 分位）＋瞬态 VAD（GF G2，可关）＋ force_mute 冻结（GF G3）。
  * 检索混合 + pitchff 保护：**复用 Pipeline._vc_prepare**（与离线
    `vc()` 逐位一致；内部含 B5 raw 喂入修复、B4 IVF/暴力双路径检索）。
  * 确定性（规格 §3.3）：vits.infer 固定 seed（``RVC_FIXED_SEED``
    环境变量优先，否则默认 42）→ 同一输入多次运行逐位一致。
  * 抗混叠重采样属 GUI/设备侧职责（规格 §3.6），本模块只做 16k 输入
    → 模型采样率输出，不涉及重采样。

窗口数学（默认 block=1.0s / extra=2.5s / overlap=0.3s，均为 160 倍数）：
    样本：block=16000, extra=40000, win_overlap=4800
    _win_len = extra + win_overlap = 44800
    _need_ctx = _win_len - block = 28800（稳态窗口前文）
    _ctx_cap = max(extra, _need_ctx) = 40000
    帧（10ms@16k）：窗口 280 帧、start_f0 = 28800//160 = 180、
    block_frames = 100、need = 180 + 100 + 4 + 1 = 285
    hubert 20ms 帧 140 → 2× 插值 280 < need(285) → P=285，尾帧补齐。
"""

import os
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

_SR_16K = 16000                 # 输入/上下文采样率（Hz，固定）
_HOP = 160                      # f0/音高帧步长（10ms @16k）
_K_SEARCH = 8                   # 检索 top-k（与 pipeline.vc 一致）
_TAIL_FRAMES = 3                # 跨块尾帧连续：块衔接处覆盖帧数（M2）
_SOLA_FRAMES = 4                # SOLA 淡化缓冲帧数（40ms @10ms 帧）
_SOLA_SEARCH_FRAMES = 1         # SOLA 搜索窗帧数（10ms）
# 稳态窗口 overlap（0.3s；环境变量 RVC_RT_WIN_OVERLAP 可覆盖，须为 160 倍数）
_WIN_OVERLAP_S = float(os.environ.get("RVC_RT_WIN_OVERLAP") or 0.3)

# --- 静音门（GF R4：能量×时长）---
_SIL_BLOCKS = 3                 # 进入静音态所需连续低能量块数（0.25s 块 = 0.75s）
_FLOOR_N = 50                   # 噪声地板 ring 容量（块数）
_FLOOR_P = 0.1                  # 噪声地板分位（P10）
_FLOOR_CAND_MAX = 0.05          # 参与地板估计的候选 RMS 上限
_FLOOR_K = 3.0                  # 动态阈值系数（阈值 = 地板×K）
_FLOOR_MIN = 0.004              # 阈值下限（无底噪默认阈值）
_FLOOR_THRESH_MAX = 0.05        # 阈值上限

# --- GF G2 瞬态 VAD 过滤（过滤"非语音瞬态"：碗碟/键盘/拍桌/咔哒）---
# 帧级判定（40ms 帧 = 640 样本 @16k）：帧"宽带" = 帧 ZCR ≥ 阈值 且
# 帧能量 ≥ 0.5×块 RMS；宽带帧数 ≤ _VAD_HI_MAX（≈120ms）→ 非语音瞬态：
# 输出零、跳过合成、上下文冻结；> _VAD_HI_MAX（持续 ≥160ms）或连续
# _VAD_TRANSIENT_BLOCKS 块均判瞬态 → 放行（瞬时 ≠ 持续）。
_VAD_ZCR_THR = 0.35             # 帧级瞬态 ZCR 阈值（归一化；白噪帧≈0.5）
_VAD_FRAME_SAMPLES = 640        # 40ms @16k
_VAD_HI_MAX = 3                 # 宽带帧数 ≤3 判瞬态；>3 持续放行
_VAD_HI_RATIO = 0.5             # 帧能量 ≥0.5×块 RMS 才算宽带帧
_VAD_TRANSIENT_BLOCKS = 2       # 连续瞬态特征块数 ≥此值 → 放行

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # projects/rvc-vulkan
_DEFAULT_HUBERT_DIR = str(PROJECT_ROOT / "assets" / "hubert_base")
_DEFAULT_RMVPE_PATH = str(PROJECT_ROOT / "assets" / "rmvpe" / "rmvpe.pt")
_DEFAULT_MODEL = str(PROJECT_ROOT / "assets" / "weights" / "gan1_e50_s4100.pth")


class F0Migrator:
    """F0 迁移接口（规格 §8 预留，V3）：源角色 → 目标角色音高范围。

    当前为空实现（恒等迁移）。启用方式：
      1. 实现 ``migrate``（小 MLP/GRU，见规格 §8.3）；
      2. 构造 ``RealtimeVC(..., f0_migrator=migrator)``；
      3. RealtimeVC 在 f0 提取后自动调用。
    """

    frame_ms: int = 10          # 输入/输出帧步长（10ms = 100fps，与 f0 域一致）

    def migrate(self, f0_hz: np.ndarray) -> np.ndarray:
        """[T] float32 Hz（UV=0 保留）→ [T] float32 Hz。空实现 = 恒等。"""
        return f0_hz

    def reset(self) -> None:
        """流式状态重置（若含 RNN 隐状态则必须清零；空实现无操作）。"""
        pass


def _mel_quantize(f0_hz: np.ndarray) -> np.ndarray:
    """把连续 f0（Hz）按 RVC mel 量化公式转 coarse（规格 §8.3 同步重算）。

    公式与 ``Pipeline.get_f0`` 内联实现逐位一致（f0_mel → 归一化 →
    clip(1,255) → rint → int32），供 F0 迁移非恒等时同步更新 coarse。
    """
    f0 = np.asarray(f0_hz, dtype=np.float64)
    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    f0_mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
    pos = f0_mel > 0
    f0_mel[pos] = (
        (f0_mel[pos] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    )
    f0_mel = np.clip(f0_mel, 1.0, 255.0)
    return np.rint(f0_mel).astype(np.int32)


def _pad_tail(x: np.ndarray, n: int) -> np.ndarray:
    """沿帧维（第 0 维）把 ``x`` 复制尾帧 pad 到长度 ``n``（不足时）。"""
    x = np.asarray(x)
    if x.shape[0] >= n:
        return x
    tail = np.repeat(x[-1:], n - x.shape[0], axis=0)
    return np.concatenate([x, tail], axis=0)


class RealtimeVC:
    """实时流式变声引擎（16k 输入 → 模型采样率 int16 输出）。

    参数:
        model_path: vits 合成器 .pth 权重路径（默认 assets/weights/
            gan1_e50_s4100.pth，40k v2）。
        config: ``runtime.native_config.Config``（默认自动创建）。
        block_seconds: 处理块时长（默认 1.0s = 16000 样本 @16k，规格 §3.1
            建议；须为 160 倍数）。
        extra_seconds: 块前上下文时长（默认 2.5s = 40000 样本，规格 §3.2
            建议；稳态窗口 = extra + 0.3s 固定 overlap）。
        f0_method: "rmvpe"（默认）| "pm" | "fcpe"。
        index_rate: 检索混合率 0~1（>0 且 index_path 有效时启用）。
        index_path: FeatureIndex .npz / IVFIndex .ivf.npz / faiss .index
            路径（与 pipeline 同一分派与缓存）。
        protect: 清辅音保护（<0.5 时启用 pitchff 掩码，默认 0.33）。
        f0_up_key: 移调半音数（默认 0）。
        model_sr: 可选显式模型采样率（48k/40k/32k）。无 config 的纯权重
            模型（cfg 默认 48k）必须显式指定（如 40k 传 40000）；None 时
            用 cfg 推断。
        silence_thresh: 静音门低能量判定阈值（RMS）。None=自适应模式
            （阈值 = clamp(噪声地板×K, 0.004, 0.05)，地板 = 最近 50 块
            RMS<0.05 候选的 P10）；显式传值=手动覆盖（固定阈值，关闭
            自适应）。环境变量 RVC_RT_SILENCE_THRESH / RVC_RT_SILENCE_BLOCKS
            可覆盖（构造参数优先）。
        silence_blocks: 进入静音态所需连续低能量块数（默认 3）。
        vad_transient: 瞬态 VAD 过滤开关（默认开；RVC_RT_VAD_TRANSIENT=0
            关闭）。
        vad_zcr_thresh: 瞬态 ZCR 阈值（默认 0.35；RVC_RT_VAD_ZCR 覆盖）。
        force_mute: 强制静音（PTT/静音锁定；True 跳过一切合成输出零）。
        floor_k: 自适应阈值系数 K（默认 3.0；RVC_RT_FLOOR_K 覆盖）。
        retrieval_mode: "ivf"（默认）| "brute"（传给 _vc_prepare）。
        brute_mix: 双检索路径混合比（0~1，传给 _vc_prepare）。
        seed: vits 固定随机种子（默认 42；环境变量 RVC_FIXED_SEED 优先，
            规格 §3.3 确定性）。
        f0_migrator: 可选 F0 迁移器（规格 §8，默认 None = 恒等）。
    """

    def __init__(
        self,
        model_path: str = _DEFAULT_MODEL,
        config=None,
        block_seconds: float = 1.0,
        extra_seconds: float = 2.5,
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
        retrieval_mode: str = "ivf",
        brute_mix: float = 0.0,
        seed: Optional[int] = None,
        f0_migrator: Optional[F0Migrator] = None,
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
                "block_seconds 生成的块长必须为 160 样本的倍数（当前 %d 样本）"
                % self.block
            )
        if self.extra <= 0:
            raise ValueError("extra_seconds 必须为正")
        if f0_method not in ("rmvpe", "pm", "fcpe"):
            raise ValueError(
                f"f0_method 仅支持 rmvpe/pm/fcpe，实际 {f0_method!r}"
            )
        if retrieval_mode not in ("ivf", "brute"):
            raise ValueError(f"retrieval_mode 仅支持 ivf/brute，实际 {retrieval_mode!r}")
        self.f0_method = f0_method
        self.index_rate = float(index_rate)
        self.index_path = index_path
        self.protect = float(protect)
        self.f0_up_key = int(f0_up_key)
        self.model_sr = int(model_sr) if model_sr is not None else None
        self.retrieval_mode = retrieval_mode
        self.brute_mix = float(brute_mix)
        self.block_frames = self.block // _HOP
        # 固定窗口：稳态窗口样本数 = extra + overlap（不随块长增长）；
        # 所需前文 = 窗口长 − 块长；_ctx 容量取 max(extra, 所需前文)。
        self.win_overlap = int(round(_WIN_OVERLAP_S * _SR_16K)) // _HOP * _HOP
        self._win_len = self.extra + self.win_overlap
        self._need_ctx = max(self._win_len - self.block, 0)
        self._ctx_cap = max(self.extra, self._need_ctx)
        # 输出采样率（懒加载后由模型 cfg 确定；加载前为 None）
        self.out_sr: Optional[int] = None
        self.upp: Optional[int] = None

        # 确定性种子：RVC_FIXED_SEED 环境变量优先，否则显式/默认 42
        env_seed = os.environ.get("RVC_FIXED_SEED")
        if env_seed is not None and str(env_seed).strip() != "":
            self._seed = int(env_seed)
        else:
            self._seed = 42 if seed is None else int(seed)
        self._f0_migrator = f0_migrator

        # 静音门参数（构造参数 > 环境变量 > 内置默认）
        env_thr = os.environ.get("RVC_RT_SILENCE_THRESH")
        if silence_thresh is not None:
            self._sil_close = float(silence_thresh)
        elif env_thr is not None and float(env_thr) > 0:
            self._sil_close = float(env_thr)
        else:
            self._sil_close = None
        env_blk = os.environ.get("RVC_RT_SILENCE_BLOCKS")
        if silence_blocks is not None:
            self._sil_need = int(silence_blocks)
        elif env_blk is not None and int(env_blk) > 0:
            self._sil_need = int(env_blk)
        else:
            self._sil_need = _SIL_BLOCKS

        # 瞬态 VAD 过滤参数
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
        self._vad_tblocks = _VAD_TRANSIENT_BLOCKS
        self._trans_blocks = 0
        self.force_mute = bool(force_mute)

        # 自适应噪声地板状态
        if floor_k is not None:
            self._floor_k = float(floor_k)
        else:
            self._floor_k = float(os.environ.get("RVC_RT_FLOOR_K") or _FLOOR_K)
        self._floor_min = float(os.environ.get("RVC_RT_FLOOR_MIN") or _FLOOR_MIN)
        self._floor_ring: deque = deque(maxlen=_FLOOR_N)
        self._floor = self._floor_min
        self._sil_thr_cur = (
            self._sil_close if self._sil_close is not None else self._floor_min
        )

        # 模型懒加载
        self._synth = None
        self._pipe = None
        self._hubert = None
        self._rmvpe = None
        self._index = None
        self._index_vectors = None

        # 流式状态
        self._buf = np.zeros(0, dtype=np.float32)
        self._ctx = np.zeros(0, dtype=np.float32)
        self._prev_tail_pitch: Optional[np.ndarray] = None
        self._prev_tail_pitchf: Optional[np.ndarray] = None
        self._prev_out_tail: Optional[np.ndarray] = None
        self._sola_buffer: Optional[np.ndarray] = None
        self._sil_blocks = 0
        self._sil_active = False
        self._seg_had_speech = False
        self.sil_enter_count = 0
        self.sil_exit_count = 0
        self.processed_blocks = 0

    # ------------------------------------------------------------------
    # 只读镜像属性（GUI / 测试回显）
    # ------------------------------------------------------------------
    @property
    def silence_thresh(self) -> float:
        """当前生效的低能量静音阈值（RMS）。"""
        return self._sil_thr_cur

    @property
    def silence_thresh_override(self) -> Optional[float]:
        """手动覆盖阈值（None = 自适应模式）。"""
        return self._sil_close

    @property
    def noise_floor(self) -> float:
        """当前噪声地板估计（RMS，最近 _FLOOR_N 块低电平候选的 P10）。"""
        return self._floor

    @property
    def floor_k(self) -> float:
        return self._floor_k

    @property
    def floor_min(self) -> float:
        return self._floor_min

    @property
    def silence_blocks(self) -> int:
        return self._sil_need

    @property
    def transient_filter(self) -> bool:
        return self._vad_transient

    @property
    def vad_zcr_thresh(self) -> float:
        return self._vad_zcr

    @property
    def seed(self) -> int:
        return self._seed

    # ------------------------------------------------------------------
    # 模型初始化（懒加载）
    # ------------------------------------------------------------------
    def ensure_loaded(self):
        """公开幂等入口：加载 vits / hubert / rmvpe / 索引（懒加载缓存）。

        允许在流式处理前（如 RealtimePipeline 重采样需要 out_sr 时）主动
        触发；重复调用无副作用。返回 None。
        """
        self._ensure_models()

    def _ensure_models(self):
        """首次调用时加载 vits / hubert / rmvpe / 索引（进程级懒加载缓存）。"""
        if self._synth is not None:
            return
        from runtime.models.vits import load_synthesizer  # noqa: PLC0415

        self._synth = load_synthesizer(self._model_path)
        if self.model_sr is not None and int(self._synth.cfg.sr) != self.model_sr:
            # 显式采样率覆盖：绕开 load_synthesizer 的 path 缓存独立构造
            # （VitsConfig(sr=...) 修正 cfg.sr/upp），不污染共享缓存实例。
            from runtime.models.vits import SynthesizerTrn  # noqa: PLC0415

            self._synth = SynthesizerTrn(self._model_path, sr=self.model_sr)
        if self.model_sr is not None:
            self.out_sr = int(self.model_sr)
            self.upp = int(self.model_sr) // 100
        else:
            self.out_sr = int(self._synth.cfg.sr)
            self.upp = int(self._synth.cfg.upp)
        self._pipe = Pipeline(self.out_sr, self._config)
        self._version = 2 if self._synth.cfg.phone_dim == 768 else 1
        from runtime.models.hubert import load_hubert_model  # noqa: PLC0415

        self._hubert = load_hubert_model(_DEFAULT_HUBERT_DIR)
        if self.f0_method == "rmvpe":
            from runtime.models.rmvpe import load_rmvpe  # noqa: PLC0415

            self._rmvpe = load_rmvpe(_DEFAULT_RMVPE_PATH)  # 与 pipeline 共享缓存
        if self.index_rate != 0 and self.index_path:
            # 复用 pipeline 同一索引解析/分派（FeatureIndex/IVFIndex/faiss）
            self._index, self._index_vectors = Pipeline._resolve_index(
                self.index_path, self.index_rate
            )

    # ------------------------------------------------------------------
    # 流式入口
    # ------------------------------------------------------------------
    def process_chunk(self, chunk16k: np.ndarray) -> np.ndarray:
        """处理一"任意长度"的 16k 单声道 float32 输入块。

        返回模型采样率 int16 输出（长度 ≈ 输入样本数 × out_sr/16k；
        160 倍数块长时输出严格 = 输入×sr/16k）。输入不足一个 block 时
        返回空 int16 数组。输出采样率见 ``self.out_sr``。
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

        缓冲语义（P-RT-002/003，FIFO 首部先行）：``_ctx`` 为已处理历史
        尾部（≤_ctx_cap），窗口 = ctx 尾部（不足补零）+ 本块首部 block。
        """
        block = self.block
        buf = self._buf
        if buf.size < block:
            raise ValueError("内部不变量被破坏：_buf 不足一个 block")
        need_ctx = self._need_ctx
        ctx_tail = self._ctx[-need_ctx:] if self._ctx.size > need_ctx else self._ctx
        # GF D3b：窗口前文不足（首块/恢复块）时前置补零 → 窗口达到设计长度
        if ctx_tail.size < need_ctx:
            ctx_tail = np.concatenate(
                [np.zeros(need_ctx - ctx_tail.size, dtype=self._buf.dtype), ctx_tail]
            )
        win = np.concatenate([ctx_tail, buf[:block]])
        block_off = win.size - block                    # 本块在窗口内样本偏移
        start_f0 = block_off // _HOP                    # 稳态 = 180 帧
        # 需要合成的帧数：块帧 + SOLA 淡化缓冲 + SOLA 搜索窗（P0-3）
        need = start_f0 + self.block_frames + _SOLA_FRAMES + _SOLA_SEARCH_FRAMES

        # -- 0) 强制静音（GF G3：PTT 松开 / 静音锁定）：跳过一切合成 --
        #     输出零、状态机/上下文/地板全部冻结；_buf 照常 FIFO 前移。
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

        # -- 0.5) 噪声地板自适应更新（GF R5）＋当前生效阈值 --
        #   候选：仅 RMS < 0.05 的块（静音/底噪）更新，语音块不污染；
        #   地板 = ring 的 P10（抗单块偶发低点/语音弱段抬高）。
        if self._sil_close is None and cur_rms < _FLOOR_CAND_MAX:
            self._floor_ring.append(cur_rms)
            arr = np.asarray(self._floor_ring, dtype=np.float32)
            arr = arr[np.isfinite(arr)]
            self._floor = (
                float(np.quantile(arr, _FLOOR_P)) if arr.size else self._floor_min
            )
        if self._sil_close is not None:
            self._sil_thr_cur = self._sil_close
        else:
            self._sil_thr_cur = min(
                max(self._floor * self._floor_k, self._floor_min),
                _FLOOR_THRESH_MAX,
            )
        low = cur_rms <= self._sil_thr_cur

        # -- 0.7) 瞬态 VAD 过滤（GF G2）--
        #   高能量 + 高 ZCR（40ms 帧宽带）→ 非语音瞬态：输出零、跳过合成、
        #   上下文冻结、状态机不动；持续宽带（帧数 >_VAD_HI_MAX 或连续
        #   _vad_tblocks 块）→ 放行。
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
            else:
                self._trans_blocks = 0
        else:
            self._trans_blocks = 0

        # -- 0.9) 静音状态机（GF R4：能量×时长判"真正静音"才切片）--
        #   语音态内短停顿（词间/换气）只累计 _sil_blocks 不切断；连续 ≥
        #   _sil_need 块低能量才进入静音态（输出零、上下文冻结、跳过合成）。
        if self._sil_active:
            if low:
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
            # 静音→语音：任一块 RMS ≥ 阈值立即恢复合成（_ctx 保持语音段尾部）
            self._sil_active = False
            self._sil_blocks = 0
            self.sil_exit_count += 1
        else:
            if low:
                self._sil_blocks += 1
                if self._sil_blocks >= self._sil_need:
                    # 语音→静音：进入块做一次淡出（上块输出尾帧交叉淡化到 0）
                    out_len = self.block_frames * self.upp
                    n_fade = max(16, int(round(64 * self.upp / 480)))
                    self._sil_active = True
                    self._seg_had_speech = False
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
                    # 上下文冻结：静音输入不进 _ctx，保留进入静音态前的语音尾
                    self._prev_out_tail = np.zeros(n_fade, dtype=np.int16)
                    self._sola_buffer = np.zeros(
                        _SOLA_FRAMES * self.upp, dtype=np.float32
                    )
                    self.processed_blocks += 1
                    return out16
                if not self._seg_had_speech:
                    # 段首静音（本语音段尚未出过语音）：不合成（防 vits 静音
                    #   怪声），输出零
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
                # 语音态内短停顿：照常合成（保持连贯）
            else:
                self._sil_blocks = 0
                self._seg_had_speech = True
        # 落到下方正常合成路径（语音块 / 语音态停顿块 / 静音→语音恢复块）

        # -- 1-4) 整窗特征准备：复用 Pipeline._vc_prepare（与离线 vc()
        #     逐位一致：hubert 全窗 encode（raw，B5）→ 检索混合（B4）→
        #     2× 插值 → pitchff 保护掩码（protect<0.5））--
        coarse, pitchf = self._pipe.get_f0(
            win, win.size // _HOP, self.f0_up_key, self.f0_method
        )
        coarse = np.asarray(coarse, dtype=np.int32).reshape(-1)
        pitchf = np.asarray(pitchf, dtype=np.float32).reshape(-1)

        # -- 1.5) F0 迁移（规格 §8）--
        # 接入点选择（规格 §8.3 允许的简单路线）：整体放在 get_f0 之后对
        # pitchf（连续 Hz，UV 插值后、移调后）迁移。恒等迁移（np.array_equal）
        # 时 coarse 不变 → 与不迁移逐位一致（验收口径）；真实迁移器改变
        # f0 时需同步重算 coarse（mel 量化，_mel_quantize 与 get_f0 内联
        # 公式一致），保证 vits 的 pitch 输入与实际 f0 一致。迁移器必须
        # 无跨块状态（或自管并实现 reset）。
        if self._f0_migrator is not None:
            migrated = np.asarray(
                self._f0_migrator.migrate(pitchf), dtype=np.float32
            ).reshape(pitchf.shape)
            if not np.array_equal(migrated, pitchf):
                coarse = _mel_quantize(migrated)
            pitchf = migrated

        # -- 2) 跨块 f0 连续性：块衔接处取上一块窗口尾帧（避免帧对齐跳动）--
        #   注意覆盖发生在保护之后（_vc_prepare 内保护用"未覆盖"的 f0，
        #   与旧实现顺序一致；覆盖只改传给 vits 的 pitch/pitchf）。
        prep = self._pipe._vc_prepare(
            self._hubert, 0, win,
            pitch=coarse[None], pitchf=pitchf[None],
            times=[0.0],
            index=self._index, index_vectors=self._index_vectors,
            index_rate=self.index_rate, version=self._version,
            protect=self.protect,
            retrieval_mode=self.retrieval_mode, brute_mix=self.brute_mix,
        )
        feats2 = prep["feats"][0]          # [P, D] float32（保护后）
        coarse = prep["pitch"][0].astype(np.int32)      # [P] int
        pitchf = prep["pitchf"][0].astype(np.float32)   # [P] f32
        sid = prep["sid_arr"]              # [1] int64

        # -- 3) pad 到尾帧到合成长度 P = max(可用帧, need) --
        P = max(feats2.shape[0], coarse.shape[0], need)
        if feats2.shape[0] < P:
            feats2 = _pad_tail(feats2, P)
        if coarse.shape[0] < P:
            coarse = _pad_tail(coarse, P)
        if pitchf.shape[0] < P:
            pitchf = _pad_tail(pitchf, P)

        n_tail = min(_TAIL_FRAMES, P - start_f0)
        if self._prev_tail_pitch is not None and n_tail > 0:
            coarse[start_f0:start_f0 + n_tail] = self._prev_tail_pitch[:n_tail]
            pitchf[start_f0:start_f0 + n_tail] = self._prev_tail_pitchf[:n_tail]
        self._prev_tail_pitch = coarse[-_TAIL_FRAMES:].copy()
        self._prev_tail_pitchf = pitchf[-_TAIL_FRAMES:].copy()

        # -- 4) vits 部分合成（skip_head/return_length）：只合成本块段 +
        #      SOLA 输出余量（P0-3）；TextEncoder 保持全量编码（勿改）。
        #      固定 seed（规格 §3.3）→ 噪声序列确定 → 多次运行逐位一致。
        ret_len = self.block_frames + _SOLA_FRAMES + _SOLA_SEARCH_FRAMES
        synth = self._synth.infer(
            feats2[None], coarse[None], pitchf[None], sid,
            seed=self._seed, skip_head=start_f0, return_length=ret_len,
        )[0, 0]                                            # [ret_len*upp] f32
        block_out = self.block_frames * self.upp           # 本块输出样本数
        sola_n = _SOLA_FRAMES * self.upp                   # 40ms 淡化样本
        search_n = _SOLA_SEARCH_FRAMES * self.upp          # 10ms 搜索样本

        # -- 5) SOLA 拼接（P0-2/3，对齐官方 realtime_gui.py）--
        #   归一化互相关找最佳对齐偏移（0..search_n），sin² 交叉淡化 40ms。
        _SOLA_EPS = 1e-8
        if self._sola_buffer is not None and self._sola_buffer.size == sola_n:
            conv_in = synth[: sola_n + search_n]
            cor_nom = np.correlate(conv_in, self._sola_buffer, "valid")
            cor_den = np.sqrt(
                np.correlate(conv_in * conv_in,
                             np.ones(sola_n, dtype=np.float32), "valid")
                + _SOLA_EPS
            )
            sola_offset = int(np.argmax(cor_nom / cor_den))
            seg = synth[sola_offset: sola_offset + block_out].copy()
            n = min(sola_n, block_out)
            ramp = (np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n,
                                                     dtype=np.float32)) ** 2)
            seg[:n] = seg[:n] * ramp + self._sola_buffer[:n] * (1.0 - ramp)
            new_tail = synth[sola_offset + block_out:
                             sola_offset + block_out + sola_n].copy()
        else:
            seg = synth[:block_out].copy()
            new_tail = synth[block_out: block_out + sola_n].copy()
            if new_tail.size < sola_n:
                new_tail = np.pad(new_tail, (0, sola_n - new_tail.size))
        self._sola_buffer = new_tail
        out16 = np.clip(seg, -1.0, 1.0)
        out16 = (out16 * 32767.0).astype(np.int16)
        # 尾帧保留（供语音→静音切换块淡出用；SOLA 拼接不再用此值）
        _SPLICE_NSAMP = max(16, int(round(64 * self.upp / 480)))
        self._prev_out_tail = out16[-_SPLICE_NSAMP:].copy()

        # -- 6) 缓冲前移：_ctx = (旧 ctx + 本块) 尾部，_buf = 剩余 --
        merged = np.concatenate([self._ctx, buf[:block]])
        self._ctx = merged[-self._ctx_cap:] if merged.size > self._ctx_cap else merged
        self._buf = buf[block:]
        self.processed_blocks += 1
        return out16

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """清空输入缓冲、上下文与跨块状态（模型保持加载）。"""
        self._buf = np.zeros(0, dtype=np.float32)
        self._ctx = np.zeros(0, dtype=np.float32)
        self._prev_tail_pitch = None
        self._prev_tail_pitchf = None
        self._prev_out_tail = None
        self._sola_buffer = None
        self._sil_blocks = 0
        self._sil_active = False
        self._seg_had_speech = False
        self.sil_enter_count = 0
        self.sil_exit_count = 0
        self.processed_blocks = 0
        self._floor_ring.clear()
        self._floor = self._floor_min
        self._sil_thr_cur = self._floor_min
        self._trans_blocks = 0
        if self._f0_migrator is not None:
            self._f0_migrator.reset()

    # ------------------------------------------------------------------
    def buffered_seconds(self) -> float:
        """当前内部缓冲的输入时长（秒@16k），调试用。"""
        return self._buf.size / _SR_16K


# Pipeline 导入放模块底部，避免循环导入（realtime 依赖 pipeline._vc_prepare；
# pipeline 不依赖 realtime）。
from runtime.pipeline import Pipeline  # noqa: E402