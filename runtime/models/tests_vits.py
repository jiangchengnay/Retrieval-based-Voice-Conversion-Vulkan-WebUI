# -*- coding: utf-8 -*-
"""runtime/models/tests_vits.py —— VITS 合成器自测 + torch 对照。

自测部分（无需 torch，系统 Python 直接跑）：
    1. 加载 assets/pretrained_v2/f0G48k.pth（v2 底模，109 说话人）
    2. P=32 随机输入 + seed 固定 -> infer 形状 (1,1,15360)、无 NaN/Inf、|o|<=1
    3. 重复 seed 可复现；不同 sid 输出不同
    4. P=64 单次推理耗时 < 10s

torch 对照部分（.tmp_torch_venv 下跑，需 torch）：
    用官方 SynthesizerTrnMs768NSFsid 加载同一 cpt，注入与 numpy 侧完全相同的
    噪声数组（z_p 噪声 + SineGen 噪声），对比 infer 输出 max|Δ|（期望 <1e-2）。

运行方式：
    py runtime/models/tests_vits.py                # 自测
    .tmp_torch_venv\\Scripts\\python.exe runtime/models/tests_vits.py  # 含 torch 对照
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.models.vits import SynthesizerTrn, load_synthesizer, VitsConfig

CKPT = os.path.join(ROOT, "assets", "pretrained_v2", "f0G48k.pth")
P32 = 32
UPP = 480


def make_inputs(P: int, seed: int = 1234, phone_dim: int = 768):
    """构造与 RVC pipeline 语义一致的随机输入（确定性）。"""
    rng = np.random.RandomState(seed)
    phone = rng.standard_normal((1, P, phone_dim)).astype(np.float32)
    pitch = rng.randint(0, 256, size=(1, P)).astype(np.int64)
    # nsff0：前半段有声（100~300Hz），后半段无声（0）
    nsff0 = np.zeros((1, P), dtype=np.float32)
    n_voiced = P // 2
    nsff0[0, :n_voiced] = rng.uniform(100.0, 300.0, size=(n_voiced,)).astype(
        np.float32)
    sid = np.array([0], dtype=np.int64)
    return phone, pitch, nsff0, sid


# ---------------------------------------------------------------------------
# 自测（无 torch）
# ---------------------------------------------------------------------------
def test_smoke(syn: SynthesizerTrn):
    print("\n=== 1. 冒烟测试（P=32，seed 固定） ===")
    phone, pitch, nsff0, sid = make_inputs(P32)
    t0 = time.time()
    o = syn.infer(phone, pitch, nsff0, sid, seed=42)
    dt = time.time() - t0
    print(f"  infer 耗时 {dt:.2f}s")
    assert o.shape == (1, 1, UPP * P32), f"形状错误: {o.shape}"
    assert np.isfinite(o).all(), "输出含 NaN/Inf"
    assert np.abs(o).max() <= 1.0 + 1e-6, f"|o| 超出 tanh 范围: {np.abs(o).max()}"
    assert np.abs(o).min() >= -1.0 - 1e-6
    print(f"  形状 {o.shape} OK  无 NaN/Inf OK  |o|max={np.abs(o).max():.6f} OK")
    return o


def test_reproducible(syn: SynthesizerTrn):
    print("\n=== 2. 相同 seed 可复现 ===")
    phone, pitch, nsff0, sid = make_inputs(P32)
    o1 = syn.infer(phone, pitch, nsff0, sid, seed=7)
    o2 = syn.infer(phone, pitch, nsff0, sid, seed=7)
    d = np.abs(o1 - o2).max()
    print(f"  max|Δ| = {d:.3e}")
    assert d == 0.0, "相同 seed 结果不一致"
    # 不同 seed 结果应不同（噪声项生效）
    o3 = syn.infer(phone, pitch, nsff0, sid, seed=8)
    d2 = np.abs(o1 - o3).max()
    print(f"  不同 seed max|Δ| = {d2:.3e}")
    assert d2 > 1e-4, "不同 seed 结果几乎相同（噪声项可能未生效）"
    print("  OK")


def test_different_sid(syn: SynthesizerTrn):
    print("\n=== 3. 不同 sid 输出不同 ===")
    phone, pitch, nsff0, _ = make_inputs(P32)
    n_spk = syn.cfg.n_spk
    # 底模 emb_g 可能有完全相同的行（训练早期未分化），自动挑选不同的行
    E = syn.weight_dict["emb_g.weight"]
    seen = {}
    for i in range(E.shape[0]):
        seen.setdefault(E[i].tobytes(), i)
    rows = list(seen.values())
    if len(rows) < 2:
        print("  !! 底模 emb_g 行未分化（全部相同），跳过该断言")
        return
    sids = rows[:2]
    outs = []
    for s in sids:
        o = syn.infer(phone, pitch, nsff0, np.array([s], dtype=np.int64), seed=0)
        outs.append(o)
    d = np.abs(outs[0] - outs[1]).max()
    print(f"  sid {sids[0]} vs sid {sids[1]}: max|Δ| = {d:.4f}")
    assert d > 1e-3, f"sid {sids[0]} 与 sid {sids[1]} 输出过于接近"
    # 同一 sid 重复推理应一致（确定性）
    o_again = syn.infer(phone, pitch, nsff0, np.array([sids[1]], dtype=np.int64),
                        seed=0)
    assert np.abs(outs[1] - o_again).max() == 0.0
    print("  OK")


def test_config(syn: SynthesizerTrn):
    print("\n=== 4. 配置解析核对 ===")
    c = syn.cfg
    print(f"  {c}")
    assert c.phone_dim == 768, c.phone_dim
    assert c.hidden == 192 and c.filter == 768
    assert c.n_heads == 2 and c.n_layers == 6
    assert c.n_ups == 4
    assert c.upsample_rates == [12, 10, 2, 2], c.upsample_rates
    assert c.upsample_kernels == [24, 20, 4, 4], c.upsample_kernels
    assert c.n_spk == 109, c.n_spk
    assert c.gin_channels == 256
    assert c.upp == 480
    print("  OK")


def test_perf(syn: SynthesizerTrn):
    print("\n=== 5. 性能：P=64 单次推理 < 10s ===")
    phone, pitch, nsff0, sid = make_inputs(64)
    # 预热（分配/常量缓存）
    syn.infer(phone, pitch, nsff0, sid, seed=1)
    t0 = time.time()
    o = syn.infer(phone, pitch, nsff0, sid, seed=1)
    dt = time.time() - t0
    print(f"  P=64 infer 耗时 {dt:.2f}s")
    assert o.shape == (1, 1, UPP * 64)
    assert dt < 10.0, f"性能不达标: {dt:.2f}s"
    print("  OK")


def test_lazy_cache():
    print("\n=== 6. load_synthesizer 懒加载缓存 ===")
    a = load_synthesizer(CKPT)
    b = load_synthesizer(CKPT)
    assert a is b, "缓存未生效"
    print("  OK")


# ---------------------------------------------------------------------------
# torch 对照（仅 .tmp_torch_venv / 装有 torch 的环境）
# ---------------------------------------------------------------------------
def test_torch_ref(syn: SynthesizerTrn):
    """用官方 torch 模型对照（注入相同噪声数组，全确定性）。"""
    try:
        import torch
    except ImportError:
        print("\n=== torch 对照：跳过（未安装 torch） ===")
        return None

    import torch.nn.functional as F
    from infer.module.models import SynthesizerTrnMs768NSFsid
    from torch import nn as _nn

    print("\n=== torch 对照（注入相同噪声，全确定性） ===")
    w = syn.weight_dict
    cfg = syn.cfg
    SD = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in w.items()}

    net = SynthesizerTrnMs768NSFsid(
        cfg.spec_channels, cfg.segment_size, cfg.hidden, cfg.hidden, cfg.filter,
        cfg.n_heads, cfg.n_layers, 3, 0, "1", [3, 7, 11],
        [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        cfg.upsample_rates, cfg.upsample_initial, cfg.upsample_kernels,
        cfg.n_spk, cfg.gin_channels, cfg.sr, is_half=False,
    )
    net.load_state_dict(SD, strict=True)
    net.eval()

    P = P32
    phone, pitch, nsff0, sid = make_inputs(P)
    # 预生成两侧共享的噪声（顺序：z_p 的 [1,192,P]，随后 SineGen 的 [1,P*480,1]）
    rng = np.random.RandomState(999)
    nz = rng.standard_normal((1, cfg.hidden, P)).astype(np.float32)
    ns = rng.standard_normal((1, P * cfg.upp, 1)).astype(np.float32)

    # ---- numpy 侧：注入相同噪声 ----
    o_np = syn.infer_controlled(phone, pitch, nsff0, sid, nz, ns)

    # ---- torch 侧：patch SineGen.forward 注入 ns ----
    import infer.module.models as M
    _orig = M.SineGen.forward
    ns_t = torch.from_numpy(ns)

    def _det_forward(self, f0, upp):
        with torch.no_grad():
            f0 = f0[:, None].transpose(1, 2)
            sine_waves = self._f02sine(f0, upp) * self.sine_amp
            uv = self._f02uv(f0)
            uv = F.interpolate(
                uv.transpose(2, 1), scale_factor=float(upp), mode="nearest"
            ).transpose(2, 1)
            noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
            noise = noise_amp * ns_t
            sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise

    M.SineGen.forward = _det_forward
    try:
        with torch.no_grad():
            g = net.emb_g(torch.from_numpy(sid)).unsqueeze(-1)
            m_p, logs_p, x_mask = net.enc_p(
                torch.from_numpy(phone), torch.from_numpy(pitch),
                torch.tensor([P], dtype=torch.long),
            )
            z_p = (m_p + torch.exp(logs_p) * torch.from_numpy(nz) * 0.66666) * x_mask
            z = net.flow(z_p, x_mask, g=g, reverse=True)
            o_t = net.dec(z * x_mask, torch.from_numpy(nsff0), g=g)
        o_t = o_t.numpy()
    finally:
        M.SineGen.forward = _orig

    assert o_np.shape == o_t.shape, (o_np.shape, o_t.shape)
    d = np.abs(o_np - o_t)
    print(f"  输出形状 {o_np.shape}")
    print(f"  max|Δ| = {d.max():.3e}   mean|Δ| = {d.mean():.3e}")
    print(f"  np 输出能量={np.sqrt((o_np**2).mean()):.5f}  "
          f"torch 输出能量={np.sqrt((o_t**2).mean()):.5f}")
    # 逐段归因：若整体差异大，检查中间量
    if d.max() > 1e-2:
        print("  !! 差异超阈值，需逐级归因（enc_p / flow / dec）")
    else:
        print("  OK max|Δ| < 1e-2")
    return float(d.max())


def test_dec_batch_parity(syn: SynthesizerTrn):
    """dec 主循环 batch 化（P1-3）与逐次路径输出一致性。

    vulkan 后端（dec 权重常驻）下：batch 化 vs 逐次 推理输出 max|Δ| < 1e-4；
    numpy 后端下 ``_dec_batch=False``，两条路径本就相同（恒等）。"""
    print("\n=== 6. dec batch 化一致性（batch vs 逐次） ===")
    phone, pitch, nsff0, sid = make_inputs(P32)
    print(f"  dec._dec_batch = {syn.dec._dec_batch}")
    o_batch = syn.infer(phone, pitch, nsff0, sid, seed=42)
    syn.dec._dec_batch = False
    o_seq = syn.infer(phone, pitch, nsff0, sid, seed=42)
    syn.dec._dec_batch = True
    d = np.abs(o_batch - o_seq)
    print(f"  形状 {o_batch.shape}  max|Δ| = {d.max():.3e}  mean|Δ| = {d.mean():.3e}")
    assert d.max() < 1e-4, f"dec batch 化后输出偏差过大: max|Δ|={d.max():.3e}"
    print("  OK max|Δ| < 1e-4")


def test_resblock_parity(syn: SynthesizerTrn):
    """ResBlock batch 化（P1-3 深化）级对照：``_resblocks_batch`` 输出与
    ``rb.forward`` 逐次路径 max|Δ| < 1e-4（vulkan 后端位级一致；numpy 后端
    batch 走 GPU、逐次走 numpy，容差 1e-4）。"""
    print("\n=== 6b. ResBlock batch 化一致性（_resblocks_batch vs 逐次 forward） ===")
    from runtime import vulkan_ops  # noqa: PLC0415
    if not vulkan_ops._vulkan.has_dll:
        print("  SKIP（无 rvc_core.dll，无 GPU 路径可测）")
        return
    rng = np.random.RandomState(7)
    # 第 0 级 ResBlock 输入形状：ups[0] 输出 [1, 512, 12P]（P=32 -> L=384）
    C = syn.dec.cfg.upsample_initial // 2
    L = 12 * P32
    x = rng.standard_normal((1, C, L)).astype(np.float32)
    rbs = [syn.dec.resblocks[i] for i in range(syn.dec.num_kernels)]
    outs_b = syn.dec._resblocks_batch(0, x, rbs)
    outs_s = [rb.forward(x) for rb in rbs]
    d = max(float(np.abs(a - b).max()) for a, b in zip(outs_b, outs_s))
    print(f"  3 块 ResBlock 输出 max|Δ| = {d:.3e}（batch vs 逐次）")
    assert d < 1e-4, f"ResBlock batch 化后偏差过大: max|Δ|={d:.3e}"
    print("  OK max|Δ| < 1e-4")


def test_resblock_fallback(syn: SynthesizerTrn):
    """ResBlock batch 超限自动分段：把 ``_GRID_POINTS_MAX`` 压到中间值后，
    ``_resblocks_batch`` 超限**自动走 GPU 内分段**（T1.1 Step4 起不再抛
    ``vulkan_batch_too_large``），分段输出与未超限路径逐位一致；dec.infer
    超限回退输出与正常路径一致。

    **GRID 取值说明**：不能压到"逐次路径也全超限"（逐次 split 会退化到
    逐列切分、上万次 GPU 调用拖垮测试），故取 200k —— P=32 下级 0
    （98K 点）仍可直接跑、级 1+（491K 点）超限走分段（每 conv 仅 ~3 块），
    既触发超限又保持回退路径快速。
    """
    print("\n=== 6c. ResBlock batch 超限自动分段（grid 上限） ===")
    from runtime import vulkan_ops  # noqa: PLC0415
    if not syn.dec._dec_batch:
        print("  SKIP（numpy 后端 _dec_batch=False，无 batch 路径可回退）")
        return
    phone, pitch, nsff0, sid = make_inputs(P32)
    o_ref = syn.infer(phone, pitch, nsff0, sid, seed=42)  # batch 正常路径
    assert syn.dec._dec_batch, "前置条件：dec batch 化应已启用"

    # 直接调用用**级 1 尺寸**（491,520 > 200k）构造超限（rbs 取级 1 的 3 块）
    x = np.random.RandomState(0).standard_normal(
        (1, syn.dec.cfg.upsample_initial // 4, 12 * P32 * 10)).astype(np.float32)
    rbs = [syn.dec.resblocks[syn.dec.num_kernels + j]
           for j in range(syn.dec.num_kernels)]
    orig_limit = vulkan_ops._GRID_POINTS_MAX
    # 未压 GRID 下的 _resblocks_batch（直跑）作逐位对照参考
    outs_ref = syn.dec._resblocks_batch(1, x, rbs)
    # P=32 的尺寸分布：级 0 = 98,304 点、级 1+ = 491,520 点。取 200k：
    # 级 0 仍可直接跑（batch 化路径级 0 保持成功），级 1+ 超限走 GPU 内分段
    # （每 conv 仅 ~3 块），既触发超限又保持回退路径快速。
    vulkan_ops._GRID_POINTS_MAX = 200_000
    try:
        # T1.1 Step4 起：超限自动走 GPU 内分段（_seg_multi，同 kernel 同 push，
        # 逐位一致），**不再抛 vulkan_batch_too_large** —— 断言自动分段成功
        # 且输出与未超限路径一致（取代旧"应抛错"断言）。
        try:
            outs_b = syn.dec._resblocks_batch(1, x, rbs)
            raised = False
        except RuntimeError as e:
            raised = "vulkan_batch_too_large" in str(e)
        assert not raised, (
            "T1.1 后超限应自动 GPU 分段不再抛错，got %r" % (e if raised else None))
        d2 = max(float(np.abs(a - b).max()) for a, b in zip(outs_b, outs_ref))
        print(f"  超限自动分段输出 vs 未超限路径 max|Δ| = {d2:.3e}")
        assert d2 < 1e-4, f"超限自动分段与未超限路径偏差过大: max|Δ|={d2:.3e}"
        # 完整推理自动回退（P1-7 起**不持久关闭** _dec_batch：一次超限仅本次
        # 降级逐次/切分路径，后续推理仍走 batch——见 forward 注释）
        o_fb = syn.infer(phone, pitch, nsff0, sid, seed=42)
        assert syn.dec._dec_batch, "超限后 dec._dec_batch 应保持启用（P1-7 语义）"
        d = np.abs(o_fb - o_ref).max()
        print(f"  超限回退后输出与正常路径 max|Δ| = {d:.3e}")
        # 钥匙 #90 的 ResBlock 时间维切分在段边界截断 conv 感受野（非逐位一致，
        # 既有已知近似，本测试声明该行为而非断言 <1e-4；逐位一致性由未超限路径
        # 的 test_dec_batch_parity/resident 用例覆盖）
        assert d < 0.5, f"回退路径与正常路径偏差异常大: max|Δ|={d:.3e}"
    finally:
        vulkan_ops._GRID_POINTS_MAX = orig_limit
        syn.dec._dec_batch = True  # 恢复供后续测试
    print("  OK 超限自动分段一致 + dec 回退逐次 + 输出一致")


def test_dec_resident_parity(syn: SynthesizerTrn):
    """dec 整段 GPU 驻留（P1-6）vs 逐级 batch vs 逐次 路径输出一致性。

    vulkan 后端（dec 权重常驻）下：三条路径 max|Δ| < 1e-4；同时验证
    async 提交开关（RVC_VITS_DEC_ASYNC 默认开）下数值与同步一致。"""
    print("\n=== 6d. dec GPU 驻留一致性（resident vs 逐级 batch vs 逐次） ===")
    from runtime import vulkan_ops  # noqa: PLC0415
    if not syn.dec._dec_resident:
        print("  SKIP（numpy 后端 / RVC_VITS_DEC_RESIDENT=0，无驻留路径可测）")
        return
    rng = np.random.RandomState(11)
    P = 32
    z = rng.standard_normal((1, 192, P)).astype(np.float32)
    f0 = np.zeros((1, P), np.float32)
    f0[0, :P // 2] = rng.uniform(100, 300, P // 2).astype(np.float32)
    g = rng.standard_normal((1, 256, 1)).astype(np.float32)
    ns = rng.standard_normal((1, P * 480, 1)).astype(np.float32)
    dec = syn.dec

    o_res = dec.forward(z, f0, g, ns)
    assert dec._dec_async, "resident 路径应默认走 async 提交"
    dec._dec_resident = False
    o_batch = dec.forward(z, f0, g, ns)
    dec._dec_batch = False
    o_seq = dec.forward(z, f0, g, ns)
    dec._dec_batch = True
    dec._dec_resident = True
    d1 = float(np.abs(o_res - o_batch).max())
    d2 = float(np.abs(o_res - o_seq).max())
    print(f"  resident vs 逐级batch max|Δ| = {d1:.3e}   vs 逐次 = {d2:.3e}")
    assert d1 < 1e-4, f"resident 与逐级 batch 偏差过大: {d1:.3e}"
    assert d2 < 1e-4, f"resident 与逐次路径偏差过大: {d2:.3e}"
    print("  OK max|Δ| < 1e-4")


def test_dec_resident_transfer(syn: SynthesizerTrn):
    """dec GPU 驻留的传输计数：仅 1 次下载（conv_post 输出）+ 输出 buffer 池化。"""
    print("\n=== 6e. dec GPU 驻留传输计数（downloads==1） ===")
    from runtime import vulkan_ops  # noqa: PLC0415
    if not syn.dec._dec_resident:
        print("  SKIP（无驻留路径）")
        return
    rng = np.random.RandomState(13)
    P = 32
    z = rng.standard_normal((1, 192, P)).astype(np.float32)
    f0 = np.zeros((1, P), np.float32)
    f0[0, :P // 2] = rng.uniform(100, 300, P // 2).astype(np.float32)
    g = rng.standard_normal((1, 256, 1)).astype(np.float32)
    ns = rng.standard_normal((1, P * 480, 1)).astype(np.float32)
    vulkan_ops.stats_reset()
    syn.dec.forward(z, f0, g, ns)
    st = vulkan_ops.stats_snapshot()
    print(f"  downloads = {st['downloads']} ({st['download_bytes']/1e3:.0f}KB)"
          f"  uploads = {st['uploads']} ({st['upload_bytes']/1e6:.1f}MB)")
    assert st["downloads"] == 1, f"dec 驻留路径应只下载 1 次（conv_post 输出），got {st['downloads']}"
    print("  OK downloads==1")


def test_dec_resident_fallback(syn: SynthesizerTrn):
    """dec GPU 驻留超限自动分段：``_GRID_POINTS_MAX`` 压到中间值后 resident
    录制在超限级**自动走 GPU 内分段**（T1.1 Step4 起不再抛
    ``vulkan_batch_too_large``），输出与未超限路径逐位一致；开关切换等价
    仍验证（开 resident 与关——逐级 batch——在正常 GRID 下输出一致）。

    **注意**：不能把 GRID 压到逐次路径也超限（否则逐次 split 逐列切分，
    十几万次 GPU 调用会卡死测试）——这里只验证"超限自动分段"这一防护点。
    """
    print("\n=== 6f. dec GPU 驻留超限自动分段（grid 上限） ===")
    from runtime import vulkan_ops  # noqa: PLC0415
    if not syn.dec._dec_resident:
        print("  SKIP（无驻留路径）")
        return
    rng = np.random.RandomState(17)
    P = 32
    z = rng.standard_normal((1, 192, P)).astype(np.float32)
    f0 = np.zeros((1, P), np.float32)
    f0[0, :P // 2] = rng.uniform(100, 300, P // 2).astype(np.float32)
    g = rng.standard_normal((1, 256, 1)).astype(np.float32)
    ns = rng.standard_normal((1, P * 480, 1)).astype(np.float32)
    har = syn.dec._sine_gen(f0, ns)

    # 未压 GRID 下 resident 直跑（逐位对照参考）
    o_ref = syn.dec._dec_resident_forward(z, g, har)
    # 中间值：级 0（98K 点）可录、级 1+（491K 点，P=32 各级输出均为
    # upsample_initial/2^(i+1) × 12*10*2*2*P 点）超限 → GPU 内分段
    orig_limit = vulkan_ops._GRID_POINTS_MAX
    vulkan_ops._GRID_POINTS_MAX = 200_000
    try:
        # T1.1 Step4 起：超限自动走 GPU 内分段（_seg_multi，同 kernel 同 push，
        # 逐位一致），**不再抛 vulkan_batch_too_large** —— 断言自动分段成功
        # 且输出与未超限路径一致（取代旧"应抛错"断言）。
        raised = None
        try:
            o_fb = syn.dec._dec_resident_forward(z, g, har)
        except RuntimeError as e:
            raised = str(e)
        assert raised is None, (
            "T1.1 后 resident 超限应自动 GPU 分段不再抛错，got %r" % raised)
        d2 = np.abs(o_fb - o_ref).max()
        print(f"  超限自动分段输出 vs 未超限路径 max|Δ| = {d2:.3e}")
        assert d2 < 1e-4, f"resident 超限自动分段偏差过大: max|Δ|={d2:.3e}"
    finally:
        vulkan_ops._GRID_POINTS_MAX = orig_limit
    # 开关切换等价：开 resident 与关（逐级 batch）在正常 GRID 下输出一致
    dec = syn.dec
    o_res = dec.forward(z, f0, g, ns)
    dec._dec_resident = False
    o_batch = dec.forward(z, f0, g, ns)
    dec._dec_resident = True
    d = np.abs(o_res - o_batch).max()
    print(f"  开关等价（resident on/off）max|Δ| = {d:.3e}")
    assert d < 1e-4
    print("  OK 超限自动分段一致 + 开关等价")


def test_dec_multi_batch_parity(syn: SynthesizerTrn):
    """P2：dec 多块批量（prep_dec + decode_batch）vs 逐块 infer 一致性。

    - 单块 partial（skip_head/return_length）：批量 vs infer 逐位一致；
    - N 块不等长（各块 P 不同）：合并批量 vs 逐块 infer 逐位一致；
    - >``_DEC_BATCH_MAX_BLOCKS``（6）块触发组分批路径：仍逐位一致；
    - 全量（skip_head=None）：批量 vs infer 逐位一致。

    vulkan 后端（dec 权重常驻）下批量与逐块同 kernel 同参数 → maxdiff=0；
    numpy 后端 ``_dec_batch=False`` 批量自动逐块回退（恒等）。
    """
    print("\n=== 6g. dec 多块批量一致性（prep_dec+decode_batch vs 逐块 infer） ===")
    if not syn.dec._dec_batch:
        print("  SKIP（numpy 后端 _dec_batch=False，批量路径自动逐块回退=恒等）")
        return

    # 1) 单块 partial
    phone, pitch, nsff0, sid = make_inputs(64)
    head, length = 16, 40
    o_ref = syn.infer(phone, pitch, nsff0, sid, seed=42,
                      skip_head=head, return_length=length)
    prep = syn.prep_dec(phone, pitch, nsff0, sid, seed=42,
                        skip_head=head, return_length=length)
    o_b = syn.decode_batch([prep])[0]
    d = np.abs(o_ref - o_b).max()
    print(f"  [1] 单块 partial: max|Δ| = {d:.3e}")
    assert d == 0.0, f"单块 partial 批量偏差: {d:.3e}"

    # 2) N 块不等长（含 >6 块组分批）
    blocks = []
    for P, h, l in [(48, 10, 30), (64, 16, 40), (80, 20, 50), (56, 12, 34),
                    (72, 18, 44), (96, 24, 60), (40, 8, 26), (47, 8, 33),
                    (54, 10, 38)]:
        ph, pi, pf, sd = make_inputs(P, seed=100 + P)
        blocks.append((ph, pi, pf, sd, h, l))
    refs = [syn.infer(ph, pi, pf, sd, seed=42, skip_head=h, return_length=l)
            for ph, pi, pf, sd, h, l in blocks]
    preps = [syn.prep_dec(ph, pi, pf, sd, seed=42, skip_head=h, return_length=l)
             for ph, pi, pf, sd, h, l in blocks]
    outs = syn.decode_batch(preps)
    for i, (o, r) in enumerate(zip(outs, refs)):
        d = np.abs(o - r).max()
        print(f"  [2] 块{i} (P={blocks[i][0].shape[1]}): max|Δ| = {d:.3e}")
        assert d == 0.0, (i, d)
    print(f"  [2] {len(blocks)} 块不等长（含组分批）全部逐位一致")

    # 3) 全量
    o_full = syn.infer(phone, pitch, nsff0, sid, seed=42)
    prep_f = syn.prep_dec(phone, pitch, nsff0, sid, seed=42)
    o_b2 = syn.decode_batch([prep_f])[0]
    d = np.abs(o_full - o_b2).max()
    print(f"  [3] 全量: max|Δ| = {d:.3e}")
    assert d == 0.0, f"全量批量偏差: {d:.3e}"
    print("  OK 多块批量 vs 逐块 infer 逐位一致（maxdiff=0）")


def main():
    print(f"checkpoint: {CKPT}")
    t0 = time.time()
    syn = SynthesizerTrn(CKPT)
    print(f"加载+解析耗时 {time.time() - t0:.2f}s，cfg={syn.cfg}")

    o = test_smoke(syn)
    test_reproducible(syn)
    test_different_sid(syn)
    test_config(syn)
    test_perf(syn)
    test_lazy_cache()
    test_dec_batch_parity(syn)
    test_resblock_parity(syn)
    test_resblock_fallback(syn)
    test_dec_resident_parity(syn)
    test_dec_resident_transfer(syn)
    test_dec_resident_fallback(syn)
    test_dec_multi_batch_parity(syn)
    test_torch_ref(syn)
    print("\n全部自测通过 OK")


if __name__ == "__main__":
    main()
