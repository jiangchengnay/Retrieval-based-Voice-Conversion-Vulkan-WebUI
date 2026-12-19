"""T3-a：训练图执行器 Python 封装（纯新增，默认不启用）。

作用：把判别器 forward 链（DiscriminatorS/P）交给 Zig 图执行器
（rvc_graph_create/run/destroy）整图一次提交，替代 Python 逐算子录制
（BatchRunner 簿记开销下沉 Zig）。复用 ``get_context()`` 单例引擎句柄，
权重走 ``wpers_get`` 常驻 buffer（零重传），输入每步覆写固定 buffer。

与 tape 链的兼容（J19 硬约束）：图执行器输出的中间 buffer 包装成
``BatchTensor(_runner=chain_br)``——backward 的 ``_resolve_input`` 校验
``x._runner is self``，用全局 chain br 包装后 GPU 链式 bp 直接消费图执行器
buffer（中间张量不出引擎，零上传）。record 的 out/x 均为 BatchTensor 且
与下游引用同一对象，bp 链 id 匹配。

生命周期：每判别器缓存 2 张图（A/B 双缓冲），D 步/G 步的两次 forward
（real/fake）交替使用，避免互覆中间值；backward 均在当步内完成，故中间
槽每步覆写安全。权重句柄（wpers）每步 refresh 只覆写内容、句柄不变，
图无需重建。

开关：RVC_TRAIN_GRAPH=1（判别器 forward 图化；默认 0 走现有 BatchRunner，
零回归）。
"""
from __future__ import annotations

import ctypes

import numpy as np

from runtime import _vulkan
from runtime.vulkan_ops import BatchTensor, get_context

# GraphNode 必须与 engine/src/graph.zig 的 extern struct 布局一致：
#   op: i32, a/b/c/out: i64, p: i64[11]
class GraphNode(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_int32),
        ("a", ctypes.c_int64),
        ("b", ctypes.c_int64),
        ("c", ctypes.c_int64),
        ("out", ctypes.c_int64),
        ("p", ctypes.c_int64 * 11),
    ]


class GraphHandle:
    """rvc_graph_handle（i64 指针），engine 生命周期内有效。"""

    __slots__ = ("_v",)

    def __init__(self, v: int):
        self._v = int(v)

    @property
    def value(self) -> int:
        return self._v


class _GraphFFI:
    """rvc_graph_* 的 ctypes 绑定（首次使用惰性初始化）。"""
    _init = False

    def __init__(self, dll):
        if not _GraphFFI._init:
            dll.rvc_graph_create.argtypes = [
                ctypes.c_int64, ctypes.POINTER(GraphNode), ctypes.c_int64]
            dll.rvc_graph_create.restype = ctypes.c_int64
            dll.rvc_graph_run.argtypes = [ctypes.c_int64, ctypes.c_int32]
            dll.rvc_graph_run.restype = ctypes.c_int32
            dll.rvc_graph_wait.argtypes = [ctypes.c_int64]
            dll.rvc_graph_wait.restype = ctypes.c_int32
            dll.rvc_graph_destroy.argtypes = [ctypes.c_int64]
            dll.rvc_graph_destroy.restype = ctypes.c_int32
            _GraphFFI._init = True
        self.dll = dll


class DiscGraph:
    """判别器整链图（S 或 P）：图句柄 + 固定槽位，run 一次整链。

    结构（与 forward_br 的 pairs 语义一致）：
      - in_buf: 输入槽（每步覆写）
      - slots: 中间/输出槽 [(buf_id, n)]（conv 输出；leaky 就地共用）
      - pairs: [(cbt_buf, lbt_shape), ...]（cbt=conv 输出槽，lbt 同槽）
      - post: (post_buf, post_shape)
    run(x, runner) → 返回 (pairs, post)：全部包装为 BatchTensor（runner 为
    chain br，J19 链匹配），backward 零上传消费这些槽位。
    """

    __slots__ = ("kind", "gh", "in_buf", "pairs", "post", "post_buf",
                 "shapes", "convs_p", "grunner",
                 "bwd_gh", "bwd_go", "bwd_fm", "bwd_out", "_last_bwd_ms",
                 "fm_clean")

    def __init__(self, grunner, kind: str, nodes, in_buf, pairs, post,
                 post_buf, shapes, convs_p, bwd=None):
        self.grunner = grunner
        self.kind = kind
        self.gh = grunner.build(nodes)
        self.in_buf = in_buf
        self.pairs = pairs          # [(conv_buf, conv_n, lbt_shape), ...]
        self.post = post            # (post_buf, post_n)
        self.post_buf = post_buf
        self.shapes = shapes        # [conv_shape, ...]（与 pairs 对齐）
        self.convs_p = convs_p      # [(s, p, gr) or (s, p), ...]（record 用）
        # T3-b/T3-c 后续：backward 图（S 链 conv1d_bwd；P 链 conv2d_bwd，
        # 5 算子/层——两者均由各自 _build_*_bwd 构建后 attach）。bwd 结构
        # 见 _build_s_bwd/_build_p_bwd 返回。
        self.bwd_gh = None
        self.bwd_go = None          # go 输入槽（post 输出梯度，每步覆写）
        self.bwd_fm = None          # [fm 槽×6]（各层 leaky 输出 FM 种子）
        self.bwd_out = None         # {key: buf}（gx_in/gw_i/gb_i/gx_post/gy_i）
        self.fm_clean = None        # T6b：内容全零的 FM 槽（dirty-skip 用）
        if bwd is not None:
            self._attach_bwd(bwd)

    def _attach_bwd(self, bwd) -> None:
        """挂接已构建的 backward 图（bwd_nodes + 槽位分配）。FM 槽已在
        _build_s_bwd 初始化为零（D 步无 FM 种子时图内 add 读零值，正确）；
        G 步按层覆写。

        fm_clean: 记录当前内容仍为全零的 FM 槽（构建时预零 → 初始全
        clean）。RVC_TRAIN_SKIP_FM_ZEROS=1 时 bwd_run 对 clean 槽跳过
        零上传（零语义等价：槽已是零，上传零无意义）；槽被非零种子覆写
        后移出 clean，下一次 v is None 必须重新置零。"""
        nodes, go, fm, out = bwd
        self.bwd_go = go
        self.bwd_fm = fm
        self.bwd_out = out
        self.bwd_gh = self.grunner.build(nodes)
        self.fm_clean = set(fm.keys())  # 构建时均预置零 → 全部 clean

    def run(self, x: np.ndarray, runner=None) -> tuple:
        """覆写输入 → 整链 run → 返回 ((pairs_bt, post_bt), fmap_shapes)。"""
        import os as _os2  # noqa: PLC0415
        import time as _tm  # noqa: PLC0415
        _m4e = _os2.environ.get("RVC_TRAIN_M4_PROBE", "0") == "1"
        _t0 = _tm.perf_counter() if _m4e else 0.0
        self.grunner.set_input(x, self.in_buf)
        _t1 = _tm.perf_counter() if _m4e else 0.0
        self.grunner.run(self.gh)
        if _m4e:
            from runtime import m4_probe as _mp  # noqa: PLC0415
            _mp.e_fwd_sync((_t1 - _t0) * 1000.0,
                           (_tm.perf_counter() - _t1) * 1000.0)
        if runner is None:
            from runtime.models import vits_train as _vt  # noqa: PLC0415
            runner = _vt._chain_br()
        pairs = []
        for i, (cbuf, cn, lshp) in enumerate(self.pairs):
            cbt = BatchTensor(runner, cbuf, self.shapes[i])
            lbt = BatchTensor(runner, cbuf, lshp)  # leaky 就地同槽
            pairs.append((cbt, lbt))
        pb = self.post_buf
        post_bt = BatchTensor(runner, pb, self.post[1])
        return pairs, post_bt

    def run_async(self, x: np.ndarray, runner=None) -> tuple:
        """R-T4：覆写输入 → async_run（不等待，入在途队列）→ 惰性包装。
        结果在调用方统一 wait_all() 后才可下载；引擎队列顺序执行保证
        RAW 安全。返回结构同 run()。"""
        import os as _os2  # noqa: PLC0415
        import time as _tm  # noqa: PLC0415
        _m4e = _os2.environ.get("RVC_TRAIN_M4_PROBE", "0") == "1"
        _t0 = _tm.perf_counter() if _m4e else 0.0
        self.grunner.set_input(x, self.in_buf)
        _t1 = _tm.perf_counter() if _m4e else 0.0
        self.grunner.async_run(self.gh)
        if _m4e:
            from runtime import m4_probe as _mp  # noqa: PLC0415
            _mp.e_fwd_async((_t1 - _t0) * 1000.0,
                            (_tm.perf_counter() - _t1) * 1000.0)
        if runner is None:
            from runtime.models import vits_train as _vt  # noqa: PLC0415
            runner = _vt._chain_br()
        pairs = []
        for i, (cbuf, cn, lshp) in enumerate(self.pairs):
            cbt = BatchTensor(runner, cbuf, self.shapes[i])
            lbt = BatchTensor(runner, cbuf, lshp)  # leaky 就地同槽
            pairs.append((cbt, lbt))
        pb = self.post_buf
        post_bt = BatchTensor(runner, pb, self.post[1])
        return pairs, post_bt

    def bwd_run(self, go_np, fm_list, runner=None) -> None:
        """T3-b：覆写 go/FM 槽 → 一次 run 整条 backward 链（结果留在
        bwd_out 槽，Python 侧用 bwd_take 包装成 BatchTensor）。fm_list 为
        {层 i: 种子 numpy}（缺省层上传 zeros——D 步无 FM 种子时 FM 槽必须
        置 0，避免残留 G 步值污染图内加法）。go 可为 BatchTensor 或 numpy。
        R-T4：env RVC_TRAIN_GRAPH_ASYNC=1 时转异步（bwd_run_async）。"""
        import os as _os2  # noqa: PLC0415
        if _os2.environ.get("RVC_TRAIN_GRAPH_ASYNC", "0") == "1":
            return self.bwd_run_async(go_np, fm_list, runner)
        import time as _tm  # noqa: PLC0415
        _t0 = _tm.perf_counter()
        # M4 埋点 C（a26ah §2.3）：同步路径六段 wall（C4 = g.run 阻塞全程 ★，
        # 与异步的 async_run 入队语义不同，字段名分列）。
        _m4c = _os2.environ.get("RVC_TRAIN_M4_PROBE", "0") == "1"
        if self.bwd_gh is None:
            raise RuntimeError(f"{self.kind} 图未构建 backward 段")
        if isinstance(go_np, BatchTensor):
            go_np = go_np.numpy()
        g = self.grunner
        _t_c1 = _tm.perf_counter()
        self._bwd_upload(g, go_np, fm_list)
        # T3-b：graph.run 内部 batchBegin 会清空 engine 未提交 ops——P 链
        # 逐层 bp 已录制进 chain br（同一 engine batch 队列），必须先提交，
        # 否则 P 链梯度全部丢失（D 步 conv_post 系统性差异根因）。
        from runtime.models import vits_train as _vt  # noqa: PLC0415
        _t_c2 = _tm.perf_counter()
        # 第二优先级 O1′：RVC_TRAIN_BWD_COMMIT_ASYNC=1 时 chain br 改为异步
        # 提交（不 fence-wait）；紧随的同步 g.run 的 fence 覆盖该批次，梯度
        # 不丢（批次已入队，不再是「未提交 op」）。默认 0 = 原行为逐位不变。
        _bwd_commit_async = _os2.environ.get(
            "RVC_TRAIN_BWD_COMMIT_ASYNC", "0") == "1"
        _vt._commit_chain_br(async_=_bwd_commit_async)
        _t_c3 = _tm.perf_counter()
        g.run(self.bwd_gh)
        _t_c4 = _tm.perf_counter()
        self._last_bwd_ms = (_t_c4 - _t0) * 1000.0  # TEMP-DBG
        if _m4c:
            from runtime import m4_probe as _mp  # noqa: PLC0415
            _mp.c_sync((_t_c1 - _t0) * 1000.0,      # C1 前置
                       (_t_c2 - _t_c1) * 1000.0,    # C2 上传
                       (_t_c3 - _t_c2) * 1000.0,    # C3 commit ★
                       (_t_c4 - _t_c3) * 1000.0,    # C4 g.run 阻塞 ★
                       (_t_c4 - _t0) * 1000.0)      # C5 总

    def bwd_run_async(self, go_np, fm_list, runner=None) -> None:
        """R-T4：bwd_run 的异步版——覆写 go/FM 槽 → async_run（不等待，
        入在途队列）；go/FM 同 bwd_run 语义（go 或 FM 项为 BatchTensor 时
        先 numpy 下载）。结果留在 bwd_out 槽；调用方在批量下载前统一
        wait_all()（引擎队列顺序执行保证链内 RAW 安全）。"""
        import os as _os2  # noqa: PLC0415
        import time as _tm  # noqa: PLC0415
        _t0 = _tm.perf_counter()
        # M4 埋点 C（a26ah §2.3）：异步路径六段（C4 = async_run 入队，应亚 ms；
        # 字段名与 c_sync 严格分列——语义不同，不可混）。
        _m4c = _os2.environ.get("RVC_TRAIN_M4_PROBE", "0") == "1"
        if self.bwd_gh is None:
            raise RuntimeError(f"{self.kind} 图未构建 backward 段")
        if isinstance(go_np, BatchTensor):
            go_np = go_np.numpy()
        g = self.grunner
        _t_c1 = _tm.perf_counter()
        self._bwd_upload(g, go_np, fm_list)
        from runtime.models import vits_train as _vt  # noqa: PLC0415
        _t_c2 = _tm.perf_counter()
        _vt._commit_chain_br()
        _t_c3 = _tm.perf_counter()
        g.async_run(self.bwd_gh)
        _t_c4 = _tm.perf_counter()
        self._last_bwd_ms = (_t_c4 - _t0) * 1000.0  # TEMP-DBG
        if _m4c:
            from runtime import m4_probe as _mp  # noqa: PLC0415
            _mp.c_async((_t_c1 - _t0) * 1000.0,     # C1 前置
                        (_t_c2 - _t_c1) * 1000.0,   # C2 上传
                        (_t_c3 - _t_c2) * 1000.0,   # C3 commit ★
                        (_t_c4 - _t_c3) * 1000.0,   # C4 async_run 入队
                        (_t_c4 - _t0) * 1000.0)     # C5 总

    def _bwd_upload(self, g, go_np, fm_list) -> None:
        """C2b-3：disc backward 的 go/FM 槽上传。

        收集本次 backward 需要覆写的全部槽位数组（等价于原逐槽
        ``set_input`` 序列），RVC_C2B3_ON=1 时一次 ``set_input_batch``
        合并提交（1 次 submit+fence/步·判别器），否则逐槽 set_input
        （原行为，逐位等价）。fm_clean 零槽追踪两路径共用；nil FM 槽
        与 BatchTensor 种子转换语义与 bwd_run_async 原实现一致。
        """
        import os as _os2  # noqa: PLC0415
        c2b3 = _os2.environ.get("RVC_C2B3_ON", "0") == "1"
        items = []
        if isinstance(go_np, BatchTensor):
            go_np = go_np.numpy()
        items.append((self.bwd_go, np.ascontiguousarray(
            np.asarray(go_np, np.float32))))
        fm = fm_list or {}
        # 第二优先级 O3：FM zeros 跳过默认开启（fm_clean 追踪保证零语义等价，
        # maxdiff=0 已验证）；显式设 0 可回退基线行为。
        _skip_fm = _os2.environ.get("RVC_TRAIN_SKIP_FM_ZEROS", "1") == "1"
        for i, fb in self.bwd_fm.items():
            v = fm.get(i)
            if v is None:
                # FM 槽构建时预置零；RVC_TRAIN_SKIP_FM_ZEROS=1 时若槽内容
                # 仍为全零（fm_clean 追踪），跳过零上传（零语义等价，省
                # 一次全零 upload）；被非零种子覆写后必须重新置零。
                if _skip_fm and i in self.fm_clean:
                    continue
                items.append((fb, np.zeros(int(np.prod(self.shapes[i])),
                                           np.float32)))
                self.fm_clean.add(i)
            else:
                if isinstance(v, BatchTensor):
                    v = v.numpy()
                items.append((fb, np.ascontiguousarray(
                    np.asarray(v, np.float32))))
                self.fm_clean.discard(i)
        if c2b3:
            g.set_input_batch(items)
        else:
            for bid, arr in items:
                g.set_input(arr, bid)

    def bwd_take(self, key, shape, runner=None):
        """把 bwd_out[key] 槽包装成 BatchTensor（_runner=chain br，J19）。"""
        if runner is None:
            from runtime.models import vits_train as _vt  # noqa: PLC0415
            runner = _vt._chain_br()
        return BatchTensor(runner, self.bwd_out[key], shape)

    def destroy(self) -> None:
        g = self.grunner
        g.destroy(self.gh)
        g.free(self.in_buf)
        for (cbuf, _cn, _l) in self.pairs:
            g.free(cbuf)
        g.free(self.post_buf)
        if self.bwd_gh is not None:
            g.destroy(self.bwd_gh)
            if self.bwd_go:
                g.free(self.bwd_go)
            for _k, f in (self.bwd_fm or {}).items():
                g.free(f)
            for _k, b in (self.bwd_out or {}).items():
                g.free(b)


class DecGraph:
    """T3-c：dec 前向整链单图（conv_pre + cond add + 4×ups(leaky+convT+
    noise+add) + 12×ResBlock + leaky(0.01) + conv_post）。

    所有权重/输入均为固定槽：每训练步 ``set_input`` 覆写最新值（deweight
    每步产生新数组 → 结点若绑定 wpers 常驻句柄会随数组 id 失效，故绑固定
    槽 id、内容每步覆写；上传数 = _forward_br 同权重一次/步，无额外开销）。
    ÷3 用图内 mul_inplace（预填 1/3 常量槽），消除 _forward_br 每段 numpy
    断链下载 + 再上传。tanh 仍 Python（tape.tanh）。

    槽命名见 ``_build_dec``；``outs`` 为 record 包装点（同一 buffer 多个
    条目 = 多个 BatchTensor 对象，J19 就地覆写后 out/x 引用分离）。
    """

    __slots__ = ("kind", "grunner", "gh", "in_z", "in_cond", "in_har",
                 "wslots", "outs", "one_third", "key",
                 "bwd_gh", "bwd_go", "bwd_out", "bwd_built", "bwd_zero",
                 "bwd_zero_bufs")

    def __init__(self, grunner, key, gh, in_z, in_cond, in_har, wslots,
                 outs, one_third):
        self.kind = "dec"
        self.grunner = grunner
        self.key = key
        self.gh = gh
        self.in_z = in_z
        self.in_cond = in_cond
        self.in_har = in_har
        self.wslots = wslots
        self.outs = outs
        self.one_third = one_third
        # C 路线 P4：dec 反向图（懒构建，RVC_TRAIN_GRAPH_DEC_BWD=1 时启用）
        self.bwd_gh = None
        self.bwd_go = None
        self.bwd_out = None
        self.bwd_built = False
        self.bwd_zero = []
        self.bwd_zero_bufs = []

    def ensure_bwd(self, dec, cfg, B, Tf, har_L):
        """懒构建 dec 反向图并挂到本 DecGraph（幂等）。返回 (go_buf, out)。"""
        if self.bwd_built:
            return self.bwd_go, self.bwd_out
        g = self.grunner
        nodes, go_buf, out = g._build_dec_bwd(dec, cfg, B, Tf, har_L, self)
        self.bwd_gh = g.build(nodes)
        self.bwd_go = go_buf
        self.bwd_out = out
        self.bwd_built = True
        self.bwd_zero = list(getattr(self, "bwd_zero_bufs", []))
        return go_buf, out

    def bwd_take(self, name, shape):
        from runtime.vulkan_ops import BatchTensor  # noqa: PLC0415
        from runtime.models import vits_train as _vt  # noqa: PLC0415
        return BatchTensor(_vt._chain_br(), self.bwd_out[name], shape)

    def destroy(self) -> None:
        g = self.grunner
        g.destroy(self.gh)
        g.free(self.in_z)
        g.free(self.in_cond)
        g.free(self.in_har)
        for _k, b in self.wslots.items():
            g.free(b)
        seen = set()
        for _k, (b, _s) in self.outs.items():
            if b not in seen:
                seen.add(b)
                g.free(b)
        for b in self.one_third:
            g.free(b)
        if self.bwd_gh is not None:
            g.destroy(self.bwd_gh)
            if self.bwd_go:
                g.free(self.bwd_go)
            for _k, b in (self.bwd_out or {}).items():
                g.free(b)


class EncGraph:
    """T3-d：TextEncoderTrain 前向分段图集（emb + 6 层 × 6 段 + proj = 38 图）。

    引擎无 3D/4D transpose/reshape/pad/slice/embedding 图 op、matmul 仅 2D
    无 trans_b、mul/add 无广播 → 链被切成分段图，段间 Python 衔接（下载/
    视图/预乘/预填/上传）。段内算子与 BatchRunner 同 kernel（位级一致）。

    所有权重/输入为固定槽：每训练步 ``set_input`` 覆写（权重每步 deweight
    新数组 → 绑槽 id 不随数组对象变化）。``ghs`` name→GraphHandle（emb、
    ``l{i}.g1..g5d``、proj）；``slots`` 为 Python 侧覆写/预填的输入与中间
    槽；``outs`` 为 record 包装点（同一 buffer 多条目 = 多个 BatchTensor
    对象，J19 就地覆写后 out/x 引用分离）；``wslots`` 权重槽。见
    ``_build_enc`` 槽命名。
    """

    __slots__ = ("kind", "grunner", "key", "ghs", "slots", "wslots", "outs",
                 "bwd_gh", "bwd_go", "bwd_out", "bwd_built", "bwd_zero")

    def __init__(self, grunner, key, ghs, slots, wslots, outs):
        self.kind = "enc"
        self.grunner = grunner
        self.key = key
        self.ghs = ghs
        self.slots = slots
        self.wslots = wslots
        self.outs = outs
        # C 路线 enc_p 反向图（懒构建，RVC_TRAIN_GRAPH_ENC_BWD=1 启用）
        self.bwd_gh = None
        self.bwd_go = None
        self.bwd_out = None
        self.bwd_built = False
        self.bwd_zero = []

    def ensure_bwd(self, enc, cfg, B, P, phone_dim):
        """懒构建 enc_p 反向分段图（proj + 每层 dense）并挂到本 EncGraph。

        返回 dict：
          {"proj_gh": gh, "proj_out": {...}, "stats_g": buf,
           "dense_ghs": [gh_i], "dense_out": [{...}], "gx_in": [buf_i]}
        时序：proj_gh.run → 层 L-1..0 逐层 dense_ghs[i].run → host attention
        12 步 + conv_q/k/v bwd → 下一层 gx_in set_input。
        """
        if self.bwd_built:
            return self.bwd_out
        g = self.grunner
        hid = int(cfg.hidden)
        n_emb = int(B * hid * P)
        L = int(cfg.n_layers)
        xmask_buf = self.slots["xmask"]
        stats_g = g.alloc(int(B * 2 * hid * P))
        # gx_chain[k] = 层 (L-1-k) 输入的梯度（k=0..L）
        # gx_chain[0] = proj 输出；gx_chain[L] = 最终 emb 输入梯度
        gx_chain = [g.alloc(n_emb) for _ in range(L + 1)]
        proj_nodes, proj_out = g._build_enc_proj_bwd(
            enc, cfg, B, P, self, stats_g, xmask_buf, gx_chain[0])
        proj_gh = g.build(proj_nodes)
        dense_a_ghs = []
        dense_a_out = []
        dense_b_ghs = []
        dense_b_out = []
        qkv_ghs = []
        qkv_out = []
        gy1_bufs = []
        for i_idx, i in enumerate(reversed(range(L))):
            # a 段：ln2 + conv_2 → gx_y1r，同时产出 gy1 槽（host 填掩码）
            dan, dao = g._build_enc_dense_bwd(
                enc, cfg, B, P, i, self, gx_chain[i_idx])
            dense_a_ghs.append(g.build(dan))
            dense_a_out.append(dao)
            gy1_bufs.append(dao[f"l{i}.gx_y1"])
            # b 段：conv_1 + add + ln1 + conv_o → gx_out / gx_attn_in
            dbn, dbo = g._build_enc_dense_bwd_b(
                enc, cfg, B, P, i, self, dao[f"l{i}.gx_y1"],
                dao[f"l{i}.g_ln2_hp"])
            dense_b_ghs.append(g.build(dbn))
            dense_b_out.append(dbo)
            # qkv 图：go 槽由接线层填（attention 12 步结果）
            qn, qo = g._build_enc_qkv_bwd(
                enc, cfg, B, P, i, self, dbo[f"l{i}.gx_out"],
                gx_chain[i_idx + 1])
            qkv_ghs.append(g.build(qn))
            qkv_out.append(qo)
        self.bwd_gh = proj_gh
        self.bwd_out = {
            "proj_gh": proj_gh,
            "proj_out": proj_out,
            "stats_g": stats_g,
            "dense_a_ghs": dense_a_ghs,
            "dense_a_out": dense_a_out,
            "dense_b_ghs": dense_b_ghs,
            "dense_b_out": dense_b_out,
            "qkv_ghs": qkv_ghs,
            "qkv_out": qkv_out,
            "gx_chain": gx_chain,
            "gy1_bufs": gy1_bufs,
        }
        self.bwd_built = True
        self.bwd_zero = []
        return self.bwd_out

    def bwd_take(self, name, shape, runner=None):
        from runtime.vulkan_ops import BatchTensor  # noqa: PLC0415
        if runner is None:
            from runtime.models import vits_train as _vt  # noqa: PLC0415
            runner = _vt._chain_br()
        return BatchTensor(runner, self.bwd_out[name], shape)

    def destroy(self) -> None:
        g = self.grunner
        for gh in self.ghs.values():
            g.destroy(gh)
        seen = set()
        for _k, b in self.wslots.items():
            if b not in seen:
                seen.add(b)
                g.free(b)
        for _k, b in self.slots.items():
            if b not in seen:
                seen.add(b)
                g.free(b)
        for _k, (b, _s) in self.outs.items():
            if b not in seen:
                seen.add(b)
                g.free(b)
        if self.bwd_gh is not None:
            g.destroy(self.bwd_gh)
            if isinstance(self.bwd_out, dict):
                po = self.bwd_out.get("proj_out") or {}
                for _k, b in po.items():
                    g.free(b)
                g.free(self.bwd_out["stats_g"])
                for gh in self.bwd_out.get("dense_ghs") or []:
                    g.destroy(gh)
                for do in self.bwd_out.get("dense_a_out") or []:
                    for _k, b in do.items():
                        g.free(b)
                for gh in self.bwd_out.get("dense_b_ghs") or []:
                    g.destroy(gh)
                for do in self.bwd_out.get("dense_b_out") or []:
                    for _k, b in do.items():
                        g.free(b)
                for gh in self.bwd_out.get("dense_a_ghs") or []:
                    g.destroy(gh)
                for gh in self.bwd_out.get("qkv_ghs") or []:
                    g.destroy(gh)
                for qo in self.bwd_out.get("qkv_out") or []:
                    for _k, b in qo.items():
                        g.free(b)
                for b in self.bwd_out.get("gx_chain") or []:
                    g.free(b)


class GraphRunner:
    """图执行器封装：build 一次编译，run 整图一次提交。"""

    def __init__(self, ctx=None):
        self.ctx = ctx or get_context()
        self.ffi = _GraphFFI(_vulkan.get_dll())
        self.dll = self.ffi.dll
        self._disc_cache = {}       # key → [DiscGraph_A, DiscGraph_B]
        self._dec_cache = {}        # key → DecGraph（T3-c 单图）
        self._enc_cache = {}        # key → EncGraph（T3-d 分段图集）
        self._last_async = None     # R-T3：最近 async_run 的图句柄（wait_all 用）
        self.bwd_fold = []          # T6b：判别器 bwd 折叠共享 buffer（RVC_TRAIN_DISC_SINGLE_BUF）

    # -- 基础资源 ------------------------------------------------------
    def alloc(self, nfloats: int) -> int:
        """分配 nfloats 个 f32 的 DEVICE_LOCAL buffer（零上传）。"""
        if nfloats <= 0:
            raise ValueError(f"alloc 大小非法: {nfloats}")
        return self.ctx.mem_alloc(int(nfloats) * 4)

    def free(self, buf: int) -> None:
        try:
            self.ctx.free(buf)
        except RuntimeError:
            pass

    # -- 图生命周期 ------------------------------------------------------
    def build(self, nodes) -> GraphHandle:
        """nodes: [(op, a, b, c, out, p_tuple11), ...] → 编译图（深拷贝）。"""
        arr = (GraphNode * len(nodes))()
        for i, (op, a, b, c, out, p) in enumerate(nodes):
            nd = arr[i]
            nd.op = int(op)
            nd.a = int(a)
            nd.b = int(b)
            nd.c = int(c)
            nd.out = int(out)
            for j, pj in enumerate(p):
                nd.p[j] = int(pj)
        gh = self.dll.rvc_graph_create(self.ctx._handle, arr, len(nodes))
        if gh <= 0:
            raise RuntimeError(f"graph create failed: {_vulkan.last_error()}")
        return GraphHandle(gh)

    def run(self, g: GraphHandle) -> None:
        rc = self.dll.rvc_graph_run(g.value, 0)
        if rc != 0:
            raise RuntimeError(f"graph_run: rc={rc} err={_vulkan.last_error()}")

    def async_run(self, g: GraphHandle) -> None:
        """R-T3：异步提交（rvc_graph_run async=1 → engine batchCommitAsync，
        不等待）；结果在 wait_all() 后可用。可在途叠加多个图（MAX_INFLIGHT=4）。"""
        rc = self.dll.rvc_graph_run(g.value, 1)
        if rc != 0:
            raise RuntimeError(f"graph_run(async): rc={rc} err={_vulkan.last_error()}")
        self._last_async = g

    def wait_all(self) -> None:
        """R-T3：等待全部在途异步图完成（engine-wide wait；需任意有效图句柄，
        无在途时 no-op）。"""
        g = getattr(self, "_last_async", None)
        if g is None or g.value <= 0:
            return
        import os as _os2  # noqa: PLC0415
        import time as _tm  # noqa: PLC0415
        _m4e = _os2.environ.get("RVC_TRAIN_M4_PROBE", "0") == "1"
        _t0 = _tm.perf_counter() if _m4e else 0.0
        rc = self.dll.rvc_graph_wait(g.value)
        if _m4e:
            from runtime import m4_probe as _mp  # noqa: PLC0415
            _mp.e_wait_all((_tm.perf_counter() - _t0) * 1000.0)
        if rc != 0:
            raise RuntimeError(f"graph_wait: rc={rc} err={_vulkan.last_error()}")

    def destroy(self, g: GraphHandle) -> None:
        if g is not None and g.value > 0:
            rc = self.dll.rvc_graph_destroy(g.value)
            if rc != 0:
                # P1-002：原先忽略返回码——图销毁失败（GPU 错误）静默丢失
                import sys as _sg  # noqa: PLC0415
                print(f"[P1-002] graph_destroy rc={rc} err={_vulkan.last_error()}",
                      file=_sg.stderr, flush=True)

    # -- 输入覆写 --------------------------------------------------------
    def set_input(self, a: np.ndarray, buf_id: int) -> None:
        """把输入数组覆写进固定 buffer（全量覆写安全）。"""
        a = np.ascontiguousarray(a, dtype=np.float32)
        n = a.size
        dll = _vulkan.get_dll()
        dll.rvc_mem_upload_to.argtypes = [ctypes.c_int64,
                                          ctypes.POINTER(ctypes.c_float),
                                          ctypes.c_int64, ctypes.c_int64]
        dll.rvc_mem_upload_to.restype = ctypes.c_int32
        rc = dll.rvc_mem_upload_to(self.ctx._handle, a.ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)), n, int(buf_id))
        if rc != 0:
            from runtime import _vulkan as _vk2  # noqa: PLC0415
            raise RuntimeError(f"set_input upload_to rc={rc} "
                               f"n={n} buf={buf_id} err={_vk2.last_error()}")

    def set_input_batch(self, items) -> None:
        """C2b-3：批量覆写上传（纯 Python 批合并，0 改 Zig）。

        ``items = [(buf_id, np_array), ...]``——逐项语义与 ``set_input``
        等价（各 buffer 覆写相互独立、无数据依赖，与提交顺序无关，字节
        级一致），但合并为一次 ``rvc_mem_upload_to_batch``（一次 staging
        memcpy + 一次 cmd 提交 + 一次 fence 等待），消除逐次 set_input
        各自的 submit+fence 固定开销（M4：5.42ms/次 × 36 次/步 = 195ms/
        步）。按 staging 容量自动分批（VulkanContext._batch_upload，
        ≤64MB/批）。数组内容在返回前同步完成上传，调用方可安全释放。
        """
        if not items:
            return
        norm = [(int(bid), np.ascontiguousarray(np.asarray(a, np.float32)))
                for bid, a in items]
        self.ctx._batch_upload(norm)

    # -- 权重常驻 --------------------------------------------------------
    def _wpers_id(self, w: np.ndarray) -> int:
        """权重常驻 buffer 句柄（wpers_get 缓存，id 即 PersistentBuffer.id）。"""
        from runtime.vulkan_ops import wpers_get  # noqa: PLC0415
        from runtime.models import vits_train as _vt  # noqa: PLC0415
        pb = wpers_get(w, _vt._chain_br(), "d")
        if pb.id is None:
            raise RuntimeError("wpers buffer 已释放")
        return int(pb.id)

    # -- 判别器图（双缓冲缓存：T3-a）------------------------------------
    def _build_s_bwd(self, meta, convs, post_w, post_b, L_in, slots, in_buf,
                     B=1):
        """S 链 backward 图（39 节点）。meta: [(c_in, ci_g, L, co, k, s, p)]。

        数据流（从后往前，直接消费 fwd 槽位，leaky 就地覆写后符号判据
        等价——slope>0 保号）：
          go_buf → post_bwd(op24/25/26, groups=1, x=slots[5]) → gx_post
          copy gx_post→go6 + addInplace FM5 → leaky6_bwd(op22, x=slots[5])
          → gy5 → conv6_bwd(op24/25/26, x=slots[4], w=convs[5]) → gx4
          copy gx4→go5 + add FM4 → leaky5_bwd → gy4 → conv5_bwd → gx3 ...
          → conv1_bwd(x=in_buf) → gxin
        FM 加在独立 copy 槽（不污染 gx 输出槽——Python 侧 bp 返回纯梯度）。
        返回 (bwd_nodes, go_buf, fm_bufs, bwd_out)。
        """
        import os as _os  # noqa: PLC0415
        LRELU_SLOPE_BITS = 0x3DCCCCCD
        nodes = []
        out = {}
        # 各层输出长度（与 fwd slots 对齐）：lo_list[i] = conv_{i+1} 输出长度
        lo_list = [(L + 2 * p - k) // s + 1 for (_, _, L, _, k, s, p) in meta]
        # --- post conv1d_bwd（groups=1：c_in=1024, c_in_g=1024）---
        # post 输入 = leaky6 输出 = conv6 输出（形状 shapes[5]，长度 lo_list[-1]）
        L6 = lo_list[-1]                     # post 输入长度
        n_post = B * 1 * L6                  # post 输出长度 = L6（k3 s1 p1）
        go_buf = self.alloc(n_post)
        fm_bufs = {}
        gx_post = self.alloc(B * 1024 * L6)         # 到 leaky6 输出的梯度
        gw_post = self.alloc(int(np.prod(np.asarray(post_w).shape)))
        gb_post = self.alloc(int(np.prod(np.asarray(post_b).shape)))
        post_w_id = self._wpers_id(post_w)
        for op, ob in ((24, gx_post), (25, gw_post), (26, gb_post)):
            nodes.append((op, slots[5], post_w_id, go_buf, 0,
                          (B, 1024, 1024, L6, 1, 3, 1, 1, 1, ob, 1)))
        # --- leaky6_bwd：go = gx_post + FM5（copy 到独立槽再加，保 gx_post 纯）---
        n6 = B * meta[-1][3] * lo_list[-1]   # conv6 输出 = shapes[5]
        # T6b①：RVC_TRAIN_DISC_SINGLE_BUF=1 → go 槽折叠。go6/go5..go1 的
        # 生命周期串行（copy→add→leaky 同段即死，下一层 conv 段之后才写
        # 下一个 go 槽），共享一个 max-size buffer 安全（引擎 BufferTooSmall
        # 校验只要求 bytes≥n*4，节点按各自 n 读写前 n 元素）。
        _fold = _os.environ.get("RVC_TRAIN_DISC_SINGLE_BUF", "0") == "1"
        if _fold:
            _go_ns = [n6] + [B * meta[i - 1][3] * lo_list[i - 1]
                             for i in range(5, 0, -1)]
            go6 = self.alloc(max(_go_ns))
            self.bwd_fold.append(go6)
        else:
            go6 = self.alloc(n6)
        fm_bufs[5] = self.alloc(n6)
        self.set_input(np.zeros(n6, np.float32), fm_bufs[5])
        nodes.append((7, go6, gx_post, 0, 0, (n6,) + (0,) * 10))     # copy(dst=go6, src=gx_post)
        nodes.append((3, go6, fm_bufs[5], 0, 0, (n6,) + (0,) * 10))   # go6 += FM5
        gy5 = self.alloc(n6)
        out["gy5"] = gy5
        nodes.append((22, go6, slots[5], gy5, 0,
                      (n6, LRELU_SLOPE_BITS) + (0,) * 9))
        # --- 5..0 层（leaky_i bwd + conv_i bwd）---
        for i in range(5, -1, -1):
            # conv_{i+1} bwd：x=slots[i]（i>0）或 in_buf（i=0），go=gy_i
            _c_in, _ci_g, _L, co, k, s, p = meta[i]
            lo = lo_list[i]
            if i > 0:
                c_in = meta[i - 1][3]            # conv_i 输入通道（=上一层 co）
                L_in_i = lo_list[i - 1]
                gx_i = self.alloc(B * c_in * L_in_i)  # 到 leaky_i 输出的梯度
                x_ref = slots[i - 1]
            else:
                c_in = 1
                L_in_i = L_in
                gx_i = self.alloc(B * 1 * L_in)  # gxin（到输入的梯度）
                x_ref = in_buf
            gy_i = gy5 if i == 5 else out[f"gy{i}"]
            w_i_id = self._wpers_id(convs[i][0])
            ci_g = int(np.asarray(convs[i][0]).shape[1])
            k_i = int(np.asarray(convs[i][0]).shape[2])
            gw_i = self.alloc(int(np.prod(np.asarray(convs[i][0]).shape)))
            gb_i = self.alloc(int(np.prod(np.asarray(convs[i][1]).shape)))
            for op, ob in ((24, gx_i), (25, gw_i), (26, gb_i)):
                nodes.append((op, x_ref, w_i_id, gy_i, 0,
                              (B, c_in, ci_g, L_in_i, co, k_i, s, p, p, ob,
                               1)))
            out[f"gx{i - 1 if i > 0 else 'in'}"] = gx_i
            out[f"gw{i}"] = gw_i
            out[f"gb{i}"] = gb_i
            if i == 0:
                break
            # leaky_i bwd：go = gx_i + FM_{i-1}（copy 到独立槽再加，保 gx_i 纯）
            # go_i/FM 槽大小 = leaky_i 输出 = conv_i 输出 = shapes[i-1]
            n_i = B * meta[i - 1][3] * lo_list[i - 1]
            go_i = go6 if _fold else self.alloc(n_i)
            fm_bufs[i - 1] = self.alloc(n_i)
            self.set_input(np.zeros(n_i, np.float32), fm_bufs[i - 1])
            nodes.append((7, go_i, gx_i, 0, 0, (n_i,) + (0,) * 10))
            nodes.append((3, go_i, fm_bufs[i - 1], 0, 0,
                          (n_i,) + (0,) * 10))
            gy_prev = self.alloc(n_i)
            out[f"gy{i - 1}"] = gy_prev
            nodes.append((22, go_i, slots[i - 1], gy_prev, 0,
                          (n_i, LRELU_SLOPE_BITS) + (0,) * 9))
        out["gx_post"] = gx_post
        out["gw_post"] = gw_post
        out["gb_post"] = gb_post
        return (nodes, go_buf, fm_bufs, out)

    def _build_s(self, convs, post_w, post_b, L_in, B=1):
        """构建一张 DiscriminatorS 链图（13 节点 + 33 节点 backward 段）。

        convs: [(w, b, s, p, gr), ...]×6；post conv1d k=3 s=1 pad=1。
        backward 段（T3-b）：post conv1d_bwd（op24/25/26 groups=1）+6×
        (leaky_bwd op22 + conv1d_groups_bwd op24/25/26) + FM 就地加（op3）。
        消费 fwd 槽位（leaky 就地覆写后符号判据等价）+ wpers 权重 + go/FM
        输入槽；输出 gx_in/gw_i/gb_i/gx_post/gy_i 槽（bwd_out 映射）。
        """
        nodes = []
        slots = []
        in_buf = self.alloc(B * 1 * L_in)   # 输入槽
        cur = in_buf
        w_bufs = [self._wpers_id(w) for (w, _, _, _, _) in convs]
        b_bufs = [self._wpers_id(b) for (_, b, _, _, _) in convs]
        pairs = []
        shapes = []
        convs_p = []
        L = L_in
        meta = []   # (c_in, ci_g, L, co, k, s, p) per conv（bwd 构建用）
        for i, ((w, b, s, p, gr), wb, bb) in enumerate(
                zip(convs, w_bufs, b_bufs)):
            co, ci_g, k = w.shape
            c_in = ci_g * gr
            Lo = (L + 2 * p - k) // s + 1
            o_buf = self.alloc(B * co * Lo)
            slots.append(o_buf)
            nodes.append((23, cur, wb, bb, 0,
                          (B, c_in, ci_g, L, co, k, s, p, p, o_buf)))
            nodes.append((6, o_buf, 0, 0, 0, (B * co * Lo, 0x3DCCCCCD)))
            pairs.append((o_buf, B * co * Lo, (B, co, Lo)))
            shapes.append((B, co, Lo))
            convs_p.append((s, p, gr))
            meta.append((c_in, ci_g, L, co, k, s, p))
            cur, L = o_buf, Lo
        n_post = B * 1 * (L + 2 * 1 - 3 + 1)
        po = self.alloc(n_post)
        nodes.append((2, cur, self._wpers_id(post_w), self._wpers_id(post_b),
                      0, (B, 1024, L, 1, 3, 1, 1, 1, 1, po)))
        dg = DiscGraph(self, "S", nodes, in_buf, pairs, (po, (B, 1, L + 2 - 3 + 1)),
                       po, shapes, convs_p)
        bwd = self._build_s_bwd(meta, convs, post_w, post_b, L_in, slots,
                                in_buf, B=B)
        dg._attach_bwd(bwd)
        return dg

    def _build_p_bwd(self, meta_p, convs, post_w, post_b, H_in, W_in, slots,
                     in_buf, B=1):
        """P 链 backward 图（T3-c 后续：判别器 P 链 backward 整链图执行器化）。

        meta_p: [(O_i, OH_i, OW_i)]×5（conv_{i+1} 输出形状，与 fwd slots 对齐）；
        post 输出 (1, OHp, OWp)（stride=1 pad=1 k=3 → OHp=OH4、OWp=OW4）。

        数据流（从后往前，与 conv2d_backward 链式分支 L4203-4221 逐位一致）：
          go_buf → [op20 transpose_b + op28 conv_t2d + op29 im2col_2d
                    + op1 matmul + op21 reduce_rows]（post，5 算子）
          copy gx_post→go5 + addInplace FM4 → leaky5_bwd(op22, x=slots[4])
          → gy5 → conv5_bwd(5 算子, x=slots[3], go=gy5) → gx4
          copy gx4→go4 + add FM3 → leaky4_bwd → gy4 → conv4_bwd → gx3 ...
          → conv1_bwd(x=in_buf) → gxin
        每层 conv2d_bwd 5 算子（与链式 br 同 engine kernel、同参数）：
          go_r=op20 transpose_b(go.reshape(B,O,OH*OW), B,O,OH*OW) [O,B*OH*OW]
          gx =op28 conv_t2d(go, w)：c 槽打包 opad（低 32 位 opad_h、高 32 位
                opad_w；bwd gx 无 bias，c 槽闲置复用为数值参数），out=gx 槽；
                p0=B p1=O(=c_in) p2=OH p3=OW p4=c_in(=c_out) p5=KH p6=KW
                p7=sh p8=sw p9=ph p10=pw；h_out/w_out 引擎几何推导
          xw =op29 im2col_2d(x)：12 维超 p[11] 槽 → c 槽复用 pw（数值，恒 0）；
                p0=B p1=C p2=H p3=W p4=OH p5=OW p6=KH p7=KW p8=sh p9=sw
                p10=ph
          gw =op1 matmul(go_r, xw) [O, C*KH*KW]
          gb =op21 reduce_rows(go_r) [O]
        opad（conv2d_backward L4181-4184 同式）：len_h=(OH-1)*sh-2*ph+KH，
        opad_h=H-len_h（P 层 stride_h=3 → (H-1)%3 ∈ {0,1,2}<sh 恒过引擎
        校验）；opad_w=W-((OW-1)*sw-2*pw+KW)=0（stride_w=1、fwd OW=W）。
        FM 加在独立 copy 槽（不污染 gx 输出槽——Python 侧 bp 返回纯梯度）。
        返回 (bwd_nodes, go_buf, fm_bufs, bwd_out)。
        """
        import os as _os  # noqa: PLC0415
        LRELU_SLOPE_BITS = 0x3DCCCCCD
        nodes = []
        out = {}
        fm_bufs = {}
        O4, OH4, OW4 = meta_p[4]          # conv5 输出（post 输入）
        OHp, OWp = OH4, OW4               # post stride=1 pad=1 k=3 → 同尺寸
        # T6b①：RVC_TRAIN_DISC_SINGLE_BUF=1 → 中间槽折叠两组。
        # 组X（go_r/go 系）：go_r_post, go5, go_r_i, go_i——生命周期串行
        # （各自 transpose/copy 写 → matmul/reduce 或 leaky 读后即死，下一
        # 段才写下一个），共享一个 max buffer。组Y（xw 系）：xw_post, xw_i
        # 同理串行。组X 与组Y 必须分离：matmul(op1) 同时读 go_r_i 与 xw_i。
        _fold = _os.environ.get("RVC_TRAIN_DISC_SINGLE_BUF", "0") == "1"
        if _fold:
            _x_sizes = [B * 1 * OHp * OWp, B * O4 * OH4 * OW4]   # go_r_post, go5
            _y_sizes = [B * OHp * OWp * O4 * 3]                  # xw_post
            for i in range(4, -1, -1):
                O_i, OH_i, OW_i = meta_p[i]
                _x_sizes.append(B * O_i * OH_i * OW_i)           # go_r_i
                _c_in_y = meta_p[i - 1][0] if i > 0 else 1
                _y_sizes.append(B * OH_i * OW_i * _c_in_y * 5)   # xw_i
                if i > 0:
                    _c_in, _H, _W = meta_p[i - 1]
                    _x_sizes.append(B * _c_in * _H * _W)         # go_i
            x_fold = self.alloc(max(_x_sizes))
            y_fold = self.alloc(max(_y_sizes))
            self.bwd_fold += [x_fold, y_fold]
        else:
            x_fold = y_fold = None
        # --- post conv2d_bwd（5 算子）---
        go_buf = self.alloc(B * 1 * OHp * OWp)          # post 输出梯度输入槽
        go_r_post = x_fold if _fold else self.alloc(B * 1 * OHp * OWp)
        nodes.append((20, go_buf, 0, go_r_post, 0,
                      (B, 1, OHp * OWp) + (0,) * 8))
        gx_post = self.alloc(B * O4 * OH4 * OW4)        # [B, O4, OH4, OW4]
        # opad：len_h=(OHp-1)*1-2*1+3=OHp → opad_h=OH4-OHp=0；opad_w=0
        nodes.append((28, go_buf, self._wpers_id(post_w), 0, gx_post,
                      (B, 1, OHp, OWp, O4, 3, 1, 1, 1, 1, 0)))
        xw_post = y_fold if _fold else self.alloc(B * OHp * OWp * O4 * 3)
        nodes.append((29, slots[4], 0, 0, xw_post,
                      (B, O4, OH4, OW4, OHp, OWp, 3, 1, 1, 1, 1)))
        gw_post = self.alloc(O4 * 3)                   # [1, O4*3]
        nodes.append((1, go_r_post, xw_post, gw_post, 0,
                      (1, B * OHp * OWp, O4 * 3)))
        gb_post = self.alloc(1)                        # [1]
        nodes.append((21, go_r_post, 0, gb_post, 0, (1, B * OHp * OWp)))
        # --- leaky5_bwd：go = gx_post + FM4（copy 独立槽再加，保 gx_post 纯）---
        n5 = B * O4 * OH4 * OW4
        go5 = x_fold if _fold else self.alloc(n5)
        fm_bufs[4] = self.alloc(n5)
        self.set_input(np.zeros(n5, np.float32), fm_bufs[4])
        nodes.append((7, go5, gx_post, 0, 0, (n5,) + (0,) * 10))
        nodes.append((3, go5, fm_bufs[4], 0, 0, (n5,) + (0,) * 10))
        gy5 = self.alloc(n5)
        out["gy4"] = gy5
        nodes.append((22, go5, slots[4], gy5, 0,
                      (n5, LRELU_SLOPE_BITS) + (0,) * 9))
        # --- 4..0 层（conv2d_bwd 5 算子 + leaky_i bwd + FM 加）---
        for i in range(4, -1, -1):
            O_i, OH_i, OW_i = meta_p[i]   # conv_{i+1} 输出（go 形状）
            if i > 0:
                c_in, H, W = meta_p[i - 1]   # conv_i 输入 = 上一层输出
                gx_i = self.alloc(B * c_in * H * W)
                x_ref = slots[i - 1]
            else:
                c_in, H, W = 1, H_in, W_in
                gx_i = self.alloc(B * 1 * H_in * W_in)   # gxin（到输入梯度）
                x_ref = in_buf
            gy_i = out[f"gy{i}"]            # conv_{i+1} 输入梯度 = leaky_{i+1} 输出
            w_i_id = self._wpers_id(convs[i][0])
            len_h = (OH_i - 1) * 3 - 2 * 2 + 5          # sh=3 ph=2 KH=5
            opad_h = int(H - len_h)
            c_pack = opad_h | (0 << 32)                # opad_w 恒 0
            nodes.append((28, gy_i, w_i_id, c_pack, gx_i,
                          (B, O_i, OH_i, OW_i, c_in, 5, 1, 3, 1, 2, 0)))
            xw_i = y_fold if _fold else self.alloc(B * OH_i * OW_i * c_in * 5)
            nodes.append((29, x_ref, 0, 0, xw_i,
                          (B, c_in, H, W, OH_i, OW_i, 5, 1, 3, 1, 2)))
            go_r_i = x_fold if _fold else self.alloc(B * O_i * OH_i * OW_i)
            nodes.append((20, gy_i, 0, go_r_i, 0,
                          (B, O_i, OH_i * OW_i) + (0,) * 8))
            gw_i = self.alloc(O_i * c_in * 5)          # [O_i, c_in*5]
            nodes.append((1, go_r_i, xw_i, gw_i, 0,
                          (O_i, B * OH_i * OW_i, c_in * 5)))
            gb_i = self.alloc(O_i)                     # [O_i]
            nodes.append((21, go_r_i, 0, gb_i, 0, (O_i, B * OH_i * OW_i)))
            out[f"gx{i - 1 if i > 0 else 'in'}"] = gx_i
            out[f"gw{i}"] = gw_i
            out[f"gb{i}"] = gb_i
            if i == 0:
                break
            # leaky_i bwd：go = gx_i + FM_{i-1}（copy + add），x=slots[i-1]
            n_i = B * c_in * H * W
            go_i = x_fold if _fold else self.alloc(n_i)
            fm_bufs[i - 1] = self.alloc(n_i)
            self.set_input(np.zeros(n_i, np.float32), fm_bufs[i - 1])
            nodes.append((7, go_i, gx_i, 0, 0, (n_i,) + (0,) * 10))
            nodes.append((3, go_i, fm_bufs[i - 1], 0, 0, (n_i,) + (0,) * 10))
            gy_prev = self.alloc(n_i)
            out[f"gy{i - 1}"] = gy_prev
            nodes.append((22, go_i, slots[i - 1], gy_prev, 0,
                          (n_i, LRELU_SLOPE_BITS) + (0,) * 9))
        out["gx_post"] = gx_post
        out["gw_post"] = gw_post
        out["gb_post"] = gb_post
        return (nodes, go_buf, fm_bufs, out)

    def _build_p(self, convs, post_w, post_b, H_in, W_in, B=1):
        """构建一张 DiscriminatorP 链图（11 节点）。convs: [(w, b)]×5，
        w=[O,C,5,1]；conv2d stride=(3,1) pad=(2,0)；post (3,1) pad=(1,0)。
        """
        nodes = []
        in_buf = self.alloc(B * 1 * H_in * W_in)
        cur = in_buf
        w_bufs = [self._wpers_id(w) for (w, _) in convs]
        b_bufs = [self._wpers_id(b) for (_, b) in convs]
        pairs = []
        shapes = []
        convs_p = []
        slots = []          # conv 输出槽（bwd 图消费：leaky x / conv x）
        meta_p = []         # (O, OH, OW) per conv（bwd 图构建用）
        h, wd, C = H_in, W_in, 1
        for i, ((w, b), wb, bb) in enumerate(zip(convs, w_bufs, b_bufs)):
            O, _, KH, KW = w.shape
            OH = (h + 2 * 2 - KH) // 3 + 1
            OW = (wd + 2 * 0 - KW) // 1 + 1
            o_buf = self.alloc(B * O * OH * OW)
            nodes.append((27, cur, wb, bb, o_buf,
                          (B, C, h, wd, O, KH, KW, 2, 0, 3, 1)))
            nodes.append((6, o_buf, 0, 0, 0, (B * O * OH * OW, 0x3DCCCCCD)))
            pairs.append((o_buf, B * O * OH * OW, (B, O, OH, OW)))
            shapes.append((B, O, OH, OW))
            convs_p.append((DISCRIMINATOR_P_S, DISCRIMINATOR_P_PAD))
            slots.append(o_buf)
            meta_p.append((O, OH, OW))
            cur, h, wd, C = o_buf, OH, OW, O
        O, _, KH, KW = post_w.shape
        OH = (h + 2 * 1 - KH) // 1 + 1
        OW = (wd + 2 * 0 - KW) // 1 + 1
        po = self.alloc(B * O * OH * OW)
        nodes.append((27, cur, self._wpers_id(post_w), self._wpers_id(post_b),
                      po, (B, C, h, wd, O, KH, KW, 1, 0, 1, 1)))
        # T3-c 后续：P 链 backward 整链图（conv2d_bwd 5 算子/层，见 _build_p_bwd）
        bwd = self._build_p_bwd(meta_p, convs, post_w, post_b, H_in, W_in,
                                slots, in_buf, B=B)
        dg = DiscGraph(self, "P", nodes, in_buf, pairs, (po, (B, O, OH, OW)),
                       po, shapes, convs_p, bwd)
        return dg

    def disc_graphs(self, key, build_fn):
        """key: 判别器标识；build_fn → DiscGraph。返回 [A, B]（双缓冲）。"""
        pair = self._disc_cache.get(key)
        if pair is None:
            pair = [build_fn(), build_fn()]
            self._disc_cache[key] = pair
        return pair

    def dec_graph(self, key, build_fn):
        """T3-c：dec 前向图缓存（单图，key 如 ("dec", B, Tf)）。

        与判别器双缓冲不同：dec 权重/输入每步覆写，无 ping-pong 需求。结构
        变化（B/Tf/权重形状）由 key 区分；旧图保留（一般仅 1-2 个组合），
        release_all 统一释放。
        """
        dg = self._dec_cache.get(key)
        if dg is None:
            dg = build_fn()
            dg.key = key
            self._dec_cache[key] = dg
        return dg

    def enc_graph(self, key, build_fn):
        """T3-d：enc 前向分段图集缓存（key=("enc", B, P)）。

        与 dec 单图不同：attn 链含大量 Python 视图衔接（无图 op 可表达），
        故为多图集（每图一次 run 提交）；权重/输入每步覆写 → 图绑固定槽 id，
        结构变化（B/P/权重形状）由 key 区分，旧图保留，release_all 统一释放。
        """
        eg = self._enc_cache.get(key)
        if eg is None:
            eg = build_fn()
            eg.key = key
            self._enc_cache[key] = eg
        return eg

    def encq_graph(self, key, build_fn):
        """T4-1：enc_q（PosteriorEncoder）前向分段图集缓存（key=("encq", B, F)）。

        与 enc_graph 同语义：多图集、固定槽每步 set_input 覆写；结构变化由
        key 区分。复用 _enc_cache（key 前缀天然隔离），release_all 统一释放。
        """
        eg = self._enc_cache.get(key)
        if eg is None:
            eg = build_fn()
            eg.key = key
            self._enc_cache[key] = eg
        return eg

    def flow_graph(self, key, build_fn):
        """T4-1：flow（ResidualCouplingBlock）前向分段图集缓存（key=("flow", B, F)）。

        同 encq_graph 语义；键名带层前缀 l{idx}.（idx=0,2,4,6）。
        """
        eg = self._enc_cache.get(key)
        if eg is None:
            eg = build_fn()
            eg.key = key
            self._enc_cache[key] = eg
        return eg

    def enc_bwd_graph(self, key, build_fn):
        """C 路线 路B：enc_p 反向分段图集缓存（key=("encbwd", B, P)）。

        复用 _enc_cache（key 前缀隔离），release_all 统一释放。语义同
        enc_graph/encq_graph。_build_enc 已改为每层独立槽（C 路线决策 a），
        反向图可按 l{i}.* 读回逐层激活。
        """
        eg = self._enc_cache.get(key)
        if eg is None:
            eg = build_fn()
            eg.key = key
            self._enc_cache[key] = eg
        return eg

    # -- enc 前向分段图集（T3-d）-----------------------------------------
    def _build_enc(self, enc, cfg, B, P, phone_dim):
        """Build TextEncoderTrain forward "one-graph-per-layer" set (C route).

        ghs: {"emb", "l0".."l{n-1}", "proj"} = 8 independent graphs. Between
        layers only x (GPU buffer) is passed: emb output slot == l0.x,
        l{i} output slot == l{i+1}.x, l5 output == x_proj_in. Download points
        drop from 38 segments to 8.

        In-graph ops: op1 matmul, op2 conv1d, op3/50 add, op4/51 mul, op6 leaky,
        op7 copy, op8 softmax, op9 layer_norm, op11 bias_add, op14 relu, op19/49
        transpose/permute, op52 pad, op53 slice, op55 batched trans_b matmul.
        Slot naming keeps _build_enc_bwd compatibility (l{i}.* / x_proj).
        """
        LRELU01 = 0x3DCCCCCD  # leaky slope 0.1
        EPS_BITS = 0x3727C5AC  # layer_norm eps=1e-5 (f32 bits)
        nodes = {}
        ghs = {}
        wslots = {}
        slots = {}
        outs = {}

        def alloc_w(nfloats, name):
            bid = self.alloc(int(nfloats))
            wslots[name] = bid
            return bid

        def alloc_s(nfloats, name):
            bid = self.alloc(int(nfloats))
            slots[name] = bid
            return bid

        def out_entry(name, bid, shape):
            outs[name] = (bid, tuple(shape))

        hid = int(cfg.hidden)
        kc = int(cfg.k_channels)
        heads = int(cfg.n_heads)
        n_layers = int(cfg.n_layers)
        filt = int(cfg.filter)
        M = 2 * P - 1
        n_emb = int(B * P * hid)
        n_ph = int(B * P * phone_dim)
        np_ = int(P * P)
        nattn = int(B * hid * P)
        nbh = B * heads

        # ---- input / constant slots ----
        ph_buf = alloc_s(n_ph, "phone")
        pe_buf = alloc_s(n_emb, "pe")
        xmask_buf = alloc_s(P, "xmask")           # [1,1,P]
        sqrt_buf = alloc_s(n_emb, "sqrt_full")  # sqrt(hid), pre-filled
        self.set_input(np.full(n_emb, np.sqrt(np.float32(hid)), np.float32), sqrt_buf)
        inv_sqrt_buf = alloc_s(1, "inv_sqrt_kc")  # 1/sqrt(kc) scalar
        self.set_input(np.asarray([np.float32(1.0 / np.sqrt(kc))], np.float32), inv_sqrt_buf)
        lin_buf = alloc_s(n_emb, "lin")
        mask_buf = alloc_s(np_, "mask")           # [P,P]
        neg_buf = alloc_s(np_, "neg")             # [P,P]
        # 注：used_k/used_vT 为 per-layer（每层相对位置编码不同）；原单槽
        # 被 _forward_graph 逐层覆写后所有层图读到最后一层值（bug）。
        stats_buf = alloc_s(int(B * 2 * hid * P), "stats")
        stats_m_buf = alloc_s(int(B * 2 * hid * P), "stats_m")
        m_buf = alloc_s(n_emb, "m")
        logs_buf = alloc_s(n_emb, "logs")
        x_proj_buf = alloc_s(n_emb, "x_proj")     # x_m2 = x_proj_in * xmask

        # ---- weight slots ----
        alloc_w(int(phone_dim * hid), "emb_w")
        alloc_w(hid, "emb_b")
        alloc_w(int(2 * hid * hid), "proj_w")
        alloc_w(2 * hid, "proj_b")
        for i in range(n_layers):
            alloc_w(int(hid * hid), f"l{i}.q_w"); alloc_w(hid, f"l{i}.q_b")
            alloc_w(int(hid * hid), f"l{i}.k_w"); alloc_w(hid, f"l{i}.k_b")
            alloc_w(int(hid * hid), f"l{i}.v_w"); alloc_w(hid, f"l{i}.v_b")
            alloc_w(int(hid * hid), f"l{i}.o_w"); alloc_w(hid, f"l{i}.o_b")
            alloc_w(int(hid * filt * 3), f"l{i}.c1_w"); alloc_w(filt, f"l{i}.c1_b")
            alloc_w(int(filt * hid * 3), f"l{i}.c2_w"); alloc_w(hid, f"l{i}.c2_b")
            alloc_w(hid, f"l{i}.n1_g"); alloc_w(hid, f"l{i}.n1_b")
            alloc_w(hid, f"l{i}.n2_g"); alloc_w(hid, f"l{i}.n2_b")

        # ---- G_emb: linear + bias + add(pitch) + mul(sqrt hid) + leaky + permute + mul(xmask) ----
        # 脏读修复（enc_p 反向）：每步独立 buffer（原就地覆写导致 tape bp 读
        # 到覆写后的值 + out id 链坍缩）。数值不变，仅多一次 copy（op7）。
        lin1_buf = alloc_s(n_emb, "lin1")        # op1 linear out
        lin2_buf = alloc_s(n_emb, "lin2")        # op11 bias out
        lin3_buf = alloc_s(n_emb, "lin3")        # op3 add pe out（copy+inplace）
        lin4_buf = alloc_s(n_emb, "lin4")        # op4 mul sqrt out（copy+inplace）
        lin5_buf = alloc_s(n_emb, "lin5")        # op6 leaky out（copy+inplace）
        x0_perm_buf = alloc_s(n_emb, "x0_perm")   # [B,hid,P]
        x0_buf = alloc_s(n_emb, "l0.x")          # emb out == l0 input
        gemb = [
            (1, ph_buf, wslots["emb_w"], lin1_buf, 0,
             (B * P, phone_dim, hid) + (0,) * 8),
            (11, lin1_buf, wslots["emb_b"], lin2_buf, 0,
             (n_emb, hid) + (0,) * 9),
            # op3 add_inplace 就地写 a：先 copy lin2→lin3，再 lin3 += pe
            (7, lin3_buf, lin2_buf, 0, 0, (n_emb,) + (0,) * 10),
            (3, lin3_buf, pe_buf, 0, 0, (n_emb,) + (0,) * 10),
            # op4 mul_inplace 就地写 a：copy lin3→lin4，再 lin4 *= sqrt
            (7, lin4_buf, lin3_buf, 0, 0, (n_emb,) + (0,) * 10),
            (4, lin4_buf, sqrt_buf, 0, 0, (n_emb,) + (0,) * 10),
            # op6 leaky 就地写 a：copy lin4→lin5，再 lin5 = leaky(lin5)
            (7, lin5_buf, lin4_buf, 0, 0, (n_emb,) + (0,) * 10),
            (6, lin5_buf, 0, 0, 0, (n_emb, LRELU01) + (0,) * 9),
            # [B,P,hid] -> permute(0,2,1) -> [B,hid,P]
            (49, lin5_buf, 0, 0, 0,
             (3, B, P, hid, 0, 0, 2, 1, 0, x0_perm_buf, 0)),
            # x0 = x0_perm * xmask[1,1,P] (op51 broadcast mul)
            (51, x0_perm_buf, xmask_buf, 0, 0,
             (3, B, hid, P, 1, 1, 1, P, 0, x0_buf, 0)),
        ]
        out_entry("lin", lin1_buf, (B * P, hid))
        out_entry("lin_a", lin3_buf, (B * P, hid))
        out_entry("lin_mc", lin4_buf, (B * P, hid))
        out_entry("x0", lin5_buf, (B * P, hid))
        out_entry("x0_perm", x0_perm_buf, (B, hid, P))
        out_entry("x0_m", x0_buf, (B, hid, P))
        ghs["emb"] = self.build(gemb)

        # ---- one graph per layer ----
        prev_out = x0_buf
        for i in range(n_layers):
            x_buf = prev_out
            slots[f"l{i}.x"] = x_buf
            x_out_buf = alloc_s(n_emb, f"l{i}.x_out")
            used_k_buf = alloc_s(int(nbh * M * kc), f"l{i}.used_k")
            used_vT_buf = alloc_s(int(nbh * kc * M), f"l{i}.used_vT")
            q_buf = alloc_s(nattn, f"l{i}.q")
            k_buf = alloc_s(nattn, f"l{i}.k")
            v_buf = alloc_s(nattn, f"l{i}.v")
            q_perm_buf = alloc_s(nattn, f"l{i}.q_perm")
            k_perm_buf = alloc_s(nattn, f"l{i}.k_perm")
            v_perm_buf = alloc_s(nattn, f"l{i}.v_perm")
            qs_buf = alloc_s(nattn, f"l{i}.qs")
            scores_buf = alloc_s(int(nbh * P * P), f"l{i}.scores")
            rel_buf = alloc_s(int(nbh * P * M), f"l{i}.rel")
            rel_pad1_buf = alloc_s(int(nbh * P * 2 * P), f"l{i}.rel_pad1")
            rel_pad2_buf = alloc_s(int(nbh * (2 * P * P + P - 1)), f"l{i}.rel_pad2")
            rel_sl1_buf = alloc_s(int(nbh * P * (2 * P - 1)), f"l{i}.rel_sl1")
            rel_abs_buf = alloc_s(int(nbh * P * P), f"l{i}.rel_abs")
            s_a_buf = alloc_s(int(nbh * P * P), f"l{i}.s_a")
            s_m_buf = alloc_s(int(nbh * P * P), f"l{i}.s_m")
            s_n_buf = alloc_s(int(nbh * P * P), f"l{i}.s_n")
            p_attn_buf = alloc_s(int(nbh * P * P), f"l{i}.p_attn")
            o1_buf = alloc_s(nattn, f"l{i}.o1")
            rw_pad1_buf = alloc_s(int(nbh * P * (2 * P - 1)), f"l{i}.rw_pad1")
            rw_pad2_buf = alloc_s(int(nbh * 2 * P * P), f"l{i}.rw_pad2")
            rel_w_buf = alloc_s(int(nbh * P * M), f"l{i}.rel_w")
            o2_buf = alloc_s(nattn, f"l{i}.o2")
            attn_out_buf = alloc_s(nattn, f"l{i}.attn_out")
            attn_in_buf = alloc_s(nattn, f"l{i}.attn_in")
            attn_o_buf = alloc_s(nattn, f"l{i}.attn_o")
            x1_buf = alloc_s(nattn, f"l{i}.x1")
            in_xt_buf = alloc_s(n_emb, f"l{i}.in_xt")
            xln_buf = alloc_s(n_emb, f"l{i}.xln")
            in_x2_buf = alloc_s(n_emb, f"l{i}.in_x2")
            y1_buf = alloc_s(int(B * P * filt), f"l{i}.y1")
            y2_buf = alloc_s(n_emb, f"l{i}.y2")
            x3_buf = alloc_s(n_emb, f"l{i}.x3")
            in_xt2_buf = alloc_s(n_emb, f"l{i}.in_xt2")
            xln2_buf = alloc_s(n_emb, f"l{i}.xln2")

            gl = [
                # conv_q/k/v
                (2, x_buf, wslots[f"l{i}.q_w"], wslots[f"l{i}.q_b"], 0,
                 (B, hid, P, hid, 1, 1, 0, 0, 1, q_buf, 0)),
                (2, x_buf, wslots[f"l{i}.k_w"], wslots[f"l{i}.k_b"], 0,
                 (B, hid, P, hid, 1, 1, 0, 0, 1, k_buf, 0)),
                (2, x_buf, wslots[f"l{i}.v_w"], wslots[f"l{i}.v_b"], 0,
                 (B, hid, P, hid, 1, 1, 0, 0, 1, v_buf, 0)),
                # split heads: [B,hid,P] (view [B,H,kc,P]) -> [B,H,P,kc]
                (49, q_buf, 0, 0, 0,
                 (4, B, heads, kc, P, 0, 1, 3, 2, q_perm_buf, 0)),
                (49, k_buf, 0, 0, 0,
                 (4, B, heads, kc, P, 0, 1, 3, 2, k_perm_buf, 0)),
                (49, v_buf, 0, 0, 0,
                 (4, B, heads, kc, P, 0, 1, 3, 2, v_perm_buf, 0)),
                # qs = q_perm * (1/sqrt(kc))  (op51 broadcast scalar)
                (51, q_perm_buf, inv_sqrt_buf, 0, 0,
                 (4, B, heads, P, kc, 1, 1, 1, 1, qs_buf, 0)),
                # scores = qs @ k^T  (op55 batched tb)
                (55, qs_buf, k_perm_buf, 0, 0,
                 (nbh, P, kc, P, 0, 0, 0, 0, 0, scores_buf, 0)),
                # rel = qs @ used_k^T  (B=used_k [bh,M,kc])
                (55, qs_buf, used_k_buf, 0, 0,
                 (nbh, P, kc, M, 0, 0, 0, 0, 0, rel_buf, 0)),
                # rel_abs = _rel_to_abs(rel): pad/slice chain
                (52, rel_buf, 0, 0, 0,
                 (4, 3, 0, 1, B, heads, P, M, 0, rel_pad1_buf, 0)),
                (52, rel_pad1_buf, 0, 0, 0,
                 (3, 2, 0, P - 1, B, heads, 2 * P * P, 0, 0, rel_pad2_buf, 0)),
                (53, rel_pad2_buf, 0, 0, 0,
                 (4, 2, 0, B, heads, P + 1, 2 * P - 1, P, 0, rel_sl1_buf, 0)),
                (53, rel_sl1_buf, 0, 0, 0,
                 (4, 3, P - 1, B, heads, P, 2 * P - 1, P, 0, rel_abs_buf, 0)),
                # s_a = scores + rel_abs（独立 buffer，防 scores 被覆写）
                (7, s_a_buf, scores_buf, 0, 0, (int(nbh * P * P),) + (0,) * 10),
                (3, s_a_buf, rel_abs_buf, 0, 0, (int(nbh * P * P),) + (0,) * 10),
                (51, s_a_buf, mask_buf, 0, 0,
                 (4, B, heads, P, P, 1, 1, P, P, s_m_buf, 0)),
                (50, s_m_buf, neg_buf, 0, 0,
                 (4, B, heads, P, P, 1, 1, P, P, s_n_buf, 0)),
                (8, s_n_buf, 0, p_attn_buf, 0,
                 (B * heads * P, P) + (0,) * 9),
                # o1 = p_attn @ vh  (op55: A=p_attn, B=v [bh,kc,P])
                (55, p_attn_buf, v_buf, 0, 0,
                 (nbh, P, P, kc, 0, 0, 0, 0, 0, o1_buf, 0)),
                # rel_w = _abs_to_rel(p_attn)
                (52, p_attn_buf, 0, 0, 0,
                 (4, 3, 0, P - 1, B, heads, P, P, 0, rw_pad1_buf, 0)),
                (52, rw_pad1_buf, 0, 0, 0,
                 (3, 2, P, 0, B, heads, P * (2 * P - 1), 0, 0, rw_pad2_buf, 0)),
                (53, rw_pad2_buf, 0, 0, 0,
                 (4, 3, 1, B, heads, P, 2 * P, M, 0, rel_w_buf, 0)),
                # o2 = rel_w @ used_v  (op55: A=rel_w, B=used_vT [bh,kc,M])
                (55, rel_w_buf, used_vT_buf, 0, 0,
                 (nbh, P, M, kc, 0, 0, 0, 0, 0, o2_buf, 0)),
                # attn_out = o1 + o2（独立 buffer，防 o1 被覆写）
                (7, attn_out_buf, o1_buf, 0, 0, (nattn,) + (0,) * 10),
                (3, attn_out_buf, o2_buf, 0, 0, (nattn,) + (0,) * 10),
                # attn_in = permute(attn_out, [B,H,P,kc]->[B,H,kc,P]) (view [B,hid,P])
                (49, attn_out_buf, 0, 0, 0,
                 (4, B, heads, P, kc, 0, 1, 3, 2, attn_in_buf, 0)),
                # conv_o
                (2, attn_in_buf, wslots[f"l{i}.o_w"], wslots[f"l{i}.o_b"], 0,
                 (B, hid, P, hid, 1, 1, 0, 0, 1, attn_o_buf, 0)),
                # x1 = x + attn_o
                (7, x1_buf, x_buf, 0, 0, (nattn,) + (0,) * 10),
                (3, x1_buf, attn_o_buf, x1_buf, 0, (nattn,) + (0,) * 10),
                # ln1: x1t = permute(x1); layer_norm; xln_t = permute(xln)
                (49, x1_buf, 0, 0, 0,
                 (3, B, hid, P, 0, 0, 2, 1, 0, in_xt_buf, 0)),
                (9, in_xt_buf, wslots[f"l{i}.n1_g"], wslots[f"l{i}.n1_b"], 0,
                 (B * P, hid, EPS_BITS, 0, 0, 0, 0, 0, 0, xln_buf, 0)),
                (49, xln_buf, 0, 0, 0,
                 (3, B, P, hid, 0, 0, 2, 1, 0, in_x2_buf, 0)),
                # FFN: conv_1(pad1) + relu + conv_2(pad1)
                (2, in_x2_buf, wslots[f"l{i}.c1_w"], wslots[f"l{i}.c1_b"], 0,
                 (B, hid, P, filt, 3, 1, 1, 1, 1, y1_buf, 0)),
                (14, y1_buf, 0, 0, 0, (int(B * P * filt),) + (0,) * 10),
                (2, y1_buf, wslots[f"l{i}.c2_w"], wslots[f"l{i}.c2_b"], 0,
                 (B, filt, P, hid, 3, 1, 1, 1, 1, y2_buf, 0)),
                # x3 = xln_t + y2
                (7, x3_buf, in_x2_buf, 0, 0, (n_emb,) + (0,) * 10),
                (3, x3_buf, y2_buf, x3_buf, 0, (n_emb,) + (0,) * 10),
                # ln2
                (49, x3_buf, 0, 0, 0,
                 (3, B, hid, P, 0, 0, 2, 1, 0, in_xt2_buf, 0)),
                (9, in_xt2_buf, wslots[f"l{i}.n2_g"], wslots[f"l{i}.n2_b"], 0,
                 (B * P, hid, EPS_BITS, 0, 0, 0, 0, 0, 0, xln2_buf, 0)),
                # x_out = permute(xln2, [B,P,hid]->[B,hid,P])
                (49, xln2_buf, 0, 0, 0,
                 (3, B, P, hid, 0, 0, 2, 1, 0, x_out_buf, 0)),
            ]
            # out entries (forward + bwd compatibility)
            out_entry(f"l{i}.q", q_buf, (B, hid, P))
            out_entry(f"l{i}.k", k_buf, (B, hid, P))
            out_entry(f"l{i}.v", v_buf, (B, hid, P))
            out_entry(f"l{i}.q_perm", q_perm_buf, (B, heads, P, kc))
            out_entry(f"l{i}.k_perm", k_perm_buf, (B, heads, P, kc))
            out_entry(f"l{i}.v_perm", v_perm_buf, (B, heads, P, kc))
            out_entry(f"l{i}.qs", qs_buf, (B, heads, P, kc))
            out_entry(f"l{i}.scores", scores_buf, (B, heads, P, P))
            out_entry(f"l{i}.rel", rel_buf, (B, heads, P, M))
            out_entry(f"l{i}.rel_pad1", rel_pad1_buf, (B, heads, P, 2 * P))
            out_entry(f"l{i}.rel_pad2", rel_pad2_buf, (B, heads, 2 * P * P + P - 1))
            out_entry(f"l{i}.rel_sl1", rel_sl1_buf, (B, heads, P, 2 * P - 1))
            out_entry(f"l{i}.rel_abs", rel_abs_buf, (B, heads, P, P))
            out_entry(f"l{i}.s_a", s_a_buf, (B, heads, P, P))
            out_entry(f"l{i}.s_m", s_m_buf, (B, heads, P, P))
            out_entry(f"l{i}.s_n", s_n_buf, (B, heads, P, P))
            out_entry(f"l{i}.p_attn", p_attn_buf, (B, heads, P, P))
            out_entry(f"l{i}.o1", o1_buf, (B, heads, P, kc))
            out_entry(f"l{i}.rw_pad1", rw_pad1_buf, (B, heads, P, 2 * P - 1))
            out_entry(f"l{i}.rw_pad2", rw_pad2_buf, (B, heads, 2 * P * P))
            out_entry(f"l{i}.rel_w", rel_w_buf, (B, heads, P, M))
            out_entry(f"l{i}.o2", o2_buf, (B, heads, P, kc))
            out_entry(f"l{i}.attn_out", attn_out_buf, (B, heads, P, kc))
            out_entry(f"l{i}.attn_in", attn_in_buf, (B, hid, P))
            out_entry(f"l{i}.attn_o", attn_o_buf, (B, hid, P))
            out_entry(f"l{i}.x1", x1_buf, (B, hid, P))
            out_entry(f"l{i}.in_xt", in_xt_buf, (B, P, hid))
            out_entry(f"l{i}.xln", xln_buf, (B, P, hid))
            out_entry(f"l{i}.in_x2", in_x2_buf, (B, hid, P))
            out_entry(f"l{i}.y1", y1_buf, (B, filt, P))
            out_entry(f"l{i}.y1r", y1_buf, (B, filt, P))
            out_entry(f"l{i}.y2", y2_buf, (B, hid, P))
            out_entry(f"l{i}.x3", x3_buf, (B, hid, P))
            out_entry(f"l{i}.in_xt2", in_xt2_buf, (B, P, hid))
            out_entry(f"l{i}.xln2", xln2_buf, (B, P, hid))
            out_entry(f"l{i}.x_out", x_out_buf, (B, hid, P))
            ghs[f"l{i}"] = self.build(gl)
            prev_out = x_out_buf

        # ---- G_proj: x_proj_in(=l5 out) * xmask -> conv(proj) -> *xmask -> m/logs ----
        slots["x_proj_in"] = prev_out
        gpr = [
            (51, prev_out, xmask_buf, 0, 0,
             (3, B, hid, P, 1, 1, 1, P, 0, x_proj_buf, 0)),
            (2, x_proj_buf, wslots["proj_w"], wslots["proj_b"], 0,
             (B, hid, P, 2 * hid, 1, 1, 0, 0, 1, stats_buf, 0)),
            (51, stats_buf, xmask_buf, 0, 0,
             (3, B, 2 * hid, P, 1, 1, 1, P, 0, stats_m_buf, 0)),
            (53, stats_m_buf, 0, 0, 0,
             (3, 1, 0, B, 2 * hid, P, 0, hid, 0, m_buf, 0)),
            (53, stats_m_buf, 0, 0, 0,
             (3, 1, hid, B, 2 * hid, P, 0, hid, 0, logs_buf, 0)),
        ]
        out_entry("x_proj_in", prev_out, (B, hid, P))
        out_entry("x_proj_m", x_proj_buf, (B, hid, P))
        out_entry("stats", stats_buf, (B, 2 * hid, P))
        out_entry("stats_m", stats_m_buf, (B, 2 * hid, P))
        out_entry("m", m_buf, (B, hid, P))
        out_entry("logs", logs_buf, (B, hid, P))
        ghs["proj"] = self.build(gpr)

        return EncGraph(self, ("enc", B, P), ghs, slots, wslots, outs)
    def _build_enc_bwd(self, enc, cfg, B, P, phone_dim, fwd_graph):
        """构建 TextEncoderTrain 反向分段图集（照 _build_s_bwd 契约）。

        C 路线目标：把 enc_p 反向从「Python numpy bp（每次读 BatchTensor 都
        commit+wait+download）」改成「GPU 图上跑（中间梯度不出 GPU）」。

        与 _build_s_bwd 的差异：enc_p 反向含大量非逐元素算子（attention 的
        matmul bp / softmax / rel pos 换算 / 分头组装），引擎无对应整链 op，
        故本图**只覆盖可用现有 kernel 组合表达的 dense 段**（conv1d_bwd
        op24/25/26、leaky_bwd op22、mul_bwd op40、layernorm_bwd op45、
        softmax_bwd op46、matmul bp=op1+op19、add/copy op3/op7），段间由接线
        层（vits_train）用 Python 完成视图/转置/分头组装（与 _forward_graph
        的段间衔接对称）。

        契约同 _build_s_bwd：返回 (bwd_nodes, go_buf, fm_bufs, out)。
          go_buf: 本图的输出梯度输入槽列表 [g_m, g_logs]（调用方 set_input）
          fm_bufs: {key: buf} 残差分支累加种子（本图空 dict）
          out: {key: buf} 全部梯度槽（调用方按需包装 BatchTensor / 下载）

        前向层内数据流（_forward_np L2416-2477）：
          q/k/v = conv(x)；qh/kh/vh = 分头；qs = qh * inv_sqrt_kc
          scores = qs @ kh.T；rel = qs @ used_k.T
          s_a = scores + rel_to_abs(rel)；s_m = s_a * mask；s_n = s_m + neg
          p_attn = softmax(s_n)
          o1 = p_attn @ vh；o2 = abs_to_rel(p_attn) @ used_v；o = o1 + o2
          attn_in = 组装(o)；attn_o = conv_o(attn_in)；x1 = x + attn_o
          xln = ln1(x1)；y1 = conv_1(xln_t)；y1r = relu(y1)；y2 = conv_2(y1r)
          x3 = xln + y2；xln2 = ln2(x3)
        反向（逆序）节点在下方逐段生成。

        槽约定（C 路线决策 a：每层独立槽）：
          _build_enc 已改为**每层独立槽**（slots["l{i}.x"]/["l{i}.in_xt"]/
          ["l{i}.in_x2"]/["l{i}.in_xt2"]/["l{i}.attn_in"]/["l{i}.y1"] 等），
          故本反向图可按层引用对应前向激活值（fwd_graph.slots[f"l{i}.*"]）。
          收尾 proj 段用独立槽 slots["x_proj"]。显存增量 ~78MB（6 层）。
          op45/46 已由路A 实现（engine/src/engine.zig op45/46 分派就位）。

        注：attention 的 matmul bp / rel pos 换算 / 分头组装由接线层逐 bh
        用 Python 完成（引擎无对应整链 op），本图登记每 bh 中间槽 + dense
        段节点。当前为**接口就绪骨架**：图可构建/编译，替换 tape bp 路径
        待接线层完成逐 bh 组装并跑通 bit-exact 验证。
        """
        nodes = []
        out = {}
        fm_bufs = {}
        LRELU01 = 0x3DCCCCCD           # leaky slope 0.1
        EPS_BITS = 0x3727C5AC          # layer_norm eps=1e-5（f32 位）
        ONE_BITS = 0x3F800000
        hid = int(cfg.hidden)
        kc = int(cfg.k_channels)
        heads = int(cfg.n_heads)
        n_layers = int(cfg.n_layers)
        filt = int(cfg.filter)
        M = 2 * P - 1
        n_emb = int(B * hid * P)
        nkv = int(P * kc)
        np_ = int(P * P)
        nrel = int(P * M)
        w = enc.w
        inv_sqrt_kc = float(1.0 / (kc ** 0.5))

        # -- 输出梯度输入槽：m/logs 各 [B,hid,P]（调用方 set_input）--------
        g_m = self.alloc(n_emb)
        g_logs = self.alloc(n_emb)
        # stats 梯度 [B,2hid,P]：前 hid 通道 = g_m、后 hid = g_logs。
        # 引擎无 slice_bwd 反向组装 → 逐 batch 用 copy_seg（_seg_record）由
        # 接线层落位；图内先分配目标槽，调用方负责写入（本函数只登记句柄）。
        stats_g = self.alloc(int(B * 2 * hid * P))
        out["_stats_g"] = stats_g

        # -- proj 反向（conv1d_bwd op24/25/26，k=1 pad=0）------------------
        proj_w = np.asarray(w["enc_p.proj.weight"])
        proj_b = np.asarray(w["enc_p.proj.bias"])
        pw_id = self._wpers_id(proj_w)
        gx_proj = self.alloc(n_emb)            # 到 x_m2 的梯度
        gw_proj = self.alloc(int(np.prod(proj_w.shape)))
        gb_proj = self.alloc(int(np.prod(proj_b.shape)))
        # conv1d_bwd 约定：a=x b=w c=go；p0=B p1=C_in p2=C_in_g p3=L
        # p4=C_out p5=K p6=stride p7=pad_l p8=pad_r p10=dilation
        # proj: x_m2[B,hid,P] → stats[B,2hid,P]，k=1 s=1 p=0
        _C_out_proj = int(proj_w.shape[0])     # 2*hid
        for op, ob in ((24, gx_proj), (25, gw_proj), (26, gb_proj)):
            nodes.append((op, fwd_graph.slots["x_proj"], pw_id, stats_g, 0,
                          (B, hid, hid, P, _C_out_proj, 1, 1, 0, 0, ob, 1)))
        out["gx_proj"] = gx_proj
        out["gw_proj"] = gw_proj
        out["gb_proj"] = gb_proj

        # -- 每层反向（逆序 n_layers-1 .. 0）------------------------------
        gx_cur = gx_proj                      # 进入当前层的 x 梯度 [B,hid,P]
        for i in range(n_layers - 1, -1, -1):
            pfx = f"l{i}."
            wp = f"enc_p.encoder.attn_layers.{i}."
            np1 = f"enc_p.encoder.norm_layers_1.{i}."
            np2 = f"enc_p.encoder.norm_layers_2.{i}."
            ffn = f"enc_p.encoder.ffn_layers.{i}."
            # --- layer_norm2 反向（op45×3）：x3t = transpose(x3) ---
            # 图内保存的 in_xt2 槽 = x3t [B,P,hid]；go = gx_cur（[B,hid,P]
            # 需转置为 [B,P,hid]）。转置用 op19（[P,hid] 逐 batch）。
            g_cur_t = self.alloc(n_emb)
            for b0 in range(B):
                nodes.append((19, gx_cur, 0, g_cur_t, 0,
                              (hid, P, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
            n2g_id = self._wpers_id(np.asarray(w[np2 + "gamma"]))
            g_ln2_in = self.alloc(n_emb)      # gx（ln2 输入 x3t）
            g_ln2_g = self.alloc(hid)
            g_ln2_b = self.alloc(hid)
            for mode, ob in ((0, g_ln2_in), (1, g_ln2_g), (2, g_ln2_b)):
                nodes.append((45, g_cur_t, fwd_graph.slots[f"l{i}.in_xt2"],
                              n2g_id, 0,
                              (B * P, hid, EPS_BITS, mode,
                               0, 0, 0, 0, 0, ob, 0)))
            out[pfx + "gx_x3t"] = g_ln2_in
            out[pfx + "g_ln2_g"] = g_ln2_g
            out[pfx + "g_ln2_b"] = g_ln2_b
            # 转回 [B,hid,P]（add(x3 = xln + y2) 的两支同形）
            g_ln2_hp = self.alloc(n_emb)
            for b0 in range(B):
                nodes.append((19, g_ln2_in, 0, g_ln2_hp, 0,
                              (P, hid, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
            out[pfx + "g_ln2_hp"] = g_ln2_hp
            # --- FFN 反向：y2=conv_2(y1r)、y1r=relu(y1)、y1=conv_1(x2) ---
            c2w = np.asarray(w[ffn + "conv_2.weight"])
            c2b = np.asarray(w[ffn + "conv_2.bias"])
            c1w = np.asarray(w[ffn + "conv_1.weight"])
            c1b = np.asarray(w[ffn + "conv_1.bias"])
            c2w_id = self._wpers_id(c2w)
            c1w_id = self._wpers_id(c1w)
            # conv_2_bwd：go = g_ln2_hp，x = y1r [B,filt,P]，k=3 s=1 pad=1
            gy2 = g_ln2_hp
            gx_y1r = self.alloc(int(B * filt * P))
            gw_c2 = self.alloc(int(np.prod(c2w.shape)))
            gb_c2 = self.alloc(int(np.prod(c2b.shape)))
            _Co2 = int(c2w.shape[0])               # hid
            for op, ob in ((24, gx_y1r), (25, gw_c2), (26, gb_c2)):
                nodes.append((op, fwd_graph.outs[f"l{i}.y1r"][0], c2w_id,
                              gy2, 0,
                              (B, filt, filt, P, _Co2, 3, 1, 1, 1, ob, 1)))
            out[pfx + "gx_y1r"] = gx_y1r
            out[pfx + "gw_c2"] = gw_c2
            out[pfx + "gb_c2"] = gb_c2
            # relu_bwd：y1r = relu(y1) → gy1 = gx_y1r * (y1 > 0)。
            # 引擎无 relu_bwd 专用 op；用 op40 mul_bwd（go=gx_y1r, x=y1,
            # mode 0=ga）会得到 gx_y1r*y1（非 0/1 掩码），语义不等价。
            # 本阶段：分配 gy1 槽 + 记录 mask 乘法由接线层用 op40 语义的
            # 变体完成（待路A 确认 relu_bwd 或提供 0/1 掩码节点）。此处仅
            # 登记槽，保证图结构完整、可静态检查。
            gy1 = self.alloc(int(B * filt * P))
            out[pfx + "gx_y1"] = gy1
            # conv_1_bwd：go = gy1，x = x2 [B,hid,P]，k=3 s=1 pad=1
            gx_x2_ffn = self.alloc(n_emb)
            gw_c1 = self.alloc(int(np.prod(c1w.shape)))
            gb_c1 = self.alloc(int(np.prod(c1b.shape)))
            _Co1 = int(c1w.shape[0])               # filt
            for op, ob in ((24, gx_x2_ffn), (25, gw_c1), (26, gb_c1)):
                nodes.append((op, fwd_graph.slots[f"l{i}.in_x2"], c1w_id,
                              gy1, 0,
                              (B, hid, hid, P, _Co1, 3, 1, 1, 1, ob, 1)))
            out[pfx + "gx_x2_from_ffn"] = gx_x2_ffn
            out[pfx + "gw_c1"] = gw_c1
            out[pfx + "gb_c1"] = gb_c1
            # add(x3 = xln + y2)：两支梯度 = g_ln2_hp → gx2（ln1 输出 xln）
            gx2 = self.alloc(n_emb)
            nodes.append((7, gx2, g_ln2_hp, 0, 0, (n_emb,) + (0,) * 10))
            nodes.append((3, gx2, gx_x2_ffn, 0, 0, (n_emb,) + (0,) * 10))
            out[pfx + "gx2"] = gx2
            # --- layer_norm1 反向（op45×3）：x1t = transpose(x1) ---
            gx2_t = self.alloc(n_emb)
            for b0 in range(B):
                nodes.append((19, gx2, 0, gx2_t, 0,
                              (hid, P, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
            n1g_id = self._wpers_id(np.asarray(w[np1 + "gamma"]))
            g_ln1_in = self.alloc(n_emb)
            g_ln1_g = self.alloc(hid)
            g_ln1_b = self.alloc(hid)
            for mode, ob in ((0, g_ln1_in), (1, g_ln1_g), (2, g_ln1_b)):
                nodes.append((45, gx2_t, fwd_graph.slots[f"l{i}.in_xt"],
                              n1g_id, 0,
                              (B * P, hid, EPS_BITS, mode,
                               0, 0, 0, 0, 0, ob, 0)))
            out[pfx + "gx_x1t"] = g_ln1_in
            out[pfx + "g_ln1_g"] = g_ln1_g
            out[pfx + "g_ln1_b"] = g_ln1_b
            g_ln1_hp = self.alloc(n_emb)
            for b0 in range(B):
                nodes.append((19, g_ln1_in, 0, g_ln1_hp, 0,
                              (P, hid, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
            out[pfx + "g_ln1_hp"] = g_ln1_hp
            # --- add(x1 = x + attn_o)：gx（残差）+= g_ln1_hp，g_attn_o = g_ln1_hp
            # conv_o 反向（k=1 pad=0）：go = g_ln1_hp，x = attn_in [B,hid,P]
            cow = np.asarray(w[wp + "conv_o.weight"])
            cob = np.asarray(w[wp + "conv_o.bias"])
            cow_id = self._wpers_id(cow)
            gx_attn_in = self.alloc(n_emb)
            gw_co = self.alloc(int(np.prod(cow.shape)))
            gb_co = self.alloc(int(np.prod(cob.shape)))
            _Coo = int(cow.shape[0])               # hid
            for op, ob in ((24, gx_attn_in), (25, gw_co), (26, gb_co)):
                nodes.append((op, fwd_graph.slots[f"l{i}.attn_in"], cow_id,
                              g_ln1_hp, 0,
                              (B, hid, hid, P, _Coo, 1, 1, 0, 0, ob, 1)))
            out[pfx + "gx_attn_in"] = gx_attn_in
            out[pfx + "gw_co"] = gw_co
            out[pfx + "gb_co"] = gb_co
            # --- attention 反向（逐 bh，段间 Python 组装）------------------
            # gx_attn_in 是 attn_in 的梯度（split_gather 前）；接线层按
            # record_split_gather 的逆把每 (b,h) 的 g_out[b,h] 拆出，再逐
            # bh 走下列节点。本函数登记每 bh 的中间槽 + 通用节点模板：
            #   1) add(o = o1 + o2)：g_o1 = g_o2 = g_out
            #   2) o1 = p_attn @ vh：g_p  = g_o1 @ vh^T（op1 matmul）
            #                        g_vh = p_attn^T @ g_o1
            #   3) o2 = rel_w @ used_v：g_rel_w = g_o2 @ used_v^T
            #                           g_used_v = rel_w^T @ g_o2
            #   4) g_p_total = g_p（o1 路）+ abs_to_rel_bp(g_rel_w)（o2 路）
            #   5) softmax_bwd(op46)：g_sn = y*(go - sum(go*y))
            #   6) add(neg)/mul(mask)/add(rel_abs) bp：g_sa = g_sn*mask；
            #      g_rel_abs = g_sn；g_scores = g_sa
            #   7) rel_to_abs_bp(g_rel_abs) → g_rel；g_scores 累加
            #   8) scores = qs @ khT（trans_b）：g_qs += g_scores @ khT^T；
            #      g_khT = qs^T @ g_scores
            #   9) rel = qs @ used_kT（trans_b）：g_qs += g_rel @ used_kT^T
            #  10) qs = qh * inv_sqrt_kc：g_qh = g_qs * inv_sqrt_kc
            #  11) 分头逆组装：g_q/g_k/g_v = reshape/transpose 回 [B,hid,P]
            #  12) conv_q/k/v_bwd → gx_cur_attn
            for b0 in range(B):
                for h0 in range(heads):
                    bkey = f"{b0}.{h0}"
                    out[pfx + f"g_out.{bkey}"] = self.alloc(nkv)
                    out[pfx + f"g_p_attn.{bkey}"] = self.alloc(np_)
                    out[pfx + f"g_scores.{bkey}"] = self.alloc(np_)
                    out[pfx + f"g_qs.{bkey}"] = self.alloc(nkv)
            # conv_q/k/v_bwd 的 x 均为 x_cur [B,hid,P]（图入口槽），三支梯度
            # 累加进 gx_cur_attn（copy + add）。
            gx_cur_attn = self.alloc(n_emb)
            nodes.append((7, gx_cur_attn, g_ln1_hp, 0, 0,
                          (n_emb,) + (0,) * 10))   # 残差支（x）先入
            out[pfx + "gx_cur_attn"] = gx_cur_attn
            # 层输入槽：最后一层的 x_cur = xln2t（前向跨层）；其余层 = 上一层
            # 的 xln2t。此处统一用 fwd_graph.slots["x"]（每步 set_input 覆写
            # 为当前层输入 x_cur）作为 conv_q/k/v 的 x 参考。
            # q/k/v conv 权重槽 + 反向（k=1 pad=0）：
            for sk, kk in (("q", "conv_q"), ("k", "conv_k"), ("v", "conv_v")):
                cw = np.asarray(w[wp + kk + ".weight"])
                cb = np.asarray(w[wp + kk + ".bias"])
                cw_id = self._wpers_id(cw)
                gx_c = self.alloc(n_emb)
                gw_c = self.alloc(int(np.prod(cw.shape)))
                gb_c = self.alloc(int(np.prod(cb.shape)))
                _Coc = int(cw.shape[0])            # hid
                # go 槽：接线层按分头逆组装填 out[pfx+f"g_{sk}_hp"]；
                # 本函数登记 go 槽 + conv1d_bwd 三节点。
                g_go = self.alloc(n_emb)
                out[pfx + f"g_{sk}_hp"] = g_go
                for op, ob in ((24, gx_c), (25, gw_c), (26, gb_c)):
                    nodes.append((op, fwd_graph.slots[f"l{i}.x"], cw_id,
                                  g_go, 0,
                                  (B, hid, hid, P, _Coc, 1, 1, 0, 0, ob, 1)))
                out[pfx + f"gx_{sk}_conv"] = gx_c
                out[pfx + f"gw_{sk}"] = gw_c
                out[pfx + f"gb_{sk}"] = gb_c
                nodes.append((3, gx_cur_attn, gx_c, 0, 0,
                              (n_emb,) + (0,) * 10))
            # 本层 x 总梯度 = 残差支（g_ln1_hp）+ q/k/v conv 支（已在
            # gx_cur_attn）。作为下一层（更早）的 gx_cur。
            gx_cur_next = self.alloc(n_emb)
            nodes.append((7, gx_cur_next, gx_cur_attn, 0, 0,
                          (n_emb,) + (0,) * 10))
            out[pfx + "gx_layer_out"] = gx_cur_next
            gx_cur = gx_cur_next

        # -- emb 段反向（leaky_bwd → mul → add pitch → linear → phone）-----
        # 此处登记 grads 出口，具体线性/embedding bp 由接线层 numpy 完成
        # （emb 段算子简单，图化收益低；保留 numpy 与 _forward_np 一致）。
        out["gx_emb_in"] = gx_cur
        return (nodes, [g_m, g_logs], fm_bufs, out)

    # -- enc_p 反向分段图（拆图版，供 EncGraph.ensure_bwd）------------------
    def _build_enc_proj_bwd(self, enc, cfg, B, P, fwd_graph, stats_g,
                            xmask_buf, gx_out_buf):
        """proj 段反向单图：conv1d_bwd(proj) → gx_proj，再 op51 乘 xmask
        得最终对 x 的梯度（对齐 fwd 的 x_m2 = x*xmask）。

        stats_g: [B,2hid,P] 外部槽（接线层填 m/logs 梯度）。
        返回 (nodes, out)；out["gx_proj"] 已乘 xmask。
        """
        nodes = []
        out = {}
        hid = int(cfg.hidden)
        n_emb = int(B * hid * P)
        w = enc.w
        proj_w = np.asarray(w["enc_p.proj.weight"])
        proj_b = np.asarray(w["enc_p.proj.bias"])
        pw_id = self._wpers_id(proj_w)
        gx_proj = self.alloc(n_emb)
        gw_proj = self.alloc(int(np.prod(proj_w.shape)))
        gb_proj = self.alloc(int(np.prod(proj_b.shape)))
        _C_out = int(proj_w.shape[0])
        for op, ob in ((24, gx_proj), (25, gw_proj), (26, gb_proj)):
            nodes.append((op, fwd_graph.slots["x_proj"], pw_id, stats_g, 0,
                          (B, hid, hid, P, _C_out, 1, 1, 0, 0, ob, 1)))
        nodes.append((51, gx_proj, xmask_buf, 0, 0,
                      (3, B, hid, P, 1, 1, 1, P, 0, gx_out_buf, 0)))
        out["gx_proj"] = gx_out_buf
        out["gw_proj"] = gw_proj
        out["gb_proj"] = gb_proj
        return nodes, out

    def _build_enc_dense_bwd(self, enc, cfg, B, P, i, fwd_graph, gx_in):
        """单层 dense 反向图：ln2 → ffn(conv2 → [relu host] → conv1) →
        ln1 → conv_o → gx_attn_in；残差支 gx_out。

        gx_in: 外部槽 = 本层 x_out 梯度 [B,hid,P]（接线层 set_input）。
        返回 (nodes, out)：
          out[pfx+"gx_attn_in"]  conv_o bwd 的 gx（喂 attention 12 步）
          out[pfx+"gx_out"]      本层 x 梯度（= 残差支 g_ln1_hp）
          out[pfx+"gx_x3t"/"gx_x2_from_ffn"/"gx_y1r"] 等中间 go 槽
          out[pfx+"gw_c2"/"gb_c2"/"gw_c1"/"gb_c1"/"gw_co"/"gb_co"]
          out[pfx+"g_ln2_g"/"g_ln2_b"/"g_ln1_g"/"g_ln1_b"]
        relu 不在图内（host 兜底，见 vits_train._y1r_bp）。
        """
        nodes = []
        out = {}
        LRELU01 = 0x3DCCCCCD
        EPS_BITS = 0x3727C5AC
        ONE_BITS = 0x3F800000
        hid = int(cfg.hidden)
        filt = int(cfg.filter)
        n_emb = int(B * hid * P)
        w = enc.w
        pfx = f"l{i}."
        wp = f"enc_p.encoder.attn_layers.{i}."
        np1 = f"enc_p.encoder.norm_layers_1.{i}."
        np2 = f"enc_p.encoder.norm_layers_2.{i}."
        ffn = f"enc_p.encoder.ffn_layers.{i}."
        # --- ln2 bwd：go=gx_in 转置 → op45×3 ---
        g_cur_t = self.alloc(n_emb)
        for b0 in range(B):
            nodes.append((19, gx_in, 0, g_cur_t, 0,
                          (hid, P, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
        n2g_id = self._wpers_id(np.asarray(w[np2 + "gamma"]))
        g_ln2_in = self.alloc(n_emb)
        g_ln2_g = self.alloc(hid)
        g_ln2_b = self.alloc(hid)
        for mode, ob in ((0, g_ln2_in), (1, g_ln2_g), (2, g_ln2_b)):
            nodes.append((45, g_cur_t, fwd_graph.slots[f"l{i}.in_xt2"],
                          n2g_id, 0,
                          (B * P, hid, EPS_BITS, mode,
                           0, 0, 0, 0, 0, ob, 0)))
        g_ln2_hp = self.alloc(n_emb)
        for b0 in range(B):
            nodes.append((19, g_ln2_in, 0, g_ln2_hp, 0,
                          (P, hid, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
        out[pfx + "gx_x3t"] = g_ln2_in
        out[pfx + "g_ln2_g"] = g_ln2_g
        out[pfx + "g_ln2_b"] = g_ln2_b
        out[pfx + "g_ln2_hp"] = g_ln2_hp
        # --- conv_2 bwd：go=g_ln2_hp, x=y1r ---
        c2w = np.asarray(w[ffn + "conv_2.weight"])
        c2b = np.asarray(w[ffn + "conv_2.bias"])
        c1w = np.asarray(w[ffn + "conv_1.weight"])
        c1b = np.asarray(w[ffn + "conv_1.bias"])
        c2w_id = self._wpers_id(c2w)
        c1w_id = self._wpers_id(c1w)
        gx_y1r = self.alloc(int(B * filt * P))
        gw_c2 = self.alloc(int(np.prod(c2w.shape)))
        gb_c2 = self.alloc(int(np.prod(c2b.shape)))
        for op, ob in ((24, gx_y1r), (25, gw_c2), (26, gb_c2)):
            nodes.append((op, fwd_graph.outs[f"l{i}.y1r"][0], c2w_id,
                          g_ln2_hp, 0,
                          (B, filt, filt, P, int(c2w.shape[0]), 3, 1, 1, 1,
                           ob, 1)))
        out[pfx + "gx_y1r"] = gx_y1r
        out[pfx + "gw_c2"] = gw_c2
        out[pfx + "gb_c2"] = gb_c2
        # gy1 槽由 host 填（relu 掩码：gy1 = gx_y1r * (y1>0)），供 b 段消费
        gy1 = self.alloc(int(B * filt * P))
        out[pfx + "gx_y1"] = gy1
        return nodes, out

    def _build_enc_dense_bwd_b(self, enc, cfg, B, P, i, fwd_graph, gy1_buf,
                               g_ln2_hp):
        """单层 dense 反向 b 段（relu 之后）：conv_1 → add → ln1 → conv_o。

        gy1_buf: 外部槽 = conv_1 的 go（[B,filt,P]，host 已算好）。
        g_ln2_hp: a 段产出的 add(x3) 第一支梯度（[B,hid,P]）。
        返回 (nodes, out)；out[pfx+"gx_attn_in"] / out[pfx+"gx_out"]。
        """
        nodes = []
        out = {}
        EPS_BITS = 0x3727C5AC
        ONE_BITS = 0x3F800000
        hid = int(cfg.hidden)
        filt = int(cfg.filter)
        n_emb = int(B * hid * P)
        w = enc.w
        pfx = f"l{i}."
        wp = f"enc_p.encoder.attn_layers.{i}."
        np1 = f"enc_p.encoder.norm_layers_1.{i}."
        ffn = f"enc_p.encoder.ffn_layers.{i}."
        c1w = np.asarray(w[ffn + "conv_1.weight"])
        c1b = np.asarray(w[ffn + "conv_1.bias"])
        c1w_id = self._wpers_id(c1w)
        gx_x2_ffn = self.alloc(n_emb)
        gw_c1 = self.alloc(int(np.prod(c1w.shape)))
        gb_c1 = self.alloc(int(np.prod(c1b.shape)))
        for op, ob in ((24, gx_x2_ffn), (25, gw_c1), (26, gb_c1)):
            nodes.append((op, fwd_graph.slots[f"l{i}.in_x2"], c1w_id,
                          gy1_buf, 0,
                          (B, hid, hid, P, int(c1w.shape[0]), 3, 1, 1, 1,
                           ob, 1)))
        out[pfx + "gx_x2_from_ffn"] = gx_x2_ffn
        out[pfx + "gw_c1"] = gw_c1
        out[pfx + "gb_c1"] = gb_c1
        # --- add(x3 = xln + y2) 两支合并 ---
        gx2 = self.alloc(n_emb)
        nodes.append((7, gx2, g_ln2_hp, 0, 0, (n_emb,) + (0,) * 10))
        nodes.append((3, gx2, gx_x2_ffn, 0, 0, (n_emb,) + (0,) * 10))
        # --- ln1 bwd ---
        gx2_t = self.alloc(n_emb)
        for b0 in range(B):
            nodes.append((19, gx2, 0, gx2_t, 0,
                          (hid, P, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
        n1g_id = self._wpers_id(np.asarray(w[np1 + "gamma"]))
        g_ln1_in = self.alloc(n_emb)
        g_ln1_g = self.alloc(hid)
        g_ln1_b = self.alloc(hid)
        for mode, ob in ((0, g_ln1_in), (1, g_ln1_g), (2, g_ln1_b)):
            nodes.append((45, gx2_t, fwd_graph.slots[f"l{i}.in_xt"],
                          n1g_id, 0,
                          (B * P, hid, EPS_BITS, mode,
                           0, 0, 0, 0, 0, ob, 0)))
        g_ln1_hp = self.alloc(n_emb)
        for b0 in range(B):
            nodes.append((19, g_ln1_in, 0, g_ln1_hp, 0,
                          (P, hid, ONE_BITS, 0, 0, 0, 0, 0, 0, 0)))
        out[pfx + "gx_x1t"] = g_ln1_in
        out[pfx + "g_ln1_g"] = g_ln1_g
        out[pfx + "g_ln1_b"] = g_ln1_b
        out[pfx + "g_ln1_hp"] = g_ln1_hp
        # --- conv_o bwd：go=g_ln1_hp, x=attn_in ---
        cow = np.asarray(w[wp + "conv_o.weight"])
        cob = np.asarray(w[wp + "conv_o.bias"])
        cow_id = self._wpers_id(cow)
        gx_attn_in = self.alloc(n_emb)
        gw_co = self.alloc(int(np.prod(cow.shape)))
        gb_co = self.alloc(int(np.prod(cob.shape)))
        for op, ob in ((24, gx_attn_in), (25, gw_co), (26, gb_co)):
            nodes.append((op, fwd_graph.slots[f"l{i}.attn_in"], cow_id,
                          g_ln1_hp, 0,
                          (B, hid, hid, P, int(cow.shape[0]), 1, 1, 0, 0,
                           ob, 1)))
        out[pfx + "gx_attn_in"] = gx_attn_in
        out[pfx + "gw_co"] = gw_co
        out[pfx + "gb_co"] = gb_co
        # --- 残差支：本层 x 梯度（= g_ln1_hp 拷贝，避免被后续覆写）---
        gx_out = self.alloc(n_emb)
        nodes.append((7, gx_out, g_ln1_hp, 0, 0, (n_emb,) + (0,) * 10))
        out[pfx + "gx_out"] = gx_out
        return nodes, out

    def _build_enc_qkv_bwd(self, enc, cfg, B, P, i, fwd_graph, gx_res_buf,
                           gx_out_buf):
        """单层 conv_q/k/v 反向图。

        输入（接线层 set_input）：
          out[pfx+"g_q"/"g_k"/"g_v"]：conv_q/k/v 的 go（[B,hid,P]）
          gx_res_buf：残差支梯度（dense 图 gx_out，[B,hid,P]）
        输出：
          gx_out_buf：gx_res + gx_q + gx_k + gx_v（= 本层输入的梯度）
          out[pfx+"gw_q"/"gb_q"/... ]：q/k/v 权重/偏置梯度
        """
        nodes = []
        out = {}
        hid = int(cfg.hidden)
        n_emb = int(B * hid * P)
        w = enc.w
        pfx = f"l{i}."
        wp = f"enc_p.encoder.attn_layers.{i}."
        x_buf = fwd_graph.slots[f"l{i}.x"]
        gx_cur = gx_out_buf
        nodes.append((7, gx_cur, gx_res_buf, 0, 0, (n_emb,) + (0,) * 10))
        for sk in ("q", "k", "v"):
            g_go = self.alloc(n_emb)
            out[pfx + f"g_{sk}"] = g_go
            cw = np.asarray(w[wp + f"conv_{sk}.weight"])
            cb = np.asarray(w[wp + f"conv_{sk}.bias"])
            cw_id = self._wpers_id(cw)
            gx_c = self.alloc(n_emb)
            gw_c = self.alloc(int(np.prod(cw.shape)))
            gb_c = self.alloc(int(np.prod(cb.shape)))
            for op, ob in ((24, gx_c), (25, gw_c), (26, gb_c)):
                nodes.append((op, x_buf, cw_id, g_go, 0,
                              (B, hid, hid, P, int(cw.shape[0]), 1, 1, 0, 0,
                               ob, 1)))
            out[pfx + f"gw_{sk}"] = gw_c
            out[pfx + f"gb_{sk}"] = gb_c
            nodes.append((3, gx_cur, gx_c, 0, 0, (n_emb,) + (0,) * 10))
        out[pfx + "gx_next"] = gx_cur
        return nodes, out



    # -- enc_q 前向分段图集（T4-1）----------------------------------------
    def _build_encq(self, encq, B, F):
        """构建 PosteriorEncoder（enc_q）前向分段图集。encq: PosteriorEncoder
        （只读权重数组）。段图（键名对齐 vits_train _forward_graph 衔接）：
          pre : conv1d(x→h) + mul_inplace(xmask) → h        （2 节点）
          cond: conv1d(g→g_cond)                             （gin≠0 时，1 节点）
          in.{i} / rs.{i}: 每层 WN 的 in / res_skip conv（各 1 节点；
                          kernel/pad 由权重 shape 推导）
          proj: conv1d(h→stats) + mul_inplace(xmask) → stats（2 节点）
        conv1d 图节点 p=(B, Ci, L, Co, K, s, pad_l, pad_r, dil, out@p9, 0)；
        mul/add 节点 p=(n,)+(0,)*10。xmask 槽按 [B,2*hid,F] 分配：pre mul
        只读前 n_hid 元素、proj mul 读全量（值同 broadcast 前缀一致）。
        """
        hid = int(encq.hidden)
        wn = encq.wn
        n_layers = wn.n_layers
        pre_w = np.asarray(encq.pre_w)
        proj_w = np.asarray(encq.proj_w)
        spec_ch = int(pre_w.shape[1])
        K_pre = int(pre_w.shape[2])
        pad_pre = (K_pre - 1) // 2
        K_proj = int(proj_w.shape[2])
        pad_proj = (K_proj - 1) // 2
        gin = 0 if wn.cond_w is None else int(wn.cond_w.shape[1])
        n_hid = int(B * hid * F)
        n_2h = int(B * 2 * hid * F)
        n_spec = int(B * spec_ch * F)

        ghs, wslots, slots, outs = {}, {}, {}, {}

        def alloc_w(n, name):
            bid = self.alloc(int(n))
            wslots[name] = bid
            return bid

        def alloc_s(n, name):
            bid = self.alloc(int(n))
            slots[name] = bid
            return bid

        def out_entry(name, bid, shape):
            outs[name] = (bid, tuple(shape))

        # -- 输入/中间槽 --
        x_buf = alloc_s(n_spec, "x")               # spec [B,spec_ch,F]
        xmask_buf = alloc_s(n_2h, "xmask")         # xmask_full [B,2hid,F]
        h_buf = alloc_s(n_hid, "h")                # pre 输出 / proj 输入
        cur_buf = alloc_s(n_hid, "cur")
        acts_buf = alloc_s(n_hid, "acts")
        xin_buf = alloc_s(n_2h, "xin")
        rs_buf = alloc_s(n_2h, "rs")
        stats_buf = alloc_s(n_2h, "stats")
        if gin:
            g_buf = alloc_s(int(B * gin), "g")     # g [B,gin,1]
            gc_buf = alloc_s(int(B * 2 * hid * n_layers), "g_cond")
        # -- 权重槽 --
        alloc_w(int(pre_w.size), "pre_w")
        alloc_w(int(encq.pre_b.size), "pre_b")
        alloc_w(int(proj_w.size), "proj_w")
        alloc_w(int(encq.proj_b.size), "proj_b")
        if gin:
            alloc_w(int(wn.cond_w.size), "cond_w")
            alloc_w(int(wn.cond_b.size), "cond_b")
        for i in range(n_layers):
            alloc_w(int(wn.in_w[i].size), f"in.{i}.w")
            alloc_w(int(wn.in_b[i].size), f"in.{i}.b")
            alloc_w(int(wn.rs_w[i].size), f"rs.{i}.w")
            alloc_w(int(wn.rs_b[i].size), f"rs.{i}.b")

        # ===== C 路线 路B：整链单图（whole-chain single graph）=====
        # 全链一次性 run；每层独立槽（record_* 快照在 run 后读取，需每值独立
        # buffer 不被覆写）。节点：conv(op2)/add_inplace(op3)/mul_inplace(op4)/
        # activation_fwd(op39)/broadcast add(op50)/broadcast mul(op51)/
        # slice(op53)/exp(op57)。op51 用于等形或广播逐元素乘（写独立 out）。
        nodes = []
        xmask1_buf = alloc_s(int(B * F), "xmask1")   # [B,1,F] 原始 mask
        out_entry("xmask1", xmask1_buf, (B, 1, F))
        M1 = (B, 1, F)

        def c2d(x_ref, wname, bname, cin, cout, K, pad, out_buf, L=F):
            nodes.append((2, x_ref, wslots[wname], wslots[bname], 0,
                          (B, cin, L, cout, K, 1, pad, pad, 1, out_buf, 0)))

        def bmul(a_ref, b_ref, ash, bsh, out_buf):
            nodes.append((51, a_ref, b_ref, 0, 0,
                          (3, ash[0], ash[1], ash[2], 0,
                           bsh[0], bsh[1], bsh[2], 0, out_buf, 0)))

        def badd(a_ref, b_ref, ash, bsh, out_buf):
            nodes.append((50, a_ref, b_ref, 0, 0,
                          (3, ash[0], ash[1], ash[2], 0,
                           bsh[0], bsh[1], bsh[2], 0, out_buf, 0)))

        def slc(src, axis, start, ishape, out_len, out_buf):
            nodes.append((53, src, 0, 0, 0,
                          (3, axis, start, ishape[0], ishape[1], ishape[2], 0,
                           out_len, 0, out_buf, 0)))

        # pre conv + mask
        h0_buf = alloc_s(n_hid, "h0")
        c2d(x_buf, "pre_w", "pre_b", spec_ch, hid, K_pre, pad_pre, h0_buf)
        out_entry("h0", h0_buf, (B, hid, F))
        h_buf = alloc_s(n_hid, "h")
        bmul(h0_buf, xmask1_buf, (B, hid, F), M1, h_buf)
        out_entry("h", h_buf, (B, hid, F))
        if gin:
            c2d(g_buf, "cond_w", "cond_b", gin, 2 * hid * n_layers, 1, 0,
                gc_buf, L=1)
            out_entry("g_cond", gc_buf, (B, 2 * hid * n_layers, 1))
        # WN 链
        cur_buf = h_buf
        out_acc = None
        for i in range(n_layers):
            Kw = int(wn.in_w[i].shape[2]); pw = (Kw - 1) // 2
            xin_buf = alloc_s(n_2h, f"xin.{i}")
            c2d(cur_buf, f"in.{i}.w", f"in.{i}.b", hid, 2 * hid, Kw, pw, xin_buf)
            out_entry(f"xin.{i}", xin_buf, (B, 2 * hid, F))
            if gin:
                off = i * 2 * hid
                gl_buf = alloc_s(int(B * 2 * hid), f"gl.{i}")
                slc(gc_buf, 1, off, (B, 2 * hid * n_layers, 1), 2 * hid, gl_buf)
                out_entry(f"gl.{i}", gl_buf, (B, 2 * hid, 1))
                actsin_buf = alloc_s(n_2h, f"actsin.{i}")
                badd(xin_buf, gl_buf, (B, 2 * hid, F), (B, 2 * hid, 1), actsin_buf)
            else:
                actsin_buf = xin_buf
            out_entry(f"actsin.{i}", actsin_buf, (B, 2 * hid, F))
            slt = alloc_s(n_hid, f"slt.{i}")
            slc(actsin_buf, 1, 0, (B, 2 * hid, F), hid, slt)
            out_entry(f"slt.{i}", slt, (B, hid, F))
            tanh_buf = alloc_s(n_hid, f"tanh.{i}")
            nodes.append((39, slt, 0, tanh_buf, 0,
                          (B * hid * F, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
            out_entry(f"tanh.{i}", tanh_buf, (B, hid, F))
            sls = alloc_s(n_hid, f"sls.{i}")
            slc(actsin_buf, 1, hid, (B, 2 * hid, F), hid, sls)
            out_entry(f"sls.{i}", sls, (B, hid, F))
            sig_buf = alloc_s(n_hid, f"sig.{i}")
            nodes.append((39, sls, 0, sig_buf, 0,
                          (B * hid * F, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
            out_entry(f"sig.{i}", sig_buf, (B, hid, F))
            acts_buf = alloc_s(n_hid, f"acts.{i}")
            bmul(tanh_buf, sig_buf, (B, hid, F), (B, hid, F), acts_buf)
            out_entry(f"acts.{i}", acts_buf, (B, hid, F))
            Kr = int(wn.rs_w[i].shape[2]); pr = (Kr - 1) // 2
            Co_rs = int(wn.rs_w[i].shape[0])
            rs_buf = alloc_s(int(B * Co_rs * F), f"rs.{i}")
            c2d(acts_buf, f"rs.{i}.w", f"rs.{i}.b", hid, Co_rs, Kr, pr, rs_buf)
            out_entry(f"rs.{i}", rs_buf, (B, Co_rs, F))
            if i < n_layers - 1:
                res_buf = alloc_s(n_hid, f"res.{i}")
                slc(rs_buf, 1, 0, (B, Co_rs, F), hid, res_buf)
                out_entry(f"res.{i}", res_buf, (B, hid, F))
                curadd = alloc_s(n_hid, f"curadd.{i}")
                badd(cur_buf, res_buf, (B, hid, F), (B, hid, F), curadd)
                out_entry(f"curadd.{i}", curadd, (B, hid, F))
                cur_next = alloc_s(n_hid, f"cur.{i + 1}")
                bmul(curadd, xmask1_buf, (B, hid, F), M1, cur_next)
                out_entry(f"cur.{i + 1}", cur_next, (B, hid, F))
                skip = alloc_s(n_hid, f"skip.{i}")
                slc(rs_buf, 1, hid, (B, Co_rs, F), hid, skip)
                out_entry(f"skip.{i}", skip, (B, hid, F))
                if out_acc is None:
                    out_acc = skip
                else:
                    oa = alloc_s(n_hid, f"outacc.{i}")
                    badd(out_acc, skip, (B, hid, F), (B, hid, F), oa)
                    out_entry(f"outacc.{i}", oa, (B, hid, F))
                    out_acc = oa
                cur_buf = cur_next
            else:
                if out_acc is None:
                    out_acc = rs_buf
                else:
                    oa = alloc_s(n_hid, f"outacc.{i}")
                    badd(out_acc, rs_buf, (B, hid, F), (B, hid, F), oa)
                    out_entry(f"outacc.{i}", oa, (B, hid, F))
                    out_acc = oa
        outm = alloc_s(n_hid, "out_m")
        bmul(out_acc, xmask1_buf, (B, hid, F), M1, outm)
        out_entry("out_m", outm, (B, hid, F))
        # proj conv + mask
        statsc = alloc_s(n_2h, "statsc")
        c2d(outm, "proj_w", "proj_b", hid, 2 * hid, K_proj, pad_proj, statsc)
        out_entry("statsc", statsc, (B, 2 * hid, F))
        bmul(statsc, xmask1_buf, (B, 2 * hid, F), M1, stats_buf)
        out_entry("stats0", stats_buf, (B, 2 * hid, F))
        out_entry("stats", stats_buf, (B, 2 * hid, F))
        # m / logs / z
        m_buf2 = alloc_s(n_hid, "m")
        slc(stats_buf, 1, 0, (B, 2 * hid, F), hid, m_buf2)
        out_entry("m", m_buf2, (B, hid, F))
        logs_buf2 = alloc_s(n_hid, "logs")
        slc(stats_buf, 1, hid, (B, 2 * hid, F), hid, logs_buf2)
        out_entry("logs", logs_buf2, (B, hid, F))
        explogs = alloc_s(n_hid, "explogs")
        nodes.append((57, logs_buf2, 0, 0, 0,
                      (n_hid, 0, 0, 0, 0, 0, 0, 0, 0, explogs, 0)))
        out_entry("explogs", explogs, (B, hid, F))
        randn_buf = alloc_s(n_hid, "randn")
        out_entry("randn", randn_buf, (B, hid, F))
        mulr = alloc_s(n_hid, "mulrandn")
        bmul(explogs, randn_buf, (B, hid, F), (B, hid, F), mulr)
        out_entry("mulrandn", mulr, (B, hid, F))
        addm = alloc_s(n_hid, "addm")
        badd(m_buf2, mulr, (B, hid, F), (B, hid, F), addm)
        out_entry("addm", addm, (B, hid, F))
        z_buf = alloc_s(n_hid, "z")
        bmul(addm, xmask1_buf, (B, hid, F), (B, 1, F), z_buf)
        out_entry("z", z_buf, (B, hid, F))

        ghs["main"] = self.build(nodes)
        return EncGraph(self, ("encq", B, F), ghs, slots, wslots, outs)

    # -- flow 前向分段图集（T4-1）-----------------------------------------
    def _build_flow(self, block, B, F):
        """构建 ResidualCouplingBlock（flow）前向分段图集。block:
        ResidualCouplingBlockTrain（4 层 idx 0,2,4,6）。每层 8 段图：
          l{idx}.pre / l{idx}.cond（gin≠0）/ l{idx}.in.{i} / l{idx}.rs.{i}
          （i=0..2）/ l{idx}.post；段间 Python 衔接（slice/add/mul/
          concat/flip 为 tape op）。4 层共享输入/中间槽（顺序 run 无冲突，
          权重槽带层前缀）。conv 参数（K/pad）由权重 shape 推导。
        """
        layer0 = block.layers[0]
        hid = int(layer0.wn.hidden)
        half = hid // 2
        n_hid = int(B * hid * F)
        n_half = int(B * half * F)
        n_2h = int(B * 2 * hid * F)
        gin = 0 if layer0.wn.cond_w is None else int(layer0.wn.cond_w.shape[1])

        ghs, wslots, slots, outs = {}, {}, {}, {}

        def alloc_w(n, name):
            bid = self.alloc(int(n))
            wslots[name] = bid
            return bid

        def alloc_s(n, name):
            bid = self.alloc(int(n))
            slots[name] = bid
            return bid

        def out_entry(name, bid, shape):
            outs[name] = (bid, tuple(shape))

        # ===== C 路线 路B：整链单图 =====
        nodes = []
        xmask1_buf = alloc_s(int(B * F), "xmask1")   # [B,1,F]
        out_entry("xmask1", xmask1_buf, (B, 1, F))
        M1 = (B, 1, F)
        x_buf = alloc_s(n_hid, "x_in")
        out_entry("x_in", x_buf, (B, hid, F))
        if gin:
            g_buf = alloc_s(int(B * gin), "g")
            gc_buf = alloc_s(int(B * 2 * hid * 3), "g_cond")
            out_entry("g_cond", gc_buf, (B, 2 * hid * 3, 1))

        def c2d(x_ref, wname, bname, cin, cout, K, pad, out_buf, L=F):
            nodes.append((2, x_ref, wslots[wname], wslots[bname], 0,
                          (B, cin, L, cout, K, 1, pad, pad, 1, out_buf, 0)))

        def bmul(a_ref, b_ref, ash, bsh, out_buf):
            nodes.append((51, a_ref, b_ref, 0, 0,
                          (3, ash[0], ash[1], ash[2], 0,
                           bsh[0], bsh[1], bsh[2], 0, out_buf, 0)))

        def badd(a_ref, b_ref, ash, bsh, out_buf):
            nodes.append((50, a_ref, b_ref, 0, 0,
                          (3, ash[0], ash[1], ash[2], 0,
                           bsh[0], bsh[1], bsh[2], 0, out_buf, 0)))

        def slc(src, axis, start, ishape, out_len, out_buf):
            nodes.append((53, src, 0, 0, 0,
                          (3, axis, start, ishape[0], ishape[1], ishape[2], 0,
                           out_len, 0, out_buf, 0)))

        def act(src, mode, out_buf, n):
            nodes.append((39, src, 0, out_buf, 0,
                          (n, mode, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

        def cat(a_ref, b_ref, ash, bsh, axis, out_buf):
            nodes.append((58, a_ref, b_ref, 0, 0,
                          (3, axis, ash[0], ash[1], ash[2], 0,
                           bsh[0], bsh[1], bsh[2], 0, out_buf)))

        def flp(src, axis, shape, out_buf):
            nodes.append((59, src, 0, 0, 0,
                          (3, axis, shape[0], shape[1], shape[2], 0, 0, 0, 0,
                           out_buf, 0)))

        # -- 权重槽 --
        for j, layer in enumerate(block.layers):
            idx = j * 2
            wn = layer.wn
            alloc_w(int(np.asarray(layer.pre_w).size), f"l{idx}.pre_w")
            alloc_w(int(np.asarray(layer.pre_b).size), f"l{idx}.pre_b")
            alloc_w(int(np.asarray(layer.post_w).size), f"l{idx}.post_w")
            alloc_w(int(np.asarray(layer.post_b).size), f"l{idx}.post_b")
            if gin:
                alloc_w(int(wn.cond_w.size), f"l{idx}.cond_w")
                alloc_w(int(wn.cond_b.size), f"l{idx}.cond_b")
            for i in range(wn.n_layers):
                alloc_w(int(wn.in_w[i].size), f"l{idx}.in.{i}.w")
                alloc_w(int(wn.in_b[i].size), f"l{idx}.in.{i}.b")
                alloc_w(int(wn.rs_w[i].size), f"l{idx}.rs.{i}.w")
                alloc_w(int(wn.rs_b[i].size), f"l{idx}.rs.{i}.b")

        for j, layer in enumerate(block.layers):
            idx = j * 2
            wn = layer.wn
            pre_w = np.asarray(layer.pre_w)
            post_w = np.asarray(layer.post_w)
            K_pre = int(pre_w.shape[2]); pad_pre = (K_pre - 1) // 2
            K_post = int(post_w.shape[2]); pad_post = (K_post - 1) // 2
            Ci_pre = int(pre_w.shape[1])
            # slice x0/x1
            if j == 0:
                src = x_buf
                out_entry("x_in", x_buf, (B, hid, F))
            else:
                src = x_buf
            x0_buf = alloc_s(n_half, f"l{idx}.x0")
            slc(src, 1, 0, (B, hid, F), half, x0_buf)
            out_entry(f"l{idx}.x0", x0_buf, (B, half, F))
            x1_buf = alloc_s(n_half, f"l{idx}.x1")
            slc(src, 1, half, (B, hid, F), half, x1_buf)
            out_entry(f"l{idx}.x1", x1_buf, (B, half, F))
            # pre conv + mask
            h0_buf = alloc_s(n_hid, f"l{idx}.h0")
            c2d(x0_buf, f"l{idx}.pre_w", f"l{idx}.pre_b", Ci_pre, hid, K_pre,
                pad_pre, h0_buf)
            out_entry(f"l{idx}.h0", h0_buf, (B, hid, F))
            h_buf = alloc_s(n_hid, f"l{idx}.h")
            bmul(h0_buf, xmask1_buf, (B, hid, F), M1, h_buf)
            out_entry(f"l{idx}.h", h_buf, (B, hid, F))
            if gin:
                c2d(g_buf, f"l{idx}.cond_w", f"l{idx}.cond_b", gin,
                    2 * hid * wn.n_layers, 1, 0, gc_buf, L=1)
                out_entry(f"l{idx}.g_cond", gc_buf,
                          (B, 2 * hid * wn.n_layers, 1))
            # WN 链
            cur = h_buf
            out_acc = None
            for i in range(wn.n_layers):
                Kw = int(wn.in_w[i].shape[2]); pw = (Kw - 1) // 2
                xin = alloc_s(n_2h, f"l{idx}.xin.{i}")
                c2d(cur, f"l{idx}.in.{i}.w", f"l{idx}.in.{i}.b", hid,
                    2 * hid, Kw, pw, xin)
                out_entry(f"l{idx}.xin.{i}", xin, (B, 2 * hid, F))
                if gin:
                    off = i * 2 * hid
                    gl = alloc_s(int(B * 2 * hid), f"l{idx}.gl.{i}")
                    slc(gc_buf, 1, off, (B, 2 * hid * wn.n_layers, 1),
                        2 * hid, gl)
                    out_entry(f"l{idx}.gl.{i}", gl, (B, 2 * hid, 1))
                    actsin = alloc_s(n_2h, f"l{idx}.actsin.{i}")
                    badd(xin, gl, (B, 2 * hid, F), (B, 2 * hid, 1), actsin)
                else:
                    actsin = xin
                out_entry(f"l{idx}.actsin.{i}", actsin, (B, 2 * hid, F))
                slt = alloc_s(n_hid, f"l{idx}.slt.{i}")
                slc(actsin, 1, 0, (B, 2 * hid, F), hid, slt)
                out_entry(f"l{idx}.slt.{i}", slt, (B, hid, F))
                t = alloc_s(n_hid, f"l{idx}.tanh.{i}")
                act(slt, 1, t, B * hid * F)
                out_entry(f"l{idx}.tanh.{i}", t, (B, hid, F))
                sls = alloc_s(n_hid, f"l{idx}.sls.{i}")
                slc(actsin, 1, hid, (B, 2 * hid, F), hid, sls)
                out_entry(f"l{idx}.sls.{i}", sls, (B, hid, F))
                s = alloc_s(n_hid, f"l{idx}.sig.{i}")
                act(sls, 0, s, B * hid * F)
                out_entry(f"l{idx}.sig.{i}", s, (B, hid, F))
                acts = alloc_s(n_hid, f"l{idx}.acts.{i}")
                bmul(t, s, (B, hid, F), (B, hid, F), acts)
                out_entry(f"l{idx}.acts.{i}", acts, (B, hid, F))
                Kr = int(wn.rs_w[i].shape[2]); pr = (Kr - 1) // 2
                Co_rs = int(wn.rs_w[i].shape[0])
                rs = alloc_s(int(B * Co_rs * F), f"l{idx}.rs.{i}")
                c2d(acts, f"l{idx}.rs.{i}.w", f"l{idx}.rs.{i}.b", hid, Co_rs,
                    Kr, pr, rs)
                out_entry(f"l{idx}.rs.{i}", rs, (B, Co_rs, F))
                if i < wn.n_layers - 1:
                    res = alloc_s(n_hid, f"l{idx}.res.{i}")
                    slc(rs, 1, 0, (B, Co_rs, F), hid, res)
                    out_entry(f"l{idx}.res.{i}", res, (B, hid, F))
                    curadd = alloc_s(n_hid, f"l{idx}.curadd.{i}")
                    badd(cur, res, (B, hid, F), (B, hid, F), curadd)
                    out_entry(f"l{idx}.curadd.{i}", curadd, (B, hid, F))
                    curn = alloc_s(n_hid, f"l{idx}.cur.{i + 1}")
                    bmul(curadd, xmask1_buf, (B, hid, F), M1, curn)
                    out_entry(f"l{idx}.cur.{i + 1}", curn, (B, hid, F))
                    skip = alloc_s(n_hid, f"l{idx}.skip.{i}")
                    slc(rs, 1, hid, (B, Co_rs, F), hid, skip)
                    out_entry(f"l{idx}.skip.{i}", skip, (B, hid, F))
                    if out_acc is None:
                        out_acc = skip
                    else:
                        oa = alloc_s(n_hid, f"l{idx}.outacc.{i}")
                        badd(out_acc, skip, (B, hid, F), (B, hid, F), oa)
                        out_entry(f"l{idx}.outacc.{i}", oa, (B, hid, F))
                        out_acc = oa
                    cur = curn
                else:
                    if out_acc is None:
                        out_acc = rs
                    else:
                        oa = alloc_s(n_hid, f"l{idx}.outacc.{i}")
                        badd(out_acc, rs, (B, hid, F), (B, hid, F), oa)
                        out_entry(f"l{idx}.outacc.{i}", oa, (B, hid, F))
                        out_acc = oa
            hout = alloc_s(n_hid, f"l{idx}.hout")
            bmul(out_acc, xmask1_buf, (B, hid, F), M1, hout)
            out_entry(f"l{idx}.hout", hout, (B, hid, F))
            # post conv + mask
            m0 = alloc_s(n_half, f"l{idx}.m0")
            c2d(hout, f"l{idx}.post_w", f"l{idx}.post_b", hid, half, K_post,
                pad_post, m0)
            out_entry(f"l{idx}.m0", m0, (B, half, F))
            m = alloc_s(n_half, f"l{idx}.m")
            bmul(m0, xmask1_buf, (B, half, F), M1, m)
            out_entry(f"l{idx}.m", m, (B, half, F))
            # x1' = (m + x1) * xmask  → mean_only exp(logs)=1
            x1a = alloc_s(n_half, f"l{idx}.x1a")
            badd(m, x1_buf, (B, half, F), (B, half, F), x1a)
            out_entry(f"l{idx}.x1a", x1a, (B, half, F))
            x1n = alloc_s(n_half, f"l{idx}.x1n")
            bmul(x1a, xmask1_buf, (B, half, F), M1, x1n)
            out_entry(f"l{idx}.x1n", x1n, (B, half, F))
            # concat [x0, x1n] → xc
            xc = alloc_s(n_hid, f"l{idx}.xc")
            cat(x0_buf, x1n, (B, half, F), (B, half, F), 1, xc)
            out_entry(f"l{idx}.xc", xc, (B, hid, F))
            # flip axis=1
            xf = alloc_s(n_hid, f"l{idx}.xf")
            flp(xc, 1, (B, hid, F), xf)
            out_entry(f"l{idx}.xf", xf, (B, hid, F))
            # 下一层输入
            x_buf = xf
            out_entry(f"l{idx}.xout", xf, (B, hid, F))

        out_entry("y", x_buf, (B, hid, F))
        ghs["main"] = self.build(nodes)
        return EncGraph(self, ("flow", B, F), ghs, slots, wslots, outs)

    # -- dec 生成器整链图（T3-c）-----------------------------------------
    def _build_dec(self, dec, cfg, B, Tf, har_L):
        """构建 dec 前向整链单图。dec: GeneratorNSFTrain（只读权重形状）。
        节点严格拓扑序（与 _forward_br 值依赖一致）；权重槽固定，每步
        set_input 覆写（去 wpers 缓存，因 deweight 每步新数组）。
        buffer id 由 alloc 分配（独立段约定 100+，非强制）。
        返回 DecGraph。
        """
        LRELU01 = 0x3DCCCCCD   # leaky slope 0.1
        LRELU001 = 0x3C23D70A  # leaky slope 0.01
        nodes = []
        wslots = {}
        outs = {}

        def alloc_w(nfloats, name):
            bid = self.alloc(int(nfloats))
            wslots[name] = bid
            return bid

        def out_entry(name, bid, shape):
            outs[name] = (bid, tuple(shape))

        # -- 权重固定槽（元素数=数组大小；内容每步覆写）--
        alloc_w(np.asarray(dec.conv_pre_w).size, "pre_w")
        alloc_w(np.asarray(dec.conv_pre_b).size, "pre_b")
        alloc_w(np.asarray(dec.conv_post_w).size, "post_w")
        for i in range(dec.n_ups):
            alloc_w(np.asarray(dec.ups_w[i]).size, f"up.{i}.w")
            alloc_w(np.asarray(dec.ups_b[i]).size, f"up.{i}.b")
            alloc_w(np.asarray(dec.noise_w[i]).size, f"ns.{i}.w")
            alloc_w(np.asarray(dec.noise_b[i]).size, f"ns.{i}.b")
        for r in range(len(dec.resblocks)):
            rb = dec.resblocks[r]
            for j in range(3):
                alloc_w(np.asarray(rb.c1_w[j]).size, f"rb.{r}.{j}.c1w")
                alloc_w(np.asarray(rb.c1_b[j]).size, f"rb.{r}.{j}.c1b")
                alloc_w(np.asarray(rb.c2_w[j]).size, f"rb.{r}.{j}.c2w")
                alloc_w(np.asarray(rb.c2_b[j]).size, f"rb.{r}.{j}.c2b")

        # -- 输入槽（har 通道 = noise_convs 输入通道，权重形状为准）--
        nw0 = np.asarray(dec.noise_w[0])
        har_c = int(nw0.shape[1])
        in_z = self.alloc(int(B * 192 * Tf))
        in_cond = self.alloc(int(B * 512 * Tf))
        in_har = self.alloc(int(B * har_c * har_L))

        # -- conv_pre (k7 s1 pad3 pad3) + cond add（图输入 #2 为 expand 后
        #    cond_full；record 侧仍用未广播 cond_t，镜像 _forward_br）--
        n0 = int(B * 512 * Tf)
        x0 = self.alloc(n0)
        nodes.append((2, in_z, wslots["pre_w"], wslots["pre_b"], 0,
                      (B, 192, Tf, 512, 7, 1, 3, 3, 1, x0, 0)))
        nodes.append((3, x0, in_cond, 0, 0, (n0,) + (0,) * 10))
        out_entry("x0", x0, (B, 512, Tf))     # conv_pre 输出（add 的 a）
        out_entry("x0a", x0, (B, 512, Tf))    # add 覆写后（下游 x）

        # -- ups 循环 --
        cur_in = x0
        ch_in, L_in = 512, Tf
        one_third = []
        for i in range(dec.n_ups):
            uw = np.asarray(dec.ups_w[i])
            k = int(uw.shape[2])
            stride = int(cfg.upsample_rates[i])
            pad = (k - stride) // 2
            ch_out = int(uw.shape[1])
            L_out = (L_in - 1) * stride - 2 * pad + (k - 1) + 1
            n_in = int(B * ch_in * L_in)
            n_out = int(B * ch_out * L_out)
            # copy + leaky(0.1) + convT
            lx = self.alloc(n_in)
            nodes.append((7, lx, cur_in, 0, 0, (n_in,) + (0,) * 10))
            nodes.append((6, lx, 0, 0, 0, (n_in, LRELU01) + (0,) * 9))
            out_entry(f"lx.{i}", lx, (B, ch_in, L_in))      # copy 输出
            out_entry(f"lx_lr.{i}", lx, (B, ch_in, L_in))  # leaky 覆写后
            up = self.alloc(n_out)
            nodes.append((5, lx, wslots[f"up.{i}.w"], wslots[f"up.{i}.b"], 0,
                          (B, ch_in, L_in, ch_out, k, stride, pad, 0, 1,
                           up, 0)))
            out_entry(f"up.{i}", up, (B, ch_out, L_out))    # convT 输出
            # noise conv1d
            nw = np.asarray(dec.noise_w[i])
            k_n = int(nw.shape[2])
            s_n = int(cfg.noise_strides[i])
            pad_n = s_n // 2
            L_ns = (har_L + 2 * pad_n - k_n) // s_n + 1
            if L_ns != L_out:  # pragma: no cover
                raise RuntimeError(
                    f"dec graph ups{i}: noise L {L_ns} != ups L {L_out}")
            ns = self.alloc(n_out)
            nodes.append((2, in_har, wslots[f"ns.{i}.w"],
                          wslots[f"ns.{i}.b"], 0,
                          (B, har_c, har_L, ch_out, k_n, s_n, pad_n, pad_n,
                           1, ns, 0)))
            out_entry(f"ns.{i}", ns, (B, ch_out, L_out))
            nodes.append((3, up, ns, 0, 0, (n_out,) + (0,) * 10))
            out_entry(f"up_a.{i}", up, (B, ch_out, L_out))  # add 覆写后
            # 3×ResBlock（同一 x_base=up 槽）
            rb_outs = []
            for j in range(3):
                rb = dec.resblocks[i * 3 + j]
                cur_r = self.alloc(n_out)
                nodes.append((7, cur_r, up, 0, 0, (n_out,) + (0,) * 10))
                out_entry(f"rb.{i * 3 + j}.cur", cur_r, (B, ch_out, L_out))
                cur_ref = cur_r
                for jj in range(3):
                    d = (1, 3, 5)[jj]
                    k_r = int(np.asarray(rb.c1_w[jj]).shape[2])
                    pad1 = (k_r * d - d) // 2
                    pad2 = (k_r - 1) // 2
                    lx_r = self.alloc(n_out)
                    nodes.append((7, lx_r, cur_ref, 0, 0,
                                  (n_out,) + (0,) * 10))
                    nodes.append((6, lx_r, 0, 0, 0,
                                  (n_out, LRELU01) + (0,) * 9))
                    out_entry(f"rb.{i * 3 + j}.lx.{jj}", lx_r,
                              (B, ch_out, L_out))
                    out_entry(f"rb.{i * 3 + j}.lx_lr.{jj}", lx_r,
                              (B, ch_out, L_out))
                    c1 = self.alloc(n_out)
                    nodes.append((2, lx_r,
                                  wslots[f"rb.{i * 3 + j}.{jj}.c1w"],
                                  wslots[f"rb.{i * 3 + j}.{jj}.c1b"], 0,
                                  (B, ch_out, L_out, ch_out, k_r, 1, pad1,
                                   pad1, d, c1, 0)))
                    out_entry(f"rb.{i * 3 + j}.c1.{jj}", c1,
                              (B, ch_out, L_out))
                    snap = self.alloc(n_out)
                    nodes.append((7, snap, c1, 0, 0, (n_out,) + (0,) * 10))
                    out_entry(f"rb.{i * 3 + j}.snap.{jj}", snap,
                              (B, ch_out, L_out))
                    nodes.append((6, c1, 0, 0, 0,
                                  (n_out, LRELU01) + (0,) * 9))
                    out_entry(f"rb.{i * 3 + j}.c1_lr.{jj}", c1,
                              (B, ch_out, L_out))
                    c2 = self.alloc(n_out)
                    nodes.append((2, c1,
                                  wslots[f"rb.{i * 3 + j}.{jj}.c2w"],
                                  wslots[f"rb.{i * 3 + j}.{jj}.c2b"], 0,
                                  (B, ch_out, L_out, ch_out, k_r, 1, pad2,
                                   pad2, 1, c2, 0)))
                    out_entry(f"rb.{i * 3 + j}.c2.{jj}", c2,
                              (B, ch_out, L_out))
                    nodes.append((3, c2, cur_ref, 0, 0,
                                  (n_out,) + (0,) * 10))
                    out_entry(f"rb.{i * 3 + j}.c2_a.{jj}", c2,
                              (B, ch_out, L_out))
                    cur_ref = c2
                rb_outs.append(c2)   # RB 输出 = 最后 add 覆写的 c2 槽
            # xs = rb0+rb1+rb2（copy+add 两次）
            t1 = self.alloc(n_out)
            nodes.append((7, t1, rb_outs[0], 0, 0, (n_out,) + (0,) * 10))
            out_entry(f"t1.{i}", t1, (B, ch_out, L_out))
            out_entry(f"t1a.{i}", t1, (B, ch_out, L_out))
            nodes.append((3, t1, rb_outs[1], 0, 0, (n_out,) + (0,) * 10))
            t2 = self.alloc(n_out)
            nodes.append((7, t2, t1, 0, 0, (n_out,) + (0,) * 10))
            out_entry(f"t2.{i}", t2, (B, ch_out, L_out))
            out_entry(f"t2a.{i}", t2, (B, ch_out, L_out))
            nodes.append((3, t2, rb_outs[2], 0, 0, (n_out,) + (0,) * 10))
            # ÷3：copy 到新槽再 mul_inplace（t2 原值保留供 record）
            xm = self.alloc(n_out)
            nodes.append((7, xm, t2, 0, 0, (n_out,) + (0,) * 10))
            ot = self.alloc(n_out)
            self.set_input(np.full(n_out, 1.0 / 3.0, np.float32), ot)
            one_third.append(ot)
            nodes.append((4, xm, ot, 0, 0, (n_out,) + (0,) * 10))
            out_entry(f"xm.{i}", xm, (B, ch_out, L_out))
            cur_in = xm
            ch_in, L_in = ch_out, L_out

        # -- 段2：leaky(0.01) + conv_post（无 bias）--
        n4 = int(B * ch_in * L_in)
        nodes.append((6, cur_in, 0, 0, 0, (n4, LRELU001) + (0,) * 9))
        out_entry("xm_lr", cur_in, (B, ch_in, L_in))
        kp = int(np.asarray(dec.conv_post_w).shape[2])
        y_pre = self.alloc(int(B * 1 * L_in))
        nodes.append((2, cur_in, wslots["post_w"], 0, 0,
                      (B, ch_in, L_in, 1, kp, 1, 3, 3, 1, y_pre, 0)))
        out_entry("y_pre", y_pre, (B, 1, L_in))

        gh = self.build(nodes)
        return DecGraph(self, None, gh, in_z, in_cond, in_har, wslots, outs,
                        one_third)

    def _build_dec_bwd(self, dec, cfg, B, Tf, har_L, fwd_graph):
        """dec 反向整链图（C 路线 P4）。

        只图化"能 bit-exact 的大张量梯度"：
          - conv1d gx          = op24（基线已用，f32 bit-exact）
          - convT(ups) gx      = op47 mode0（累加序已对齐 op2 conv1d，实测
            maxdiff=0.0）
          - leaky_bwd = op22；add/copy = op3/op7；÷3 = op32 mul_const
        convT(ups) 的 gw/gb **留 host**（小张量，接线层 numpy，与基线一致）；
        out 暴露每层 convT 的 go 槽（g_up.{i}）。
        conv_post 无 bias（不产 gb）。消费 fwd_graph.outs 激活槽（就地覆写后
        符号判据等价，同 _build_s_bwd）。

        返回 (bwd_nodes, go_buf, out)。go_buf = g_y_pre [B,1,L4]（调用方
        set_input）。out：g_z / g_cond / g_har + 各段 gx/gw/gb + convT go。
        """
        LRELU01 = 0x3DCCCCCD
        LRELU001 = 0x3C23D70A
        nodes = []
        out = {}
        n_ups = dec.n_ups
        chs = [512]
        Ls = [Tf]
        for i in range(n_ups):
            uw = np.asarray(dec.ups_w[i]); k = int(uw.shape[2])
            s = int(cfg.upsample_rates[i]); pad = (k - s) // 2
            ch_out = int(uw.shape[1])
            L_out = (Ls[-1] - 1) * s - 2 * pad + (k - 1) + 1
            chs.append(ch_out); Ls.append(L_out)
        har_c = int(np.asarray(dec.noise_w[0]).shape[1])
        fo = fwd_graph.outs
        ws = fwd_graph.wslots

        def fb(nm):
            return fo[nm][0]

        _zero_bufs = []   # (buf, n)：每步 bwd run 前须重置为 0（累加器）
        fwd_graph.bwd_zero_bufs = _zero_bufs

        def zero(n):
            b = self.alloc(int(n))
            self.set_input(np.zeros(int(n), np.float32), b)
            _zero_bufs.append((b, int(n)))
            return b

        def c1bwd(x_ref, w_id, go_ref, co, ci, L, K, s, p, dil, tag):
            """conv1d bwd op24/25/26（groups=1）。返回 gx；gw/gb 存 out[tag.*]。"""
            gx = self.alloc(B * ci * L)
            gw = self.alloc(co * ci * K)
            gb = self.alloc(co)
            for op, ob in ((24, gx), (25, gw), (26, gb)):
                nodes.append((op, x_ref, w_id, go_ref, 0,
                              (B, ci, ci, L, co, K, s, p, p, ob, dil)))
            out[tag + ".gx"] = gx
            out[tag + ".gw"] = gw
            out[tag + ".gb"] = gb
            return gx

        def leaky_bwd(go_ref, x_ref, slope_bits, n):
            g = self.alloc(int(n))
            nodes.append((22, go_ref, x_ref, g, 0,
                          (int(n), slope_bits) + (0,) * 9))
            return g

        # ---- conv_post bwd（x=xm_lr [B,c4,L4]，w=post_w，无 bias，k3s1p3）----
        c4, L4 = chs[-1], Ls[-1]
        go_buf = self.alloc(int(B * 1 * L4))
        kp = int(np.asarray(dec.conv_post_w).shape[2])
        c1bwd(fb("xm_lr"), ws["post_w"], go_buf, 1, c4, L4, kp, 1, 3, 1, "post")
        # ---- leaky(0.01) bwd：xm_lr = leaky(xm_last)（x 槽即 post，符号等价）----
        g_xm = leaky_bwd(out["post.gx"], fb("xm_lr"), LRELU001, B * c4 * L4)

        # ---- noise conv gx 累加器 ----
        g_har = zero(int(B * har_c * har_L))
        # ---- conv_pre+cond 的 x0 梯度累加器（ups 0 的 copy 目标）----
        g_x0 = zero(int(B * 512 * Tf))

        # ---- ups 反向（i = n_ups-1 .. 0）----
        # g_cur = 本 ups 的输入梯度（dL/dxm_i）；每层结束由 copy bwd 重写为
        # 上一层的输入梯度（g_lx），而非累加——否则上层 g_cur 会串入下层。
        g_cur = g_xm
        for i in range(n_ups - 1, -1, -1):
            ci, Li, co, Lo = chs[i], Ls[i], chs[i + 1], Ls[i + 1]
            nco = int(B * co * Lo)
            # g_cur = grad(xm_i)（本 ups 输入梯度）
            out[f"g_xm.{i}"] = g_cur
            # ÷3 bwd：xm = t2a * (1/3) → grad(t2a)=grad(t2)=grad(t1a)=grad(t1)
            #      = grad(t2a)（t2a=t2+rb2、t2=t1a、t1a=t1+rb1、t1=rb0 全部透传）
            g_t2 = self.alloc(nco)
            nodes.append((7, g_t2, g_cur, 0, 0, (nco,) + (0,) * 10))
            nodes.append((32, g_t2, 0, 0, 0,
                          (nco, _f32_bits(1.0 / 3.0)) + (0,) * 9))
            out[f"g_t2a.{i}"] = g_t2   # grad(t2a/t2/t1a/t1/rb_j_out)
            # 3×ResBlock bwd：每个 rb 的输入梯度 g_a0，累加进 g_up_a。
            # 累加顺序 = tape.backward 逆序 merge（rb2 起、依次 += rb1、+= rb0，
            # 即 (go2+go1)+go0），与 baseline 逐位一致（T3-c 边界）。
            rb_a_grads = []
            for j in range(3):
                r = i * 3 + j
                rb = dec.resblocks[r]
                g_a_next = self.alloc(nco)
                nodes.append((7, g_a_next, g_t2, 0, 0, (nco,) + (0,) * 10))
                # 每 jj 的显式梯度出口（供接线层查表，见 _forward_graph_bwd）
                #   add_go_jj  = grad(a_{jj+1})（残差支，= add 的 go）
                #   in_grad_jj = grad(a_jj)（累加后，= copy 与 add 两支之和）
                for jj in range(2, -1, -1):
                    out[f"rb.{r}.{jj}.add_go"] = g_a_next
                    d = (1, 3, 5)[jj]
                    c1w = np.asarray(rb.c1_w[jj]); c2w = np.asarray(rb.c2_w[jj])
                    k_r = int(c1w.shape[2])
                    pad1 = (k_r * d - d) // 2
                    pad2 = (k_r - 1) // 2
                    # conv2 bwd：x=c1_lr，go=g_a_next → g_c1_lr。
                    # 权重用 fwd 图已上传的 deweighted 槽 ws[...]（非 raw w_v）。
                    gx_c2 = c1bwd(fb(f"rb.{r}.c1_lr.{jj}"),
                                  ws[f"rb.{r}.{jj}.c2w"], g_a_next,
                                  co, co, Lo, k_r, 1, pad2, 1,
                                  f"rb.{r}.{jj}.c2")
                    # leaky bwd：c1_lr = leaky(snap) → g_snap
                    g_c1 = leaky_bwd(gx_c2, fb(f"rb.{r}.snap.{jj}"),
                                     LRELU01, nco)
                    # conv1 bwd：x=lx_lr，go=g_c1 → g_lx_lr
                    gx_c1 = c1bwd(fb(f"rb.{r}.lx_lr.{jj}"),
                                  ws[f"rb.{r}.{jj}.c1w"], g_c1,
                                  co, co, Lo, k_r, 1, pad1, d,
                                  f"rb.{r}.{jj}.c1")
                    # 中间梯度出口（供接线层按 fwd op 名查表；与 tape 逐 op
                    # bp 的 id 累加语义严格对应）：
                    out[f"rb.{r}.{jj}.g_c2_a"] = g_a_next  # grad(c2_a)=add go
                    out[f"rb.{r}.{jj}.g_c2"] = g_a_next    # grad(c2)=conv2 go
                    out[f"rb.{r}.{jj}.g_c1_lr"] = gx_c2    # grad(c1_lr)=conv2 gx
                    out[f"rb.{r}.{jj}.g_snap"] = g_c1      # grad(snap)=leaky2 go
                    out[f"rb.{r}.{jj}.g_c1"] = g_c1        # grad(c1)=leaky2 in-grad
                    out[f"rb.{r}.{jj}.g_lx_lr"] = gx_c1    # grad(lx_lr)=conv1 gx
                    # deweight（w_v/w_g 梯度）由接线层 host 完成（复用
                    # _deweight_bp，RVC_TRAIN_BWD_F64 门控）——图内不再算。
                    # leaky bwd：lx_lr = leaky(lx) → g_lx（grad lx = conv1 in-grad）
                    g_lx = leaky_bwd(gx_c1, fb(f"rb.{r}.lx.{jj}"),
                                     LRELU01, nco)
                    out[f"rb.{r}.{jj}.g_lx"] = g_lx        # grad(lx)
                    out[f"rb.{r}.{jj}.g_cur"] = g_lx       # grad(cur_ref)=copy in-grad
                    # g_a[jj] = g_a[jj+1]（残差） + g_lx（c2 路径）
                    g_a_jj = self.alloc(nco)
                    nodes.append((7, g_a_jj, g_a_next, 0, 0, (nco,) + (0,) * 10))
                    nodes.append((3, g_a_jj, g_lx, 0, 0, (nco,) + (0,) * 10))
                    out[f"rb.{r}.{jj}.in_grad"] = g_a_jj
                    g_a_next = g_a_jj
                # g_a_next = g_a[0] = rb 输入梯度 → 收集（逆序 merge）
                rb_a_grads.append(g_a_next)
            # 逆序 merge：g_up_a = rb2_grad; += rb1_grad; += rb0_grad
            g_up_a = self.alloc(nco)
            nodes.append((7, g_up_a, rb_a_grads[2], 0, 0, (nco,) + (0,) * 10))
            for j in (1, 0):
                nodes.append((3, g_up_a, rb_a_grads[j], 0, 0,
                              (nco,) + (0,) * 10))
            out[f"g_up_a.{i}"] = g_up_a
            # add bwd：up_a = up + ns → g_up = g_ns = g_up_a
            g_up = self.alloc(nco)
            nodes.append((7, g_up, g_up_a, 0, 0, (nco,) + (0,) * 10))
            g_ns = self.alloc(nco)
            nodes.append((7, g_ns, g_up_a, 0, 0, (nco,) + (0,) * 10))
            out[f"g_up.{i}"] = g_up     # convT go（host gw 用）
            out[f"g_ns.{i}"] = g_ns     # noise conv go
            # convT bwd：x=lx_lr [B,ci,Li]，w=up.{i}.w → gx via op47 mode0
            uw = np.asarray(dec.ups_w[i]); k = int(uw.shape[2])
            s = int(cfg.upsample_rates[i]); pad = (k - s) // 2
            # ups convT gx：用 op2 conv1d 表达（convT 反向 x 梯度 =
            # conv1d(go, w, stride, pad)）——与基线 J22 路径**同一 kernel**，
            # 保证 bit-exact（op47 的累加序无法匹配 op2 tiled GEMM 的大
            # stride 形状）。
            # op2 参数：a=x(g_up) b=w(up_w) c=bias(0)；
            #   p0=B p1=C_in(=co) p2=L(=Lo) p3=C_out(=ci) p4=K p5=stride
            #   p6=pad_l p7=pad_r p8=dil p9=out
            gx_up = self.alloc(int(B * ci * Li))
            nodes.append((2, g_up, ws[f"up.{i}.w"], 0, 0,
                          (B, co, Lo, ci, k, s, pad, pad, 1, gx_up, 0)))
            out[f"up.{i}.gx"] = gx_up
            # ups convT gw/gb：基线走 numpy（einsum/sum），小张量；接线层
            # 用 out["g_up.{i}"]（convT 的 go）在 host 计算，保持 bit-exact。
            # 梯度沿 lx_lr（convT 输入）与 lx（leaky 输入）——供接线层查表。
            out[f"g_lx_lr.{i}"] = g_up
            # leaky(0.1) bwd：lx_lr = leaky(lx)；x=lx → g_lx
            g_lx = leaky_bwd(gx_up, fb(f"lx.{i}"), LRELU01, int(B * ci * Li))
            out[f"g_lx.{i}"] = g_lx
            # copy bwd：lx = copy(cur_in) → g_cur 重写为上一层输入梯度。
            # cur_in = xm_{i-1}（i>0）或 x0（i=0）；下一轮 ÷3 消费 g_cur。
            if i > 0:
                g_cur = g_lx
            else:
                nodes.append((3, g_x0, g_lx, 0, 0, (int(B * ci * Li),) + (0,) * 10))
            # noise conv bwd：x=in_har，w=ns.{i}.w → gx 累加进 g_har + gw/gb
            nw = np.asarray(dec.noise_w[i]); k_n = int(nw.shape[2])
            s_n = int(cfg.noise_strides[i]); pad_n = s_n // 2
            gx_ns = c1bwd(fwd_graph.in_har, ws[f"ns.{i}.w"], g_ns,
                          co, har_c, har_L, k_n, s_n, pad_n, 1, f"ns.{i}")
            nodes.append((3, g_har, gx_ns, 0, 0,
                          (int(B * har_c * har_L),) + (0,) * 10))

        # ---- conv_pre + cond bwd（x0 = conv_pre(z) + cond_t）----
        out["g_xm_lr"] = g_xm
        out["g_x0"] = g_x0
        out["g_cond_t"] = g_x0
        # conv_pre bwd：x0 = conv1d(z, pre_w, pre_b)，k7s1p3；grad(z)/grad(pre_w)/
        # grad(pre_b)（go=g_x0）。
        c1bwd(fwd_graph.in_z, ws["pre_w"], g_x0, 512, 192, Tf, 7, 1, 3, 1,
              "pre")
        # cond conv bwd（cond_t=conv1d(g,cond_w,cond_b) [B,512,1]）：
        # g_cond_t = g_x0 是 cond_full [B,512,Tf] 的梯度，先经接线层对 Tf
        # 归约成 [B,512,1] 的 gct，再喂 in_g 槽走 op24/25/26（与基线
        # _be.conv1d_backward 同 kernel，bit-exact）。
        # cond conv 梯度由接线层 host 完成（见 _forward_graph_bwd._cond_bp；
        # 图内归约不便表达）——此处仅暴露 g_cond_t = g_x0。
        out["g_har"] = g_har
        return (nodes, go_buf, out)


    def release_all(self) -> None:
        """释放全部缓存图与槽位（训练末调用；幂等）。"""
        for pair in self._disc_cache.values():
            for dg in pair:
                dg.destroy()
        self._disc_cache.clear()
        for dg in self._dec_cache.values():
            dg.destroy()
        self._dec_cache.clear()
        for eg in self._enc_cache.values():
            eg.destroy()
        self._enc_cache.clear()
        # T6b：释放判别器 bwd 折叠共享 buffer（rvc_graph_destroy 不释放
        # Python 持有的 buffer，需显式 free）。
        for _f in self.bwd_fold:
            self.free(_f)
        self.bwd_fold = []


# 供 _build_p 使用的常量（避免 import vits_train 循环）
DISCRIMINATOR_P_S = 3
DISCRIMINATOR_P_PAD = 2


# ---------------------------------------------------------------------------
# T4-2：AdamW 优化器图化（RVC_TRAIN_GRAPH_OPT=1 启用；默认 numpy 零回归）
# ---------------------------------------------------------------------------
# 每参数 16/17 节点（m/v 槽保留净值，中间计算走 t1/t2 临时槽）：
#   1  op32 mul_const    p *= 1-lr*wd
#   2  op32 mul_const    m *= b1
#   3  op33 madd_const   m += (1-b1)*g        [m 净值]
#   4  op7  copy         t1 = m
#   5  op36 mul_buf_scalar t1 *= mhat_denom   [t1 = mhat 校正]
#   6  op4  mul          g = g*g（g 槽就地平方）
#   7  op32 mul_const    v *= b2
#   8  op33 madd_const   v += (1-b2)*g²       [v 净值]
#   9  op7  copy         t2 = v
#   10 op36 mul_buf_scalar t2 *= vhat_denom   [t2 = vhat 校正]
#   11 op30 sqrt_inplace t2 = sqrt(t2)
#   12 op35 add_const    t2 += eps
#   13 op37 rcp_inplace  t2 = 1/t2
#   14 op32 mul_const    t1 *= lr
#   15 op4  mul          t1 *= t2             [t1 = lr*mhat/(sqrt(vhat)+eps)]
#   16 op34 sub_inplace  p -= t1
# 槽：p_i/m_i/v_i/g_i/t1_i/t2_i（每参数 6 个）+ denom_m/denom_v（1 元素各 1）。
# 每步：上传 denom → 逐参数 set_input(g) → run（同步）→ 下载 p/m/v。
# p 返回调用方同步回 params_dict；m/v 下载回 numpy 镜像（state() 可读）。
_ADAMW_OP_SQRT = 30
_ADAMW_OP_DIV_CONST = 31
_ADAMW_OP_MUL_CONST = 32
_ADAMW_OP_MADD_CONST = 33
_ADAMW_OP_SUB = 34
_ADAMW_OP_ADD_CONST = 35
_ADAMW_OP_MUL_BUF_SCALAR = 36
_ADAMW_OP_RCP = 37
_ADAMW_OP_DIV_BUF_SCALAR = 43   # a /= b[0]（AdamW bit-exact denom 除）
_ADAMW_OP_DIV_INPLACE = 44      # a /= b（AdamW bit-exact 最终除）
_OP_MUL = 4
# 引擎描述符池上限 8192 dispatches（engine.zig L594）：每图最多 ~400 参数
# （400×17=6800 节点 <8192 保险）
_ADAMW_PARAMS_PER_GRAPH = 400


def _f32_bits(s: float) -> int:
    """f32 位模式（与引擎 op6 leaky 的 p1 标量传参一致）。"""
    import struct  # noqa: PLC0415
    return struct.unpack("<i", struct.pack("<f", float(s)))[0]


class AdamWGraph:
    """T4-2：AdamW 单图执行器（m/v/p 常驻 GPU，g/denom 每步上传）。

    ``step`` 后 params_dict 内各参数数组被下载的新值覆写（原地同步，
    np.copyto），与 numpy AdamW 的原地更新语义一致。
    """

    __slots__ = ("gr", "names", "shapes", "slots", "ghs", "m", "v",
                 "lr", "b1", "b2", "eps", "wd", "p_ext")

    def __init__(self, gr, names, shapes, slots, ghs, m, v,
                 lr, b1, b2, eps, wd, p_slots=None):
        self.gr = gr
        self.names = list(names)
        self.shapes = shapes            # {name: shape}（dict 保留）
        self.slots = slots              # {name: (p, m, v, g, t1, t2)}
        self.ghs = list(ghs)            # 分组图（引擎描述符池 8192 上限）
        self.m = m                    # numpy m dict（常驻态镜像，save 用）
        self.v = v
        self.lr = float(lr)
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.eps = float(eps)
        self.wd = float(wd)
        # T4-3：外部 p 槽（wpers 权重槽）——p 更新直接落 GPU 常驻槽，
        # step 免下载（sync_gpu_to_host 在 save 时补下载）。
        self.p_ext = set(p_slots.keys()) if p_slots else set()

    def sync_gpu_to_host(self):
        """T4-3：save 前把 GPU 最新 p/m/v 下载回 numpy 镜像/params。"""
        gr = self.gr
        import numpy as np  # noqa: PLC0415
        for name in self.names:
            p_buf, m_buf, v_buf, _g, _t1, _t2 = self.slots[name]
            if name in self.p_ext:
                np.copyto(self.m[name], gr.ctx.download(m_buf,
                                                        self.m[name].shape))
                np.copyto(self.v[name], gr.ctx.download(v_buf,
                                                        self.v[name].shape))
            else:
                # 内部 p 槽：p 下载回 m/v 镜像所属的 params（调用方持有）
                out = gr.ctx.download(p_buf, self.shapes[name])
                # 无法直接拿 params——由调用方在 step 内 np.copyto；此处
                # 仅下载 m/v（与 T4-2 走法一致由 step 处理 p）
                np.copyto(self.m[name], gr.ctx.download(m_buf,
                                                        self.m[name].shape))
                np.copyto(self.v[name], gr.ctx.download(v_buf,
                                                        self.v[name].shape))

    def step(self, grads_dict, t) -> dict:
        """执行一步；返回 {name: 更新后 p ndarray}（调用方 np.copyto 回
        params_dict；外部 p 槽参数不在返回中——GPU 已最新）。
        m/v 同步下载回 numpy 镜像（state() 可读）。"""
        gr = self.gr
        import numpy as np  # noqa: PLC0415
        # 1) denom 标量槽（1 元素）上传——图内 t1 *= denom（mul_buf_scalar）
        #    numpy 侧 mhat = m/mhat_denom（除）→ 上传倒数 1/mhat_denom
        mdn = float(1.0 / (1.0 - self.b1 ** t))
        vdn = float(1.0 / (1.0 - self.b2 ** t))
        gr.set_input(np.array([mdn], dtype=np.float32), self.slots["_denom_m"][0])
        gr.set_input(np.array([vdn], dtype=np.float32), self.slots["_denom_v"][0])
        # 2) 逐参数 g 上传（g 缺失的参数以同形零填充，保证图节点输入非空）
        for name in self.names:
            g = grads_dict.get(name)
            if g is None:
                g = np.zeros(int(np.prod(self.shapes[name])),
                             dtype=np.float32)
            else:
                g = np.ascontiguousarray(g, dtype=np.float32)
            gr.set_input(g, self.slots[name][3])
        # 3) run 各分组图（同步提交，下载前已 fence）
        for gh in self.ghs:
            gr.run(gh)
        # 4) 下载 p/m/v（p 返回调用方同步回 params_dict）
        out_p = {}
        for name in self.names:
            p_buf, m_buf, v_buf, _g, _t1, _t2 = self.slots[name]
            if name not in self.p_ext:  # 外部槽 GPU 已最新，免下载
                out_p[name] = gr.ctx.download(p_buf, self.shapes[name])
            np.copyto(self.m[name], gr.ctx.download(m_buf,
                                                    self.m[name].shape))
            np.copyto(self.v[name], gr.ctx.download(v_buf,
                                                    self.v[name].shape))
        return out_p

    def sync_mv_to_host(self, m_dict, v_dict) -> None:
        """把 GPU 侧 m/v 下载同步回外部 dict（AdamW.state 用）。"""
        gr = self.gr
        for name in self.names:
            _p, _m, _v, _g, _t1, _t2 = self.slots[name]
            np.copyto(m_dict[name], gr.ctx.download(_m, m_dict[name].shape))
            np.copyto(v_dict[name], gr.ctx.download(_v, v_dict[name].shape))


def build_adamw_graph(gr, params_dict, m_dict, v_dict,
                      lr, b1, b2, eps, wd, p_slots=None):
    """构建 AdamW 单图（T4-2）。params/m/v：{name: ndarray} 同键同形。

    p_slots（可选，T4-3）：{name: gpu_buf_id}——p 更新目标用外部常驻槽
    （如 wpers 权重槽：fwd 复用 GPU p，免下载/重传）。外部槽 p 不 alloc
    不上传；m/v 每参数槽仍由本图分配（下载镜像经 sync_gpu_to_host）。
    返回 AdamWGraph。p/m/v/g/t1/t2 每参数槽 + denom 2 槽。
    """
    import numpy as np  # noqa: PLC0415
    names = list(params_dict.keys())
    shapes = {n: tuple(np.asarray(v).shape) for n, v in params_dict.items()}
    slots = {}
    nodes = []
    ghs = []
    p_slots = p_slots or {}
    # denom 2 槽（1 元素，每步上传 mhat_denom/vhat_denom）
    denom_m = gr.alloc(1)
    denom_v = gr.alloc(1)
    slots["_denom_m"] = (denom_m,)
    slots["_denom_v"] = (denom_v,)
    wd_fac = float(1.0 - lr * wd) if wd else 1.0
    for name in names:
        n = int(np.prod(shapes[name]))
        p_ext = p_slots.get(name)
        p_buf = p_ext if p_ext is not None else gr.alloc(n)
        m_buf = gr.alloc(n)
        v_buf = gr.alloc(n)
        g_buf = gr.alloc(n)
        # 初始上传 m/v/p（外部 p 槽已由 wpers 持有，仅传 m/v；p 图内就地更新）
        if p_ext is None:
            gr.set_input(np.ascontiguousarray(params_dict[name], dtype=np.float32), p_buf)
        gr.set_input(np.ascontiguousarray(m_dict[name], dtype=np.float32), m_buf)
        gr.set_input(np.ascontiguousarray(v_dict[name], dtype=np.float32), v_buf)
        t1 = gr.alloc(n)
        t2 = gr.alloc(n)
        slots[name] = (p_buf, m_buf, v_buf, g_buf, t1, t2)
        # -- 15/16 节点：m/v 槽保留 AdamW 净值；中间计算走 t1/t2 --
        # 1  p *= 1-lr*wd
        if wd:
            nodes.append((_ADAMW_OP_MUL_CONST, p_buf, 0, 0, p_buf,
                          (n, _f32_bits(wd_fac), 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 2  m *= b1
        nodes.append((_ADAMW_OP_MUL_CONST, m_buf, 0, 0, m_buf,
                      (n, _f32_bits(b1), 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 3  m += (1-b1)*g（m 净值 = b1*m+(1-b1)*g）
        nodes.append((_ADAMW_OP_MADD_CONST, m_buf, g_buf, 0, m_buf,
                      (n, _f32_bits(1.0 - b1), 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 4  t1 = m（copy；t1 = mhat 未校正）
        nodes.append((7, t1, m_buf, 0, t1,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 5  t1 *= mhat_denom（t1 = mhat 校正）
        nodes.append((_ADAMW_OP_MUL_BUF_SCALAR, t1, denom_m, 0, t1,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 6  g = g*g（g 槽就地平方）
        nodes.append((_OP_MUL, g_buf, g_buf, 0, g_buf,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 7  v *= b2
        nodes.append((_ADAMW_OP_MUL_CONST, v_buf, 0, 0, v_buf,
                      (n, _f32_bits(b2), 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 8  v += (1-b2)*g²（v 净值 = b2*v+(1-b2)*g²）
        nodes.append((_ADAMW_OP_MADD_CONST, v_buf, g_buf, 0, v_buf,
                      (n, _f32_bits(1.0 - b2), 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 9  t2 = v（copy；t2 = vhat 未校正）
        nodes.append((7, t2, v_buf, 0, t2,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 10 t2 *= vhat_denom（t2 = vhat 校正）
        nodes.append((_ADAMW_OP_MUL_BUF_SCALAR, t2, denom_v, 0, t2,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 11 t2 = sqrt(t2)（sqrt(vhat)——numpy 侧 np.sqrt(vhat)）
        nodes.append((_ADAMW_OP_SQRT, t2, 0, 0, t2,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 12 t2 += eps（t2 = sqrt(vhat)+eps）
        nodes.append((_ADAMW_OP_ADD_CONST, t2, 0, 0, t2,
                      (n, _f32_bits(eps), 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 13 t2 = 1/t2（rcp）
        nodes.append((_ADAMW_OP_RCP, t2, 0, 0, t2,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 14 t1 *= lr
        nodes.append((_ADAMW_OP_MUL_CONST, t1, 0, 0, t1,
                      (n, _f32_bits(lr), 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 15 t1 *= t2（t1 = lr*mhat/(sqrt(vhat)+eps)）
        nodes.append((_OP_MUL, t1, t2, 0, t1,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 16 p -= t1
        nodes.append((_ADAMW_OP_SUB, p_buf, t1, 0, p_buf,
                      (n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        # 引擎描述符池上限 8192 dispatches：每 400 参数（~6800 节点）flush 一图
        if len(nodes) >= _ADAMW_PARAMS_PER_GRAPH * 18:
            ghs.append(gr.build(nodes))
            nodes = []
    if nodes:
        ghs.append(gr.build(nodes))
    return AdamWGraph(gr, names, shapes, slots, ghs, m_dict, v_dict,
                      lr, b1, b2, eps, wd, p_slots=p_slots)