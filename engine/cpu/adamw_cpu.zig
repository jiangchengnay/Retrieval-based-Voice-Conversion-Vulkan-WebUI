// AdamW 批量融合内核（CPU，SIMD）。
//
// 目的：把 `runtime/train/train.py:_adam_update_numpy` 的 15 个 numpy pass
// （约 138 B/元素）压成 1 个 pass（约 24 B/元素），并保持**逐位一致**。
//
// 逐位一致的依据（每条都与 numpy 的 ufunc 语义逐项对齐）：
//   * numpy 对 f32 数组 + python 标量（NEP50 弱标量）→ 先把标量降 f32，用 f32 循环；
//   * `p *= 1-lr*wd` 对 **f16** 数组时标量先降 f16（实测：用 f16(c) 才与其结果全等）；
//   * f16 ufunc 内部以 f32 计算、**单次** round-to-nearest-even 写回 f16；
//   * f32 除法 / sqrt 都是 IEEE 正确舍入，与 LLVM 标量/向量指令一致。
// 因此内核里所有中间值都用 f32，p 只在读入/写出时与 f16 互转。
//
// 运算顺序严格复刻 numpy 版：
//   p*=c; m=m*b1+(1-b1)*g; v=v*b2+((1-b2)*g)*g;
//   t1=m/mdn; t2=sqrt(v/vdn)+eps; t1=t1*lr/t2; p=p-t1
// 每个 `*` `+` `/` `sqrt` 都是独立的 f32 舍入点，不做任何代数化简。
//
// 用法（Python 侧见 runtime/train/adamw_native.py）：
//   zig build-lib engine/cpu/adamw_cpu.zig -dynamic -O ReleaseFast \
//       -femit-bin=engine/cpu/zig-out/bin/adamw_cpu.dll
// 缺 DLL 时 Python 自动回退 numpy 实现（结果一致，只是慢）。

const std = @import("std");

pub const Desc = extern struct {
    /// p 的裸指针：is_f16 时按 u16（f16 位）解释，否则 f32。
    p: [*]u8,
    g: [*]const f32,
    m: [*]f32,
    v: [*]f32,
    n: u64,
    /// bit0 = p 是 f16
    flags: u64,
};

const Ctx = struct {
    lr: f32,
    b1: f32,
    b2: f32,
    mdn: f32,
    vdn: f32,
    eps: f32,
    om1: f32,
    om2: f32,
    c32: f32,
    c16: f16,
    wd: bool,
};

const W = 8;
const V = @Vector(W, f32);

inline fn splat(x: f32) V {
    return @splat(x);
}

fn runF32(d: Desc, c: Ctx) void {
    const p: [*]align(1) f32 = @ptrCast(d.p);
    const g = d.g;
    const m = d.m;
    const v = d.v;
    const n: usize = @intCast(d.n);
    var i: usize = 0;
    while (i + W <= n) : (i += W) {
        var pv: V = p[i..][0..W].*;
        const gv: V = g[i..][0..W].*;
        var mv: V = m[i..][0..W].*;
        var vv: V = v[i..][0..W].*;
        if (c.wd) pv = pv * splat(c.c32);
        mv = mv * splat(c.b1);
        var t1: V = gv * splat(c.om1);
        mv = mv + t1;
        vv = vv * splat(c.b2);
        t1 = gv * splat(c.om2);
        t1 = t1 * gv;
        vv = vv + t1;
        t1 = mv / splat(c.mdn);
        var t2: V = @sqrt(vv / splat(c.vdn));
        t2 = t2 + splat(c.eps);
        t1 = t1 * splat(c.lr);
        t1 = t1 / t2;
        pv = pv - t1;
        p[i..][0..W].* = pv;
        m[i..][0..W].* = mv;
        v[i..][0..W].* = vv;
    }
    while (i < n) : (i += 1) {
        var pv: f32 = p[i];
        const gv: f32 = g[i];
        var mv: f32 = m[i];
        var vv: f32 = v[i];
        if (c.wd) pv = pv * c.c32;
        mv = mv * c.b1;
        var t1: f32 = gv * c.om1;
        mv = mv + t1;
        vv = vv * c.b2;
        t1 = gv * c.om2;
        t1 = t1 * gv;
        vv = vv + t1;
        t1 = mv / c.mdn;
        var t2: f32 = @sqrt(vv / c.vdn);
        t2 = t2 + c.eps;
        t1 = t1 * c.lr;
        t1 = t1 / t2;
        pv = pv - t1;
        p[i] = pv;
        m[i] = mv;
        v[i] = vv;
    }
}

fn runF16(d: Desc, c: Ctx) void {
    const p: [*]align(1) u16 = @ptrCast(d.p);
    const g = d.g;
    const m = d.m;
    const v = d.v;
    const n: usize = @intCast(d.n);
    const H = @Vector(W, f16);
    const U = @Vector(W, u16);
    const c16f: f32 = @floatCast(c.c16);
    var i: usize = 0;
    while (i + W <= n) : (i += W) {
        const hb: U = p[i..][0..W].*;
        const hv: H = @bitCast(hb);
        var pv: V = @floatCast(hv);
        const gv: V = g[i..][0..W].*;
        var mv: V = m[i..][0..W].*;
        var vv: V = v[i..][0..W].*;
        if (c.wd) pv = pv * splat(c16f);
        mv = mv * splat(c.b1);
        var t1: V = gv * splat(c.om1);
        mv = mv + t1;
        vv = vv * splat(c.b2);
        t1 = gv * splat(c.om2);
        t1 = t1 * gv;
        vv = vv + t1;
        t1 = mv / splat(c.mdn);
        var t2: V = @sqrt(vv / splat(c.vdn));
        t2 = t2 + splat(c.eps);
        t1 = t1 * splat(c.lr);
        t1 = t1 / t2;
        pv = pv - t1;
        const ho: H = @floatCast(pv);
        p[i..][0..W].* = @as(U, @bitCast(ho));
        m[i..][0..W].* = mv;
        v[i..][0..W].* = vv;
    }
    while (i < n) : (i += 1) {
        const bits = p[i];
        var pv: f32 = @floatCast(@as(f16, @bitCast(bits)));
        const gv: f32 = g[i];
        var mv: f32 = m[i];
        var vv: f32 = v[i];
        if (c.wd) pv = pv * @as(f32, @floatCast(c.c16));
        mv = mv * c.b1;
        var t1: f32 = gv * c.om1;
        mv = mv + t1;
        vv = vv * c.b2;
        t1 = gv * c.om2;
        t1 = t1 * gv;
        vv = vv + t1;
        t1 = mv / c.mdn;
        var t2: f32 = @sqrt(vv / c.vdn);
        t2 = t2 + c.eps;
        t1 = t1 * c.lr;
        t1 = t1 / t2;
        pv = pv - t1;
        const h: f16 = @floatCast(pv);
        p[i] = @as(u16, @bitCast(h));
        m[i] = mv;
        v[i] = vv;
    }
}

/// 批量更新。`c16bits` 是 float16 的位模式（避免 f16 走 C ABI）。
export fn rvc_adamw_batch(
    descs: [*]const Desc,
    count: usize,
    lr: f32,
    b1: f32,
    b2: f32,
    mdn: f32,
    vdn: f32,
    eps: f32,
    om1: f32,
    om2: f32,
    c32: f32,
    c16bits: u16,
    wd_on: u32,
) void {
    const c = Ctx{
        .lr = lr,
        .b1 = b1,
        .b2 = b2,
        .mdn = mdn,
        .vdn = vdn,
        .eps = eps,
        .om1 = om1,
        .om2 = om2,
        .c32 = c32,
        .c16 = @bitCast(c16bits),
        .wd = wd_on != 0,
    };
    var k: usize = 0;
    while (k < count) : (k += 1) {
        const d = descs[k];
        if ((d.flags & 1) != 0) {
            runF16(d, c);
        } else {
            runF32(d, c);
        }
    }
}

/// 版本号，Python 侧做加载自检（避免误加载旧 DLL）。
export fn rvc_adamw_abi_version() u32 {
    return 1;
}
