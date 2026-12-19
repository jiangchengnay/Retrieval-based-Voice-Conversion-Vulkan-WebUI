// CPU 侧原生内核的独立构建（与 ../build.zig 的 Vulkan 引擎无关）。
//
//     cd engine/cpu && zig build            # 产物 zig-out/bin/adamw_cpu.dll
//
// 默认 ReleaseFast：内核只做 IEEE f32 运算，不含任何 fast-math（zig 不默认开），
// 逐位一致性由 `python -m runtime.train.adamw_native` 自检 + bench loss 比对把关。

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    // 必须写死 ReleaseFast：`standardOptimizeOption` 的
    // `preferred_optimize_mode` 只在显式 `--release` 时生效，不带参数时
    // 默认是 **Debug**。2026-11-11 实测踩坑：`zig build` 产出 953KB 的
    // Debug DLL，内核 501ms/步；ReleaseFast 版 6.6KB、195.8ms/步（2.5×）。
    // 这是性能内核，Debug 构建没有任何用途。
    const optimize: std.builtin.OptimizeMode = .ReleaseFast;
    const lib = b.addSharedLibrary(.{
        .name = "adamw_cpu",
        .root_source_file = b.path("adamw_cpu.zig"),
        .target = target,
        .optimize = optimize,
    });
    // Python 侧（runtime/train/adamw_native.py:_candidates）只读
    // zig-out/bin/adamw_cpu.dll。默认 installArtifact 装到 zig-out/lib，
    // 2026-11-11 实测踩过这个坑：改了源码跑 zig build，Python 仍加载旧的
    // 未优化 DLL（953KB → 内核 501ms/步 vs 正确构建 195.8ms/步）。
    const install_bin = b.addInstallArtifact(lib, .{
        .dest_dir = .{ .override = .{ .custom = "bin" } },
    });
    b.getInstallStep().dependOn(&install_bin.step);
}