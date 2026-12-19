//! Headless Vulkan compute context (rvc_core).
//!
//! Clipped from valkyr-engine's src/gpu/vk.zig: instance, physical
//! device pick (prefer discrete), logical device with one compute-
//! capable queue, and a command pool. No surface, no swapchain.
//! Validation layers are enabled in Debug / ReleaseSafe builds when
//! the KHRONOS layer is actually installed; off in ReleaseFast.

const std = @import("std");
const builtin = @import("builtin");

pub const c = @cImport({
    @cInclude("vulkan/vulkan.h");
});

pub fn check(result: c.VkResult) !void {
    if (result == c.VK_SUCCESS) return;
    std.debug.print("Vulkan call failed: VkResult={d}\n", .{result});
    return error.VkFailed;
}

/// True iff `name` appears in vkEnumerateInstanceLayerProperties —
/// only enable a layer when the SDK package actually provides it,
/// otherwise vkCreateInstance fails with VK_ERROR_LAYER_NOT_PRESENT.
fn hasInstanceLayer(name: []const u8) bool {
    var count: u32 = 0;
    if (c.vkEnumerateInstanceLayerProperties(&count, null) != c.VK_SUCCESS) return false;
    if (count == 0) return false;
    var props: [32]c.VkLayerProperties = undefined;
    var got: u32 = @min(count, @as(u32, props.len));
    if (c.vkEnumerateInstanceLayerProperties(&got, &props) != c.VK_SUCCESS) return false;
    for (props[0..got]) |lp| {
        const layer_name = std.mem.sliceTo(@as([*:0]const u8, @ptrCast(&lp.layerName)), 0);
        if (std.mem.eql(u8, layer_name, name)) return true;
    }
    return false;
}

fn makeApiVersion(variant: u32, major: u32, minor: u32, patch: u32) u32 {
    return (variant << 29) | (major << 22) | (minor << 12) | patch;
}

const enable_validation = switch (builtin.mode) {
    .Debug, .ReleaseSafe => true,
    .ReleaseFast, .ReleaseSmall => false,
};

/// 常驻 staging buffer 描述（D1a-2：上传/下载各一个可增长 host-visible
/// staging，免每次传输 create/free 的驱动开销）。
pub const Staging = struct {
    handle: c.VkBuffer = null,
    memory: c.VkDeviceMemory = null,
    bytes: usize = 0,
};

pub const Context = struct {
    instance: c.VkInstance,
    physical_device: c.VkPhysicalDevice,
    device: c.VkDevice,
    queue_family: u32,
    queue: c.VkQueue,
    cmd_pool: c.VkCommandPool,
    props: c.VkPhysicalDeviceProperties,
    max_workgroup_count: [3]u32,
    max_workgroup_invocations: u32,
    max_shared_memory_size: u32,
    /// 物理设备内存属性（静态，设备创建后不变）。用于分配前检查
    /// maxMemoryAllocationSize，并把 OOM 分类为「超单次上限」还是
    /// 「总量/碎片不足」。
    memory_props: c.VkPhysicalDeviceMemoryProperties,
    /// 单次分配上限（VkPhysicalDeviceMaintenance3Properties，device 级）。
    max_memory_allocation_size: u64 = 0,

    // D1a-2（性能攻坚）：一次传输（upload/download/fill）的**常驻**资源池。
    // 原实现每次传输都 vkCreateBuffer+vkAllocateMemory（上传/下载/分配每
    // 次 ~3-10ms 驱动开销）+ vkAllocateCommandBuffers/vkFreeCommandBuffers
    // + vkQueueWaitIdle（全队列等待）。改为：上传/下载各一个可增长的
    // staging buffer、一个常驻 one-shot 命令缓冲 + fence——仅在增长时
    // 重建，等待改为只等本次提交的 fence（本提交之后无其他提交，与
    // waitIdle 等价但省去整队列查询）。所有调用都在 Engine.mutex 内
    // 串行化，无需额外互斥。
    one_shot_cmd: c.VkCommandBuffer = null,
    one_shot_fence: c.VkFence = null,
    staging_up: Staging = .{}, // HOST_VISIBLE|HOST_COHERENT, TRANSFER_SRC
    staging_dn: Staging = .{}, // HOST_VISIBLE|HOST_CACHED,   TRANSFER_DST

    pub fn init(allocator: std.mem.Allocator) !Context {
        _ = allocator; // reserved — extension/layer enumeration may need it

        const verbose = std.process.hasEnvVarConstant("RVC_VK_VERBOSE");

        // ── Instance ────────────────────────────────────────────────
        var app_info = std.mem.zeroes(c.VkApplicationInfo);
        app_info.sType = c.VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app_info.pApplicationName = "rvc_core";
        app_info.applicationVersion = makeApiVersion(0, 0, 1, 0);
        app_info.pEngineName = "rvc_core";
        app_info.engineVersion = makeApiVersion(0, 0, 1, 0);
        app_info.apiVersion = makeApiVersion(0, 1, 3, 0);

        const validation_layers = [_][*:0]const u8{"VK_LAYER_KHRONOS_validation"};
        const want_validation = enable_validation and hasInstanceLayer("VK_LAYER_KHRONOS_validation");

        var ici = std.mem.zeroes(c.VkInstanceCreateInfo);
        ici.sType = c.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app_info;
        if (want_validation) {
            ici.enabledLayerCount = validation_layers.len;
            ici.ppEnabledLayerNames = @ptrCast(&validation_layers);
        } else if (enable_validation) {
            std.debug.print(
                "note: VK_LAYER_KHRONOS_validation not installed; running without validation.\n",
                .{},
            );
        }

        var instance: c.VkInstance = null;
        try check(c.vkCreateInstance(&ici, null, &instance));
        errdefer c.vkDestroyInstance(instance, null);

        // ── Physical device pick ────────────────────────────────────
        var dev_count: u32 = 0;
        try check(c.vkEnumeratePhysicalDevices(instance, &dev_count, null));
        if (dev_count == 0) return error.NoVulkanDevice;
        var devs: [16]c.VkPhysicalDevice = undefined;
        const cap = @min(dev_count, devs.len);
        dev_count = cap;
        try check(c.vkEnumeratePhysicalDevices(instance, &dev_count, &devs));

        // Rank by type: discrete > integrated > virtual > cpu. Windows
        // often enumerates a software adapter ahead of the real GPU.
        const rank = struct {
            fn score(t: c.VkPhysicalDeviceType) u32 {
                return switch (t) {
                    c.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 4,
                    c.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 3,
                    c.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 2,
                    c.VK_PHYSICAL_DEVICE_TYPE_CPU => 1,
                    else => 0,
                };
            }
        };
        var picked: c.VkPhysicalDevice = devs[0];
        var picked_props: c.VkPhysicalDeviceProperties = undefined;
        c.vkGetPhysicalDeviceProperties(picked, &picked_props);
        var best_score: u32 = rank.score(picked_props.deviceType);
        if (verbose) std.debug.print("vk: enumerated {d} physical device(s):\n", .{dev_count});
        for (devs[0..dev_count]) |pd| {
            var p: c.VkPhysicalDeviceProperties = undefined;
            c.vkGetPhysicalDeviceProperties(pd, &p);
            if (verbose) {
                const name_slice = std.mem.sliceTo(&p.deviceName, 0);
                std.debug.print("vk:   - [{s}] {s} (api {d}.{d}.{d})\n", .{
                    switch (p.deviceType) {
                        c.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => "discrete",
                        c.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => "integrated",
                        c.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => "virtual",
                        c.VK_PHYSICAL_DEVICE_TYPE_CPU => "cpu",
                        else => "other",
                    },
                    name_slice,
                    c.VK_VERSION_MAJOR(p.apiVersion),
                    c.VK_VERSION_MINOR(p.apiVersion),
                    c.VK_VERSION_PATCH(p.apiVersion),
                });
            }
            const s = rank.score(p.deviceType);
            if (s > best_score) {
                picked = pd;
                picked_props = p;
                best_score = s;
            }
        }
        if (verbose) {
            const picked_name = std.mem.sliceTo(&picked_props.deviceName, 0);
            std.debug.print("vk: picked {s}\n", .{picked_name});
        }

        // ── Queue family pick ───────────────────────────────────────
        // Prefer a compute-only family (async compute), else any
        // compute-capable family.
        var qf_count: u32 = 0;
        c.vkGetPhysicalDeviceQueueFamilyProperties(picked, &qf_count, null);
        var qfs: [16]c.VkQueueFamilyProperties = undefined;
        const qf_cap = @min(qf_count, qfs.len);
        qf_count = qf_cap;
        c.vkGetPhysicalDeviceQueueFamilyProperties(picked, &qf_count, &qfs);

        var queue_family: ?u32 = null;
        for (qfs[0..qf_count], 0..) |qf, i| {
            const has_compute = (qf.queueFlags & c.VK_QUEUE_COMPUTE_BIT) != 0;
            const has_graphics = (qf.queueFlags & c.VK_QUEUE_GRAPHICS_BIT) != 0;
            if (has_compute and !has_graphics) {
                queue_family = @intCast(i);
                break;
            }
        }
        if (queue_family == null) {
            for (qfs[0..qf_count], 0..) |qf, i| {
                if ((qf.queueFlags & c.VK_QUEUE_COMPUTE_BIT) != 0) {
                    queue_family = @intCast(i);
                    break;
                }
            }
        }
        const qf_index = queue_family orelse return error.NoComputeQueue;

        // ── Logical device + queue ──────────────────────────────────
        const queue_priority: f32 = 1.0;
        var dqci = std.mem.zeroes(c.VkDeviceQueueCreateInfo);
        dqci.sType = c.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.queueFamilyIndex = qf_index;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &queue_priority;

        var dci = std.mem.zeroes(c.VkDeviceCreateInfo);
        dci.sType = c.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;

        var device: c.VkDevice = null;
        try check(c.vkCreateDevice(picked, &dci, null, &device));
        errdefer c.vkDestroyDevice(device, null);

        var queue: c.VkQueue = null;
        c.vkGetDeviceQueue(device, qf_index, 0, &queue);

        // ── Command pool ────────────────────────────────────────────
        // RESET_COMMAND_BUFFER_BIT lets the recorder recycle its single
        // command buffer between dispatches.
        var cpci = std.mem.zeroes(c.VkCommandPoolCreateInfo);
        cpci.sType = c.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = c.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qf_index;

        var cmd_pool: c.VkCommandPool = null;
        try check(c.vkCreateCommandPool(device, &cpci, null, &cmd_pool));

        var memory_props: c.VkPhysicalDeviceMemoryProperties = undefined;
        c.vkGetPhysicalDeviceMemoryProperties(picked, &memory_props);
        var maint3 = std.mem.zeroes(c.VkPhysicalDeviceMaintenance3Properties);
        maint3.sType = c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        var props2 = std.mem.zeroes(c.VkPhysicalDeviceProperties2);
        props2.sType = c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &maint3;
        c.vkGetPhysicalDeviceProperties2(picked, &props2);

        // Device limits（用于 grid clamp / 跨设备安全分段）。
        const limits = picked_props.limits;
        // env override: RVC_MAX_GRID_COUNT<=0 表示不覆盖（走设备 limits）。
        var max_counts = [3]u32{
            limits.maxComputeWorkGroupCount[0],
            limits.maxComputeWorkGroupCount[1],
            limits.maxComputeWorkGroupCount[2],
        };
        if (std.process.getEnvVarOwned(std.heap.page_allocator, "RVC_MAX_GRID_COUNT")) |v| {
            defer std.heap.page_allocator.free(v);
            if (std.fmt.parseInt(u32, v, 10)) |ov| {
                if (ov > 0) {
                    max_counts = .{ ov, ov, ov };
                }
            } else |_| {}
        } else |_| {}

        return .{
            .instance = instance,
            .physical_device = picked,
            .device = device,
            .queue_family = qf_index,
            .queue = queue,
            .cmd_pool = cmd_pool,
            .props = picked_props,
            .max_workgroup_count = max_counts,
            .max_workgroup_invocations = limits.maxComputeWorkGroupInvocations,
            .max_shared_memory_size = limits.maxComputeSharedMemorySize,
            .memory_props = memory_props,
            .max_memory_allocation_size = maint3.maxMemoryAllocationSize,
        };
    }

    pub fn deinit(self: *Context) void {
        if (self.one_shot_cmd != null) {
            c.vkFreeCommandBuffers(self.device, self.cmd_pool, 1, &self.one_shot_cmd);
        }
        if (self.one_shot_fence != null) {
            c.vkDestroyFence(self.device, self.one_shot_fence, null);
        }
        for ([2]*Staging{ &self.staging_up, &self.staging_dn }) |st| {
            if (st.handle != null) c.vkDestroyBuffer(self.device, st.handle, null);
            if (st.memory != null) c.vkFreeMemory(self.device, st.memory, null);
        }
        c.vkDestroyCommandPool(self.device, self.cmd_pool, null);
        c.vkDestroyDevice(self.device, null);
        c.vkDestroyInstance(self.instance, null);
    }

    /// Human-readable device name (null-terminated, owned by Vulkan
    /// driver — do not free).
    pub fn deviceName(self: *const Context) [*:0]const u8 {
        return @ptrCast(&self.props.deviceName);
    }

    pub fn maxWorkgroupCountX(self: *const Context) u32 { return self.max_workgroup_count[0]; }
    pub fn maxWorkgroupCountY(self: *const Context) u32 { return self.max_workgroup_count[1]; }
    pub fn maxWorkgroupCountZ(self: *const Context) u32 { return self.max_workgroup_count[2]; }
    pub fn maxWorkgroupCountMin(self: *const Context) u32 {
        return @min(self.max_workgroup_count[0], @min(self.max_workgroup_count[1], self.max_workgroup_count[2]));
    }
    pub fn maxWorkgroupInvocations(self: *const Context) u32 { return self.max_workgroup_invocations; }
    pub fn maxSharedMemorySize(self: *const Context) u32 { return self.max_shared_memory_size; }
};

/// 分配前检查单次大小是否超过物理设备的 maxMemoryAllocationSize。
/// 这个字段是静态的（设备创建后不变），超过它 vkAllocateMemory 必然
/// 返回 VK_ERROR_OUT_OF_DEVICE_MEMORY，与「总量/碎片不足」无法区分。
/// 提前检查可以把两种情况在日志里分开。
pub fn checkAllocSize(ctx: *const Context, size: u64, type_index: u32) !void {
    if (type_index >= ctx.memory_props.memoryTypeCount) return error.BadMemoryType;
    const ti: usize = @intCast(type_index);
    const mt = ctx.memory_props.memoryTypes[ti];
    const max = ctx.max_memory_allocation_size;
    if (max != 0 and size > max) {
        const hi: usize = @intCast(mt.heapIndex);
        const heap = ctx.memory_props.memoryHeaps[hi];
        std.debug.print(
            "[mem] alloc {d} B > maxMemoryAllocationSize {d} B (heap {d} B, type {d})\n",
            .{ size, max, heap.size, type_index },
        );
        return error.AllocTooLarge;
    }
}
