# 17 grid-limits 跨设备参数化设计

> 状态：**已实现并验证**（2026-12-04 设计，2026-12-12 从归档恢复）
> 关联：[20-事故记录](20-事故记录与损失清单.md) §3.1（补丁取回过程）

---

## 1. 问题定义

### 1.1 症状
- 在 Vulkan min-spec 设备上跑长音频推理/训练时，出现 `VkResult=-2`（VK_ERROR_DEVICE_LOST / 越界）
- 部分算子（conv_t1d / embed / conv2d）触发无谓分段，性能受损

### 1.2 根因

Vulkan 规范只保证 `maxComputeWorkGroupCount` 最小 **65535**，但代码里硬编码了 `0xFFFF_FFFF`（= 2^32-1）：

| 文件 | 原内容 | 问题 |
|---|---|---|
| `engine/src/engine.zig` | `const MAX_GRID_COUNT: u32 = 0xFFFF_FFFF;` | 三处 `rows > MAX_GRID_COUNT` 守卫永不触发，等于没有保护 |
| `runtime/vulkan_ops.py` | `_GRID_POINTS_MAX = 1 << 31` | 假设每设备都能跑到 2^31 点，min-spec 设备上会越界 |

**实测本机（Pro VII）真实值：`gx=4294967295, gy=65535, gz=65535`** —— X 轴确实很大，但 **Y/Z 只有 65535**。任何按 X 轴外推的假设都是错的。

## 2. 设计目标

| # | 目标 |
|---|---|
| G1 | 引擎在初始化时查询 `VkPhysicalDeviceLimits`，不再依赖硬编码 |
| G2 | 守卫按设备真实值判定，min-spec 设备不越界 |
| G3 | 保留 `RVC_MAX_GRID_COUNT` 环境变量用于调试/压测 |
| G4 | Python 侧分段阈值从设备值推导，旧 DLL 无导出时安全回退 |
| G5 | 不改变算子语义/数值结果 |

## 3. 实现（五处改动）

### 3.1 `engine/src/vk.zig`

- `Context` 新增三个字段：
  ```zig
  max_workgroup_count: [3]u32,
  max_workgroup_invocations: u32,
  max_shared_memory_size: u32,
  ```
- `init()` 中从 `picked_props.limits` 读取，并支持 `RVC_MAX_GRID_COUNT`（`>0` 时三维统一覆盖）
- 新增 6 个 getter：`maxWorkgroupCountX/Y/Z`、`maxWorkgroupCountMin`（三维 min，保守值）、`maxWorkgroupInvocations`、`maxSharedMemorySize`

### 3.2 `engine/src/engine.zig`

- 删除 `const MAX_GRID_COUNT: u32 = 0xFFFF_FFFF;`
- 三处守卫（layernorm / softmax / rmsnorm）改为：
  ```zig
  if (rows > self.maxGridCount()) return error.DimensionsTooLarge;
  ```
- `Engine` 新增同名 getter 转发到 `ctx`

### 3.3 `engine/src/ffi.zig`

```zig
pub export fn rvc_device_limits(
    h: i64,
    out_max_grid_x: ?*i64, out_max_grid_y: ?*i64, out_max_grid_z: ?*i64,
    out_max_invocations: ?*i64, out_max_shared_mem: ?*i64,
) i32
```
任意 `out_*` 传 null 则忽略；返回 `0`=ok，`-1`=无效句柄。

### 3.4 `runtime/vulkan_ops.py`

```python
_GRID_WORKGROUP_SIZE = 256
_GRID_POINTS_MAX_FALLBACK = 1 << 31
_GRID_POINTS_MAX = _GRID_POINTS_MAX_FALLBACK
_GRID_MAX_WORKGROUP_COUNT = (1 << 31) // _GRID_WORKGROUP_SIZE
_GRID_LIMITS_READY = False
```
`_refresh_grid_limits(handle)` 从 DLL 查询并刷新（失败保留 fallback，幂等）：
```python
max_count = int(min(gx.value, gy.value, gz.value))   # 三维 min
safe_count = max(1, int(max_count * 0.95))            # 安全系数 0.95
_GRID_MAX_WORKGROUP_COUNT = safe_count
_GRID_POINTS_MAX = safe_count * _GRID_WORKGROUP_SIZE
```
conv2d 分段阈值代码中仍为 `_GRID_POINTS_MAX // 8`（见 `runtime/vulkan_ops.py:1544` 等）。归档 patch 1318 曾计划改为 `_GRID_MAX_WORKGROUP_COUNT * 8`（8 = tile2 最小保守），但**该改动未落地**——实际代码未包含它。
调用点：`VulkanContext.__init__` 中 `self._handle = _vulkan.engine_create()` 之后立即 `_refresh_grid_limits(self._handle)`。

### 3.5 `runtime/_vulkan.py`

```python
if hasattr(dll, "rvc_device_limits"):
    dll.rvc_device_limits.restype = I32
    dll.rvc_device_limits.argtypes = [I64] + [ctypes.POINTER(I64)] * 5
```

> **这一步是本次事故恢复时补上的关键缺失**：原 12-04 版本没有这段绑定，导致 ctypes 按 C `int` 解析 64 位句柄，抛 `OverflowError: int too long to convert`，`_refresh_grid_limits` 一直静默走 fallback —— **grid-limits 参数化从未真正生效**。


### 3.6 已知代码不一致（未修复，仅记录）

| 位置 | 现象 | 影响 |
|---|---|---|
| `runtime/vulkan_ops.py:127` | 残留旧定义 `_GRID_POINTS_MAX = 1 << 31`（含旧注释块） | **无功能影响**：第 515–518 行的新定义在其后执行，覆盖之。但属冗余，应在后续清理中删除。 |
| `runtime/vulkan_ops.py:1544/1675/2671` | conv2d 阈值仍为 `_GRID_POINTS_MAX // 8`，未采用 `_GRID_MAX_WORKGROUP_COUNT * 8` | 功能正常（`//8` 更保守），但与归档 patch 意图不符 |

> 这两处是 12-04 patch 1318 部分未落地的残留，随事故恢复一并暴露。当前**不影响 L1/L2 与训练运行**（已实测）。

## 4. 验证结果

| 项 | 结果 |
|---|---|
| 引擎编译 | 成功（ASCII 路径 `D:\rvceng`） |
| DLL 导出符号 | runtime 需要的 57/57 全齐 + `rvc_device_limits` |
| `rvc_device_limits` 返回 | `gx=4294967295, gy=65535, gz=65535, inv=1024, smem=32768` |
| `_refresh_grid_limits` 生效 | `safe_count = 62258`，`points_max = 15,938,048`（不再 fallback 2^31） |
| L1 smoke | 6/6 PASS |
| L2 推理 | PASS，40 kHz wav |

## 5. 环境约束（重要）

**Zig 在含中文的路径下会 panic**：`Utf8InvalidStartByte`（build cache 的 UTF-8 处理 bug）。

必须用 ASCII 路径编译：

```bash
# 源码暂存到 ASCII 路径
robocopy "B:\AI工作区\...\engine" "D:\rvceng" /E /XD .zig-cache zig-out
cd /d D:\rvceng
E:\app\zig\zig.exe build -Doptimize=ReleaseFast
# 产物拷回仓库 engine/zig-out/bin/
```

## 6. 已知限制（本次未改）

| 项 | 状态 |
|---|---|
| tile 启发式 / 阈值 | 仍硬编码（Vega20 调参值） |
| shader local_size / tile 常量 | 仍硬编码 |
| buffer staging 策略 / 64 KB 最小值 | 仍硬编码 |
| DLL 路径 / 平台命名假设 | 仍硬编码（`_vulkan.py`、`backend.py`） |
| 跨设备验证 | **仅 Pro VII 验证过**；P104 等其他设备未测 |

## 7. 恢复产物

本次从归档取回并重放的补丁成品：

- [`_recovery/gridlim_vk.zig.patched`](../_recovery/gridlim_vk.zig.patched)
- [`_recovery/gridlim_engine.zig.patched`](../_recovery/gridlim_engine.zig.patched)
- [`_recovery/gridlim_ffi.zig.patched`](../_recovery/gridlim_ffi.zig.patched)

取回路径（归档 seq 1283 / 1293 / 1318 / 1330 / 1555）见 [20](20-事故记录与损失清单.md) §3.1。
