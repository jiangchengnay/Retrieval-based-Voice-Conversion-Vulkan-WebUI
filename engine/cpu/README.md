# engine/cpu —— CPU 侧原生内核（不属于 Vulkan 引擎）

与 `engine/build.zig`（Vulkan 引擎 `rvc_core.dll`）**无关**，单独编译、单独加载。

| 文件 | 产物 | 用途 |
|---|---|---|
| `adamw_cpu.zig` | `zig-out/bin/adamw_cpu.dll` | AdamW 单 pass 融合内核，由 `runtime/train/adamw_native.py` 用 ctypes 加载 |

## 构建

```bash
cd engine/cpu && zig build        # 产物 zig-out/bin/adamw_cpu.dll
```
（`build.zig` 已设 `preferred_optimize_mode = .ReleaseFast`，默认即 ReleaseFast。）

等价的直调（不想用 build.zig 时）：

```bash
cd engine/cpu
mkdir -p zig-out/bin
zig build-lib adamw_cpu.zig -dynamic -O ReleaseFast \
    -femit-bin=zig-out/bin/adamw_cpu.dll
```

**不要**用 `engine/build.zig` 的产物替换本目录产物，两者 ABI 与用途完全不同。
`zig-out/` 已在 `.gitignore` 中，DLL 不随仓库分发：缺失时
`runtime/train/train.py` 自动回退 numpy 版 AdamW（**数值完全一致**，只是慢 3 倍）。

## 数值约束（改代码前必读）

内核必须与 `runtime/train/train.py:_adam_update_numpy` **逐位一致**：所有中间值
f32、每个 `*` `+` `/` `sqrt` 都是独立舍入点、不做任何代数化简；p 只在读写时与
f16 互转（f16 乘法先把标量降 f16，单次 RTNE 写回）。改完必须跑：

```bash
.venv/Scripts/python.exe -m runtime.train.adamw_native   # 自检：f32/f16 各一组逐位比对
```

以及 5 步/20 步 loss 比对（`BF_LOSS_CFG` 的 `last.loss_total`）。见
`docs/14` §10.15。
