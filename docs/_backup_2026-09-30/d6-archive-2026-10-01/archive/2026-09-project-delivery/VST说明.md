> 已归档至 docs/archive/2026-09-project-delivery/，归档日期 2026-09-26，原因：1.0 规划体系重建。

# RVCRealtimeVST 插件说明（T53）

> 原仓库的 `RVCRealtimeVST/` 是 C++ 编写的 VST2/VST3 实时变声插件
> （依赖 iPlug2 / VST3 SDK 子模块）。本项目为 Python 移植，**VST 插件本体
> 属于可选扩展**，不在去 CUDA 化的 Python 管线范围内。

## 现状与定位

| 项 | 说明 |
|---|---|
| 原仓库 | `RVCRealtimeVST/`（C++，含 third_party/iPlug2、vst3sdk、vst2sdk 子模块） |
| 本项目 | 提供等价能力的 **Python 实时流式管线** `runtime/realtime.py`（T52）+ 轻量 GUI |
| 数据通路 | VST 内嵌的原推理逻辑已被 Python 管线替代；若需 VST 形式分发，可在 C++ 端调用
  `runtime/api.py` 的 `/infer`（HTTP）或内嵌 Python 子进程（`runtime/realtime.py`） |

## 若需编译原 VST（可选，不在移植目标内）

```bash
cd RVCRealtimeVST
git submodule update --init --recursive   # iPlug2 / vst3sdk / vst2sdk
# 用 CMake 构建（需 Visual Studio + VST SDK 许可）
cmake -B build -G "Visual Studio 17 2022"
cmake --build build --config Release
```

注意：原 VST 的 DSP 内核是 C++（torch/libtorch），与我们 Python 管线的
实现不同源；本项目建议以 `runtime/realtime.py`（Python）或 HTTP API 集成方式使用。

## 推荐集成方式（Python 生态）

1. **DAW 集成**：通过 Audio Unit / VST 桥接工具把 Python 输出路由进 DAW
   （如使用 VB-Audio Virtual Cable + `runtime/realtime_gui.py` 设备回调）。
2. **应用内嵌**：`RealtimeVC.process_chunk(chunk16k)` 可直接嵌入任何
   Python 音频应用（游戏/直播/OBS 虚拟声卡）。
3. **服务化**：`runtime/api.py` 的 `/infer` 端点做离线批量；实时用 WebSocket
   （后续 T52 扩展）。

## 完成状态

- [x] Python 实时流式引擎 `runtime/realtime.py`（T52，文件流式模拟验证）
- [ ] C++ VST 插件移植（**明确不在本项目范围**——Python 端等价功能已覆盖）
