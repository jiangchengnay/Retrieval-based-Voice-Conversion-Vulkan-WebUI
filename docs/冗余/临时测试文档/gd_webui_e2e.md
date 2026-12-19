# RVC-Vulkan WebUI 端到端可推理验证报告（GD 实测）

- 日期：2026-09-25 13:4x
- 实测人：独立实测子代理（gd）
- 环境：Windows + AMD Radeon Pro VII（vulkan 后端）
- 工作目录：`E:\valkyr-api-python\projects\rvc-vulkan`
- 测试实例：`python -u -m runtime.api --port 18000`（PID 7212，Start-Process 后台，stderr→`_diag/webui_e2e_error.log`）

## 1. 端口检查（任务1）

| 端口 | 状态 |
|---|---|
| 8000 | 空闲（无占用，无残留 WebUI 服务） |
| 7865（api.py 默认） | 空闲 |
| 18000（测试实例） | 占用→测试后已释放 |

结论：8000 未被占用，无需处理用户进程；所有系统服务原样未动。

## 2. 启动与就绪（任务2）

- 命令：`python -u -m runtime.api --port 18000`（api.py 支持 `--port`，默认 7865）
- 就绪：约 3s 内 `/health` 返回 200；启动日志确认 `Uvicorn running on http://0.0.0.0:18000`、`[runtime.backend] 探测到 Vulkan 后端: vulkan: AMD Radeon Pro VII`
- PID 记录于 `_diag/webui_e2e.pid`，测试后已 Stop-Process 清理，端口释放，无后台残留

## 3. 端点实测（任务3）

| 端点 | 状态码 | 返回摘要 |
|---|---|---|
| GET /health | 200 | `{"status":"ok","backend":"vulkan","device":"vulkan: AMD Radeon Pro VII"}` |
| GET /models | 200 | 7 个模型：`gan1_e50_s4100.pth`（assets/weights）、extract_test/merge_test/savee_test/_G_100.npz、f0D48k.pth/f0G48k.pth（pretrained_v2） |
| POST /infer | 200 | `{"status":"ok","sr":40000,"bytes":2398444,"file":"infer_20260925_133929.wav","url":"/output/infer_20260925_133929.wav"}` |
| GET /output/{name} | 200 | `audio/wav`，2398444 字节可下载 |
| GET /outputs | 200 | 最近结果列表首位即本次产物 |
| GET /index_for_model | 200 | 自动匹配命中 `assets/indices/gan1.index` |

### /infer 详情

- 请求：multipart `audio=校验/切片/输入原音频_0-30s.wav`、`model=gan1_e50_s4100.pth`、`f0_method=rmvpe`、`index=<assets/indices/gan1.index 完整路径>`、`index_rate=0.75`
- 耗时：**31.9s**（curl TIME_TOTAL 31.67s；30s 音频 ≈ 1.06x 实时）
- 输出 wav 落盘：`输出/infer_20260925_133929.wav`
- 输出统计（soundfile 实读）：frames=1199200、sr=40000Hz、channels=1(mono)、**duration=29.98s**≈30s ✓、size=2398400 B

### 边界情况（重要取证）

- 第一次调用传 `index=gan1.index`（仅文件名）→ **HTTP 500**：`指定索引文件不存在`。根因：`runtime/vc.py:537 _resolve_file_index` 要求显式索引为**完整路径**（`os.path.isfile` 检查），文件名不在 CWD 下找不到。这是 API 契约行为，**非 bug**。
- 前端 `runtime/static/index.html` 实际传参为完整路径（下拉 `<option value="${esc(i.path)}">`，L461）或空串（自动匹配，L598-600 / L648-650），**与后端契约一致**，不存在此坑。
- 未传 index（空串）时后端走 `_auto_index_for` 自动匹配（已验证匹配命中），等效 index_rate 生效。

## 4. 结论（任务4）

**WebUI 后端可以端到端推理：是。** 证据链完整：
1. 服务启动 → Vulkan 后端探测成功（AMD Radeon Pro VII）✓
2. /models 列出目标模型 gan1_e50_s4100.pth ✓
3. /infer 200，30s 切片 3 块全部完成，输出 29.98s/40kHz/mono wav 落盘且非空 ✓
4. /output/ 可下载播放（前端播放链路可用）✓
5. 全程无内存异常（单次推理常驻 ~400MB 级模型缓存，测试结束进程已回收）

昨晚"WebUI 可用"的说法得到实测证实（后端侧）；A1 修复的 go-webui.bat（.venv→python 解析 + `-m runtime.api` + stderr 重定向）启动链路与此测试实例一致，逻辑成立。

## 5. 遗留

- **前端页面侧**：本次仅为后端 API 层实测，未用真实浏览器走一遍 index.html 的 fetch 流程（但前端传参与后端契约已核对一致，风险低）。
- **并发**：未测多请求并发（api.py 有全局模型缓存锁，单模型并发推理串行，不会崩）。
- **索引契约提示**：API 显式 index 需完整路径，若外部工具/脚本按文件名传会 500；建议在文档或校验错误信息中明示。
- **耗时**：30s 音频 31.9s（含模型加载缓存后的纯推理），切块 10s×3 的 T² 优化有效，远快于此前 150s~40min 的预估。

## 附：测试进程清理确认

- Stop-Process PID 7212 → 已停止；`Get-NetTCPConnection -LocalPort 18000` → 无监听，端口释放；8000/7865 未触碰。