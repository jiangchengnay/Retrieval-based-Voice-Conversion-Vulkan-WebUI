# 28 WebUI 与 HTTP API 规格

> 状态：**代码完整，可用性未知，未经过端到端测试**（v0.7 口径）。
> 本文只描述**代码实际暴露的接口**，不含"应该能用"的承诺。

---

## 1. 入口

```bash
# 方式 A：双击
go-webui.bat

# 方式 B：命令行
python -m runtime.api --port 7865 --open

# 依赖检查（缺失会自动 pip install）
python -c "import fastapi,uvicorn,soundfile,numpy"
```


| 项 | 值 |
|---|---|
| 技术栈 | FastAPI + uvicorn |
| 默认端口 | 7865 |
| 自动开浏览器 | `--open` |
| 错误日志 | `_diag/webui_error.log`（go-webui.bat 重定向 stderr） |
| 前端 | `runtime/static/index.html`（单页 + 主题 CSS） |

---

## 2. 路由清单（28 条，代码实测）


### 2.1 页面与静态

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/` | 主页面（index.html） |
| GET | `/themes` | 主题列表 |
| GET | `/themes/{path}` | 主题 CSS 文件 |
| GET | `/health` | 健康检查 |
| GET | `/logs` | 增量拉取训练日志（`?since=N`） |

### 2.2 文件与目录

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/files` | 列出目录内容 |
| POST | `/files/delete` | 删除文件 |
| GET | `/files/download` | 下载文件 |
| GET | `/outputs` | 列出输出 |
| GET | `/output/{name}` | 取单个输出 |

### 2.3 模型与资产

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/models` | 可用模型列表 |
| GET | `/speakers` | 说话人列表 |
| GET | `/index_for_model` | 按模型推荐 index |

### 2.4 推理

| 方法 | 路径 | 作用 |
|---|---|---|
| POST | `/infer` | 单文件变声 |
| POST | `/batch` | 批量变声 |

### 2.5 训练链路（5 步）

| 方法 | 路径 | 作用 | 对应 CLI |
|---|---|---|---|
| POST | `/preprocess` | 数据切分 | `runtime/train/preprocess.py` |
| POST | `/extract_features` | F0 + HuBERT 特征 | `extract_f0.py` / `extract_hubert.py` |
| POST | `/train_index` | 索引构建 | `train_index.py` |
| POST | `/train` | 启动训练（后台线程） | `train.py::train_main` |
| GET | `/train_status` | 训练状态（`{running, task}`） | — |
| POST | `/ckpt_savee` | ckpt → .pth 导出 | `process_ckpt.py::savee` |
| POST | `/ckpt_extract` | .pth → ckpt 提取 | `process_ckpt.py::extract_small_model` |
| POST | `/merge` | 模型融合 | `process_ckpt.py::merge` |

### 2.6 项目/任务工作区

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/projects` | 项目列表 |
| POST | `/projects` | 新建项目 |
| GET | `/projects/{name}` | 项目详情 |
| POST | `/projects/{name}/tasks` | 新建任务 |
| POST | `/projects/{name}/config` | 保存配置段（`smart_sampling` / `training`） |

---

## 3. 前端与后端对齐核查（2026-12-04 审计结论）

对 `runtime/static/index.html` 中出现的路径字符串逐一核对：

| 字符串 | 是否 fetch | 结论 |
|---|---|---|
| `/ckpt_extract` | 是（L519） | ✅ 对齐 |
| `/preprocess` | 是（L752） | ✅ 对齐 |
| `/extract_features` | 是（L763） | ✅ 对齐 |
| `/train_index` | 是（L773） | ✅ 对齐 |
| `/projects/{p}/config` | 是（L859） | ✅ 对齐 |
| `/train` | 是（L879） | ✅ 对齐 |
| `/train_status` | 是（L885） | ✅ 对齐 |
| `/ckpt_savee` | 是（L905） | ✅ 对齐 |
| `/merge` | 是（L918） | ✅ 对齐 |
| `/exp` | **否** | 展示文本/JS 字符串拼接（L276/731/880），非 API |
| `/checkpoints` | **否** | 同上 |
| `/g` | **否** | 同上 |
| `/config` | **否** | 同上 |


**参数对齐**：前端未发送的参数由后端提供默认值（如 `/train` 的 `log_interval=10`）。**但这导致日志 10 步才输出一行**，用户观感"卡住"。见 [19](19-验证基线与性能实测.md) §2。

## 4. `/train` 接口详解（最易误用）


```python
POST /train
  exp_dir: str = ""        # 兼容旧调用
  project: str = ""        # 或 project+task 二选一
  task: str = ""
  steps: int = 0           # epochs=0 时生效（旧语义，总步数）
  epochs: int = 0          # >0 时按"训练轮数"语义
  save_every: int = 10
  log_interval: int = 10   # ⚠️ 前端不传 → 每 10 步才一行日志
  smart_json: str = ""
  resume: str = ""
  out_dir: str = ""
```

**前置校验**：`exp/3_feature256|768` 与 `exp/2a_f0` 必须存在，否则 400。

**并发保护**：已有训练在跑时返回 409。

**执行模型**：后台 daemon 线程 + `logstream.capture_stdout()`，通过 `/logs` 增量拉取。

## 5. 已知问题

| # | 问题 | 影响 |
|---|---|---|
| 1 | **`log_interval` 前端不传，默认 10** | 10 步才一行日志；batch=3 下约 100 s 才见一行，观感"卡死" |
| 2 | 训练是后台线程，无取消接口 | 只能等或杀进程 |
| 3 | WebUI 未端到端测试 | 逐页可用性**未知** |
| 4 | `webui.py`（原版 gradio）未接 Vulkan runtime | 启动会跑 torch 栈，**不要用** |
| 5 | 无鉴权 | 仅限本机（`0.0.0.0:7865`） |

---

## 6. 验证建议（未执行）

```bash
# 1) 起服务
python -m runtime.api --port 7865

# 2) 健康检查
curl http://127.0.0.1:7865/health

# 3) 逐项：/projects → /preprocess → /extract_features → /train_index → /train
#    每步用 /logs?since=N 观察输出
```


> 本条链路**未在本轮验证**。若要宣称 WebUI 可用，必须实跑上述 5 步。
