# VK-04 核对报告：load_index 路由补全 + policy 接口位对齐 + profile schema 落地核对

- 日期：2026-10（VK-04 执行）
- 依据：docs/规划/05-双轨协同与接口契约.md §3.3/§3.4/§3.5/§3.6、docs/规划/03-VK轨任务分解.md VK-04 块、docs/风险/01-问题清单.md（P-PIPE-004、P-ENTRY-013、P-BE-005、P-COMMON-006）
- 红线执行：最小改动（4 行代码 + 2 处文档行）；未实现 .lidx；未冻结 RTF 数字；未改 05 共享契约文档；未 git commit；未爆内存。

## 1. 三项现状核对（逐条）

### 1.1 load_index 路由（05 §3.5）— **基本符合，补齐 1 处缺口**

| 项 | 状态 | 说明 |
|---|---|---|
| `retrieval.py::load_index`（208-247）四后缀路由 `.npz/.ivf.npz/.index/.faiss` + `.lidx→NotImplementedError` | ✅ 符合 | 与 05 §3.5 契约逐条一致；`.lidx` 抛 NotImplementedError（含清晰提示，契约预留不实现） |
| pipeline 快路径 `_load_index_cached`（pipeline.py:1212-1231）按后缀分派 `.npz/.ivf.npz/.index/.faiss` | ✅ 符合 | 与统一入口 load_index 分派一致（`.index/.faiss` 均走 faiss_reader）；`_resolve_index`（1180-1206）显式传路径时经 `_load_index_cached` 加载 |
| **自动匹配扫描 `_scan_index_paths`（vc.py:283-313）** | 🔧 **缺口已补** | 原只扫 `.npz`（P-PIPE-004），漏 `.index/.faiss` → 自动匹配（`_auto_index_for` → vc_single 未显式传索引时）对 faiss 索引失效，检索静默降级；已补扫 `.index/.faiss` |
| `find_index_path_for_model`（vc.py:112-184） | 🔧 **缺口已补** | 原收 `.npz/.index`，漏 `.faiss`（05 §3.5 契约 `.index/.faiss` 双后缀）；已补 `.faiss`，与 load_index/`_load_index_cached` 后缀集对齐 |

### 1.2 policy 接口位（05 §3.3）— **符合，无需改动**

| 项 | 状态 | 说明 |
|---|---|---|
| Backend ABC `policy(query=None)` 默认返回 profile.policy | ✅ 符合 | backend_api.py:253-260；未 load 返回 `""` |
| VulkanBackend 覆盖常量 `"gpu"` | ✅ 符合 | backend_vulkan.py:189-191 |
| NumpyBackend 覆盖常量 `"cpu"` | ✅ 符合 | backend_numpy.py:29-31 |
| 注册表/开关（BACKENDS / register / get_backend_instance / RVC_BACKEND_API） | ✅ 符合 | backend_api.py:271-344（05 §3.1） |

### 1.3 profile schema（05 §3.4）— **符合，无需改动**

| 项 | 状态 | 说明 |
|---|---|---|
| Profile dataclass 九字段 `backend_id/policy/index_kind/index_path/rtf_baseline/rtf_hard_cap/degrade_hint/profile_name/ctx` | ✅ 符合 | backend_api.py:88-116，与 05 §3.4 表字段一致；`with_ctx()` 扩展位在 118-132 |
| `profile_vulkan()` 工厂（policy="gpu"、profile_name="profile-vulkan"） | ✅ 符合 | backend_api.py:135-151 |
| `profile_numpy()` 工厂（policy="cpu"） | ✅ 符合 | backend_api.py:154-166 |
| RTF 数字不冻结 | ✅ 符合 | rtf_baseline/rtf_hard_cap 均为占位建议值（2.0/5.0、3.3/10.0），docstring 明示"数字待双轨校准后冻结"（P-COMMON-006，05 §3.6） |

## 2. 改动清单

| 文件:行号 | 改动 | 性质 |
|---|---|---|
| `runtime/vc.py:304-305`（`_scan_index_paths`） | 后缀白名单 `.npz` → `(".npz", ".index", ".faiss")`（排除 trained 不变） | 代码修复（P-PIPE-004 关闭） |
| `runtime/vc.py:283-285`（`_scan_index_paths` docstring） | "全部 .npz 索引" → "全部 .npz/.index/.faiss 索引"，注明与 find_index_path_for_model 后缀集一致 | 文档对齐 |
| `runtime/vc.py:144`（`find_index_path_for_model`） | 后缀白名单 `(".npz", ".index")` → `(".npz", ".index", ".faiss")` | 代码对齐（契约双后缀） |
| `runtime/vc.py:115-116`（`find_index_path_for_model` docstring） | 补 `.faiss`（faiss 原版），引用 05 §3.5 | 文档对齐 |
| `runtime/vc.py:238`（`__init__` 注释） | `[绝对路径 .npz]` → `[绝对路径 .npz/.index/.faiss]` | 注释对齐 |

无其它文件改动；`docs/`（05 契约）未动（共享文档，现状栏由 Lead 更新）。

## 3. 测试

- **冒烟脚本 `_diag/verify/vk04_smoke.py`（新增，可复跑）**：14 项断言 ALL PASS——
  - `_scan_index_paths` 扫到 `.npz/.ivf.npz/.index/.faiss` 且排除 `trained_*`；
  - `find_index_path_for_model` 对 `.faiss/.index/.npz` 三种后缀均可自动匹配；
  - `load_index(.npz)`/`_load_index_cached(.npz)` 路由 FeatureIndex；`load_index(.lidx)` 抛 NotImplementedError；
  - `Backend.policy` 默认返回 profile.policy（未 load 空串）、`VulkanBackend→"gpu"`、`NumpyBackend→"cpu"`；
  - `profile_vulkan/profile_numpy` 字段齐备与命名/policy 断言。
- **`runtime/tests_ivf.py`**：后台回归抽查（train_index 集成 + pipeline 四后缀分派路径；结果见交付摘要）。
- **`runtime/train/tests_index_group.py`**：后台回归抽查（find_index_path_for_model 按 speaker 匹配逻辑；结果见交付摘要）。
- `tests_pipeline.py` 依赖真实模型权重（hubert/vits），非本任务直接相关（改动不触及 pipeline 推理路径，仅放宽 vc 索引扫描后缀），未跑。

## 4. 遗留事项（登记，不在本任务范围）

1. **P-ENTRY-013（低）**：`api.py` 的 `/index_for_model` 与 `_list_indices` 枚举口径与 `vc.find_index_path_for_model` 重复/不一致——本次未动（属入口侧，VK-06/入口轨范围）；本次改动后 `find_index_path_for_model` 与 `_scan_index_paths` 后缀集已一致，可作 P-ENTRY-013 部分缓解依据。
2. **P-COMMON-006**：RTF 底线数字（三档 profile 的 rtf_baseline/rtf_hard_cap）仍为占位，待双轨复核后冻结（05 §3.6）——本任务确认未冻结、未改动。
3. **未决项 2（profile-vulkan v0.2 回写设计文档）**：保持登记（05 §3.6），本任务仅核对落地形态，不触发回写。
4. `.lidx` loader：契约预留 NotImplementedError 位已确认在位（retrieval.py:242-246），待 CL 轨 loader 提供。
5. 冒烟脚本扫描结果显示项目 `logs/`（默认 index_root 兜底）下有历史索引被 `_scan_index_paths` 扫入——属既有行为（roots 链含 index_root），非本任务引入。
