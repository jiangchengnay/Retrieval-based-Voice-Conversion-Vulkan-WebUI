# GC-C1 独立复核报告：VK-01（训练修复）与 VK-04（.faiss 后缀）

复核人：独立核查工程师（不信原报告，仅依据 git 历史与实测）
工作区：`E:\valkyr-api-python\projects\rvc-vulkan`（main @ 9cf6589）
方法：git 历史取证 + 工作区源码静态核对 + 最小实测（不跑全尺寸训练、未 commit、未改源码）

---

## 1. git 历史真实性 —— ✅ 全部真实

| Commit | 类型 | 实际改动 | 与声称一致 |
|---|---|---|---|
| 120f784 | VK-01 主体 | train.py(+53/-)、smart.py(+18)、_diag/vk01_train_acceptance.md(+111) | ✅ 短样本跳过/续训D权重/LSGAN fake注入/特征键兼容，4 项全在 diff 内 |
| 549720b | tape 修复 | train.py(+19/-)、_diag/vk01_tape_fix.md(+91) | ✅ train_step 接续 forward 返回的 tape + build_pretrained f16→f32 均在 |
| 4878194 | 收口 | 仅 _diag/vk01_acceptance_closeout.md(+71)，无代码改动 | ✅ docs-only，且自曝"tape 断链阻断"留待 549720b，叙事自洽 |
| 1c5827b | VK-04 | vc.py(+19/-)、retrieval.py(+26)、faiss_writer.py(+411)、2 篇 diag | ✅ .faiss 后缀 + export_faiss 入口均在 |
| ace5494 / 912a0fc | 文档 | 执行记录登记 / 发布说明+验收汇总（均 docs-only） | ✅ |

所有 commit hash 真实存在，作者署名一致，改动内容与 commit message 逐项吻合。

---

## 2. VK-01 五项语义复核 —— ✅ 全部真实有效

### 2.1 短样本跳过（R-TRAIN-006）✅
- 触发位：`runtime/train/train.py:268-273`，`_FullSample.aligned` 中
  ```python
  if n_min < cfg.segment_frames + 1:
      print(f"[train][跳过短样本] {self.base!r}：帧数 {n_min} < "
            f"segment_frames+1={cfg.segment_frames + 1}（...跳过该样本，不中断训练）")
      return None
  ```
- 计数位：`train.py:580` 初始化 `skipped_short = 0`；`:585-587` 循环内
  ```python
  if batch is None:      # 短样本：跳过并计数，不中断训练
      skipped_short += 1
      continue
  ```
- 结果 dict 返回位：`train.py:274-275`（正常路径 shape 完整）。
- **实测**：18 帧样本（repeat 后 36 帧、与 spec 对齐仍 18 ≥ 阈值 10）→ 正常返回 dict；4 帧样本（n_min=4 < 10）→ 返回 None 并打印跳过告警；边界 10 帧（n_min==阈值）→ dict 不误跳。正常路径未被破坏。**PASS**

### 2.2 续训 D 权重（R-TRAIN-002）✅
- 写侧：`runtime/train/smart.py:54-77` `save_resume(..., d_weights: dict = None)`，`w_d.` 前缀
  ```python
  if d_weights:                                    # R-TRAIN-002：新增 net_d
      for k, v in d_weights.items():
          blob["w_d." + k] = np.asarray(v)
  ```
- 读侧：`smart.py:80-104` `load_resume` 返回 **5 元组** `(weights, opt_g, opt_d, d_weights, meta)`；`:90-91` 无 `w_d.` 前缀时 `d_weights=None`（旧档兼容）。
- 接线：`train.py:533` 5 元组解包；`:540-552` 恢复 net_d 参数，旧档走告警分支（保持底模权重 + 提示 opt_d m/v 可能错配）；`:574` 保存时传 `d_weights=net_d.parameters()`。
- **实测**：构造旧协议档（仅 w./og./od.）→ 返回 5 元组且 `d_weights=None` 不炸；构造新协议档（含 w_d.dec.0.weight）→ 正确读出。**PASS**

### 2.3 LSGAN fake 梯度注入（R-TRAIN-001）✅
- `runtime/train/train.py:300-307` `_disc_loss` 中，fake 分支种子**无条件**注入：
  ```python
  for dg in s_g:
      ...
      # R-TRAIN-001（P-TRAIN-001）：fake 分支梯度种子无条件注入。
      # D 步 detach_fake=True 时 x_fake 已被 tape.mark_const，反向只流向
      # D 参数、不污染生成器；...
      seeds[id(dg)] = 2.0 * dg / n
  ```
- 对比 120f784 diff 中旧代码 `if not detach_fake:` 条件，确为无条件化。语义正确：detach 路径下 `x_fake` 已 `mark_const`（`train.py:286-288`），种子仍流向 D 参数，不污染生成器。**PASS**

### 2.4 tape 修复（549720b）—— 接线判定：✅ **真实**（非"只改了 train.py"）
- 修复点：`train.py:379-385` `train_step` 直接解包 `net_g.forward` 返回的 tape：
  ```python
  tape, y_hat, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g.forward(
      phone, pitch, pitchf, spec, spec_lengths, sid, seg_f, rng=rng)
  ```
- **关键反向证据链**（vits_train.py 真实接线）：
  - `runtime/models/vits_train.py:1321-1322` `SynthesizerTrnTrain.forward(self, phone, pitch, pitchf, spec, spec_lengths, sid, segment_size, ns=None, randn=None, rng=None)` —— 第 7 参 `segment_size` 正是 train.py 传入的 `seg_f`，且接受 `rng` 关键字。签名完全对齐。
  - `vits_train.py:1335` `tape = AutogradTape()`（forward 内部自建）→ `:1354` `return tape, y_hat, ids_slice, x_mask, y_mask, (...)` —— **forward 确实返回 tape**。
  - git 溯源：`git show 80f7871:runtime/models/vits_train.py` 显示训练核心引入时（80f7871）forward 就返回 tape；549720b 修复的是 train.py 此前"自建外层空 tape 并丢弃 forward 返回 tape"的断链（文档 vk01_tape_fix.md:11 明确记录：G 步梯度表命中 net_g 0/560 → 修复后 127/560）。
  - train.py:35-38 import 自 `runtime.models.vits_train`，类即返回 tape 的那个。**接线完整**。
- 结论：**真实有效**。forward 返回 tape 是既有事实（非 549720b 伪造），549720b 正确接续了这条真实路径。纯静态确认（未跑训练，符合红线 ≤1 步）。

### 2.5 f16→f32 保值提升 ✅
- `runtime/train/train.py:464-474` `build_pretrained` 中：
  ```python
  gw = {k: (np.asarray(v).astype(np.float32)
            if np.asarray(v).dtype == np.float16 else v)
        for k, v in gw.items()}
  dw = {k: ... 同上 ...}
  ```
- 注释说明与推理侧 vits.py half→f32 语义一致、不改模型数学。存在且语义正确。**PASS**

---

## 3. VK-04 改动真实性 —— ✅ 真实有效

- `runtime/vc.py:145`（`find_index_path_for_model`）与 `:304`（`_scan_index_paths`）均改为：
  ```python
  if not name.lower().endswith((".npz", ".index", ".faiss")) or "trained" in name.lower():
  ```
- `retrieval.py:239-241` `load_index` 的 `.index`/`.faiss` 路由（注：该路由由更早的 e2ca33e 引入，1c5827b 只新增了 export_faiss——commit 归属略有出入，但 VK-04 声称的"load_index .faiss 后缀"功能真实存在于工作区，不影响真实性结论）。
- **最小实测**（临时目录造假文件，不依赖真实模型）：
  1. `find_index_path_for_model("expB_e50_s10.pth")` → 命中 `expB_added_v2.faiss` ✅
  2. `find_index_path_for_model("expA.pth")` → 命中 `expA_added_ivf.index` ✅
  3. `.npz` 兼容仍命中 ✅
  4. `trained` 索引被排除 ✅
  5. `_scan_index_paths()` 收录 .faiss/.index ✅
- **PASS**

---

## 4. 可复现性抽查

| 项 | 方式 | 结果 |
|---|---|---|
| runtime/tests_ivf.py | 脚本运行（pytest 缺失，用 main 入口） | **PASS**（6 组全部 [PASS]，exit 0） |
| runtime/train/tests_index_group.py | 脚本运行 | **PASS**（3 组，exit 0） |
| 短样本跳过 | 构造 4/10/50 帧假样本调 aligned | PASS（None/dict/dict） |
| resume 旧档兼容 | 构造旧/新协议 npz 调 load_resume | PASS（5 元组、d_weights=None / 读出） |
| tape 接线 | 静态签名+返回路径核对（80f7871→549720b 溯源） | 真实（未跑训练，红线内） |

---

## 5. 总结论

**全部改动真实有效，无虚假项。** 昨晚声称的 VK-01 四项修复 + VK-04 .faiss 后缀均得到 git diff 与实测双重证实；tape 修复的关键接线（vits_train.py forward 返回 tape ↔ train.py 接续）确认真实存在，非"只改 train.py 就声称修好"。唯一小瑕疵：VK-04 的 load_index .faiss 路由实际由 e2ca33e 引入，1c5827b 仅新增 export_faiss（功能真实，commit 归属叙述略宽），不影响结论。

复核脚本（只读核查产物，未改任何源码）：`_diag/gc_c1_short_sample_check.py`、`_diag/gc_c1_vk04_faiss_check.py`、`_diag/gc_c1_resume_compat_check.py`
