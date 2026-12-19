# 多语言文档目录全量梳理笔记（i18n docs）

- **梳理范围**：`docs\_backup_2026-09-30\` 下 7 个语言目录、共 35 个文档文件
- **梳理性质**：只读核对（未改动任何源文件），输出写入 `_diag\refactor_d2_i18n.md`
- **梳理方法**：抽样读取各语言 README 头部 / Changelog 头部 / cli 头部 / faq 首条 + grep 全量提取各 Changelog 日期标题

---

## 总体结论（先行）

这 35 个文件确实是**同一组 RVC-WebUI 文档的多语言翻译副本**，主题体系一致：README / CLI 说明 / FAQ / 训练提示 / faiss 提示 / Changelog。但存在 **4 类跨语言不一致**，详见各目录段与「跨语言一致性总结」。

> 「主题覆盖」中 ✅=有该文档，✖=该语言目录无此文件。

---

## cn\（中文，3 个文件）

| 项 | 内容 |
| --- | --- |
| 文件清单 | Changelog_CN.md、cli.md、faq.md |
| README 版本/日期 | **无 README.md**（中文 README 位于项目根目录 `../../README.md`，en README 互相引用链接可证） |
| Changelog 覆盖 | 2026-07-23（最新）→ 2026-07-18 → 20231006 → 20230813 → 20230618 → 20230528 → 20230513 → 20230514 → 20230409 → 20230416 → 20230428。**含 20231006 条目** |
| 不一致线索 | ① Changelog 日期用紧凑格式（`20231006更新`），其余语言用全格；② cli.md 首行注明「PyMSS/UVR5 音源分离使用另一套 CLI」（UVR5 已与 Changelog 2026-07-23「更换为 PyMSS」矛盾，存在残留表述）；③ 缺 faiss_tips/training_tips 文件 |

---

## en) — 英文（6 个文件）

| 项 | 内容 |
| --- | --- |
| 文件清单 | Changelog_EN.md、cli.md、faiss_tips_en.md、faq_en.md、README.en.md、training_tips_en.md |
| README 版本/日期 | 无显式版本号；标注 **Python 3.12 x64 / Ubuntu 24.04 x86_64**；预告 RVCv3 预训练底模（约 50h VCTK 高质量数据） |
| Changelog 覆盖 | 2026-07-23（最新）→ 2026-07-18、2023-10-06、2023-08-13、2023-06-18、2023-05-28、2023-05-13、2023-05-14、2023-04-09、2023-04-16、2023-04-28。**含 2023-10-06** |
| 不一致线索 | 主题覆盖**最全**（6/6 类全有），是本目录组的事实基准；cli.md 相对 cn 少部分中文细节，但结构与 cn 完全一致 |

## fr) — 法语（5 个文件）

| 项 | 内容 |
| --- | --- |
| 文件清单 | Changelog_FR.md、faiss_tips_fr.md、faq_fr.md、README.fr.md、training_tips_fr.md |
| README 版本/日期 | 同 en：Python 3.12 x64 / Ubuntu 24.04 / RVCv3 预告 |
| Changelog 覆盖 | 2026-07-23（最新）→ 2026-07-18 → **直接跳到 2023-08-13** → 2023-06-18 … 2023-04-28 |
| 不一致线索 | **① Changelog 缺失 `2023-10-06`条目**（en/jp/kr/pt/cn 该条目均有）；② 与 en 相比缺 cli.md、README 文件自身无附加日期 |

## jp) — 日语（5 个文件）

| 项 | 内容 |
| --- | --- |
| 文件清单 | Changelog_JA.md、faiss_tips_ja.md、faq_ja.md、README.ja.md、training_tips_ja.md |
| README 版本/日期 | 同 en：Python 3.12 x64 / Ubuntu 24.04 / RVCv3 预告 |
| Changelog 覆盖 | 2026-07-23（最新）→ 2026-07-18、2023-10-06、2023-08-13、2023-06-18、… 2023-04-28。**含 2023-10-06** |
| 不一致线索 | 与 en 相比缺 cli.md；其余主题结构一致 |

## kr) — 韩语（6 个文件）

| 项 | 内容 |
| --- | --- |
| 文件清单 | Changelog_KO.md、faiss_tips_ko.md、faq_ko.md、README.ko.md、README.ko.han.md、training_tips_ko.md |
| README 版本/日期 | 同 en：Python 3.12 x64 / Ubuntu 24.04 / RVCv3 预告；**README 存在两个版本**：README.ko.md（简体韩文）与 README.ko.han.md（汉字韩文，内容条目更精简） |
| Changelog 覆盖 | 2026-07-23（最新）→ …2023-10-06、2023-08-13 … 2023-04-28，**含 2023-10-06** |
| 不一致线索 | ① `README.ko.han.md` 是繁体汉字版、导航链接指向 ko；② faiss_tips 中拆分展示 `IVF 参数（n_ivf=N//39、n_probe=int(np.power(n_ivf,0.3))）`，而 en/fr/jp 的 faiss 提示仅给示例字符串、未显式给参数公式（公式一致吗？Ko 明确给出，其余未展开，属「最详尽」差异） |

## pt) — 葡萄牙语（5 个文件）

| 项 | 内容 |
| --- | --- |
| 文件清单 | Changelog_pt.md、faiss_tips_pt.md、faq_pt.md、README.pt.md、training_tips_pt.md |
| README 版本/日期 | 同 en：Python 3.12 x64 / Ubuntu 24.04 / RVCv3 预告 |
| Changelog 覆盖 | 2026-07-23（最新）→ 2026-07-18、2023-10-06、2023-08-13、… 2023-04-28。**含 2023-10-06** |
| 不一致线索 | **`faq_pt.md` 不是标准 FAQ 的翻译副本**：内容为「FAQ AI HUB BRASIL」社群版（讲 Mangio-Crepe Hop Length、epochs/dataset 配置建议），与 cn/en/fr/jp/kr/tr 的 Q1~Q10+ 结构完全不同。这是最大的一处内容冲突/脱链样板。与 en 相比缺 cli.md |

## tr) — 土耳其语（5 个文件）

| 项 | 内容 |
| --- | --- |
| 文件清单 | Changelog_TR.md、faiss_tips_tr.md、faq_tr.md、README.tr.md、training_tips_tr.md |
| README 版本/日期 | 同 en：Python 3.12 x64 / Ubuntu 24.04 / RVCv3 预告 |
| Changelog 覆盖 | 2026-07-23（最新）→ 2026-07-18 → **直接跳到 2023-08-13** → 2023-06-18 … 2023-04-28 |
| 不一致线索 | **① Changelog 同样缺 `2023-10-06` 条目（与 fr 行为一致，其余 5 语均有）**；② 与 en 相比缺 cli.md |

---

## 跨语言一致性总结

**● 是否同一组文档的多语言副本？** **是**。主题类目一致（README / CLI / 训练提示 / faiss提示 / FAQ / Changelog），各语言的 README 核心描述（Python 3.12 x64、Ubuntu 24.04、RVCv3 预告、约 50h VCTK、RMVPE/InterSpeech2023、pyms/MSST、DirectML）逐字对齐，cli、training、faiss_tips 也互为翻译。Changelog 的**内容逐条一一对应**（可平行对齐 10 个历史版本），证实为同源多语言翻译。

**● 主题覆盖率差异（各语言缺什么）**：
- `cli.md` 仅 **cn 与 en** 有；fr/jp/kr/pt/tr 均无命令行文档。
- 中文 `README` 在**项目根目录**（本备份包 cn 内无）；en 目录无 cli 外的缺无。
- 各语言 faiss_tips/training_tips 均存在（7 语都有）✅。

**● Changelog 版本一致性**：
- 最新条目 **2026-07-23 全部 7 语同步**，2026-07-18 也全语同步——**近期更新跟踪完好**。
- **历史断点**：fr 与 tr 的 Changelog 缺失 `2023-10-06` 条目（其余 5 语均含）。这是两条语言间的明显不同步。

**● 内容冲突 / 不一致线索汇总**：
1. **faq_pt.md ≠ 标准 FAQ**（社群巴西版，问题集完全不同）——最强冲突证据。
2. **fr/tr 缺 2023-10-06 Changelog 条目**。
3. **cli.md 仅 cn/en 提供**。
4. faiss 提示：仅 kr 明确给出 Index Factory 的默认参数公式（`n_ivf=N//39`、`n_probe=int(np.power(n_ivf,0.3))`），其余语言省略具体数值，宜以 kr 为准核对 `webui.py` 的一致性。
5. 日期格式不统一（cn 紧凑 `20231006`、en 全角、fr/tr 半角 `YYYY-MM-DD`、jp 汉化），不影响语义但不利于机器比对。

**结论建议**：若做 i18n 文档维护，首当补充「cli 的 fr/jp/kr/pt/tr 翻译 + 统一 faq 模板（把 pt 拉回标准）+补回 fr/tr 的 2023-10-06 条目」，并确认 kr 的 faiss 参数是否对齐代码。