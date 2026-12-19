#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T2 汇总：合并 _diag/analysis/M1..M7 为 docs/参考/01-代码分析报告.md
用法: python tools/merge_analysis.py（幂等，可重复运行）
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "_diag" / "analysis"
DST = ROOT / "docs" / "参考" / "01-代码分析报告.md"
SUMMARY = SRC / "_P_summary.md"

ORDER = ["M1-推理管线.md", "M2-后端.md", "M3-模型.md", "M4-检索.md",
         "M5-训练.md", "M6-实时.md", "M7-入口.md"]
TITLES = {
    "M1-推理管线.md": "推理管线模块（P-PIPE）",
    "M2-后端.md": "后端模块（P-BE）",
    "M3-模型.md": "模型模块（P-MODEL）",
    "M4-检索.md": "检索模块（P-RET）",
    "M5-训练.md": "训练模块（P-TRAIN）",
    "M6-实时.md": "实时模块（P-RT）",
    "M7-入口.md": "入口模块（P-ENTRY）",
}

out = ["# 01 代码分析报告（风险依据）", "",
       "> 状态：v1 定稿（脚本合并生成，2026-09-26 T2）｜这是 docs/风险/01-问题清单.md 全部 P-XXX 的代码级依据来源",
       "> 合并方式：`python tools/merge_analysis.py` 将 _diag/analysis/M1..M7 七份分模块报告原样合并并生成问题索引；分模块报告为权威细节源，本文件为汇总视图。", "",
       "## 0. 报告说明", 
       "- 分析方法：静态阅读（不运行推理/训练）；每条问题必须有 文件:行号 + 函数名 依据，无依据不登记。",
       "- 行号口径：各分模块报告按**实际文件行号**（与任务书估算行数可能有出入，以实际为准）。",
       "- 问题编号沿用各分模块报告原编号（P-PIPE/P-BE/P-MODEL/P-RET/P-TRAIN/P-RT/P-ENTRY），不重编号、不删条、不重复。",
       "- 每条问题含五要素：触发条件 / 影响范围 / 代码依据 / 严重度 / 建议方向。", ""]

for i, name in enumerate(ORDER, 1):
    p = SRC / name
    if not p.exists():
        print("MISS:", name)
        continue
    text = p.read_text(encoding="utf-8")
    text = re.sub(r"^#\s+.+$", "## %d. %s" % (i, TITLES[name]), text, count=1, flags=re.M)
    out.append(text.rstrip() + "")

out += ["## 8. 问题索引表（全部 P-XXX，112 条）", "",
        "| 编号 | 问题一句话 | 严重度 |", "|---|---|---|"]
if SUMMARY.exists():
    for line in SUMMARY.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*(P-[A-Z]+-\d{3})\s*\|\s*(.+?)\s*\|\s*(高|中|低)\s*\|$", line)
        if m:
            out.append("| %s | %s | %s |" % (m.group(1), m.group(2), m.group(3)))

out += ["", "## 9. 来源"]
for name in ORDER:
    out.append("- `_diag/analysis/%s`（%s）" % (name, TITLES[name]))
out.append("")

DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text("\n".join(out), encoding="utf-8")
rows = len(re.findall(r"^\|\s*P-[A-Z]+-\d{3}\s*\|", "\n".join(out)))
print("written:", DST)
print("size KB:", round(DST.stat().st_size / 1024, 1))
print("index rows:", rows)