#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T7 交叉引用校验 — RVC-Vulkan 1.0 规划文档体系。

用法:   python tools/crossref_check.py
输出:   _diag/crossref_check.md
退出码: 0 = 无严重问题；1 = 存在死链 / 孤儿编号 / 任务缺定义等严重问题
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = ROOT / "_diag" / "crossref_check.md"
SKIP_TOP = {"archive", "_backup_2026-09-30", "cn", "en", "fr", "jp", "kr", "pt", "tr"}

LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
PATH_REF = re.compile(r"docs/[A-Za-z0-9_\-/\u4e00-\u9fa5]+\.md")
P_DEF = re.compile(r"^\s*(?:[-*|]?\s*\*\*|#{1,4}\s*)(P-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*-\d{3})", re.M)
R_DEF = re.compile(r"^\s*(?:[-*|]?\s*\*\*|#{1,4}\s*)(R-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*-\d{3})", re.M)
ANY_P = re.compile(r"P-[A-Z]+-\d{3}")
ANY_R = re.compile(r"R-[A-Z]+-\d{3}")
SPLIT_P = re.compile(r"(?m)^\s*(?:[-*|]?\s*\*\*|#{1,4}\s*)(P-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*-\d{3})")
SPLIT_R = re.compile(r"(?m)^\s*(?:[-*|]?\s*\*\*|#{1,4}\s*)(R-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*-\d{3})")
TASK_DEF = re.compile(r"(?m)^#{2,4}\s*((?:VK|CL)-\d{2})\b")
TASK_ANY = re.compile(r"\b(?:VK|CL)-\d{2}\b")
REQ_KEYS = ("代码依据", "可能问题", "验收标准", "预估成本")


def _has(body: str, k: str) -> bool:
    if k == "可能问题":
        return ("可能问题" in body) or ("可能的问题" in body)
    return k in body

ISSUE = "风险/01-问题清单.md"
SOLUTION = "风险/02-解决方案清单.md"
ROADMAP = "ROADMAP-v1.0.md"
PLAN_MAP = {
    "_backup_2026-09-30/d6-archive-2026-10-01/规划/03-VK轨任务分解.md": "VK",
    "_backup_2026-09-30/d6-archive-2026-10-01/规划/04-CL轨任务分解.md": "CL",
}
DELIVERABLES = [
    "项目总入口.md", "ROADMAP-v1.0.md",
    "01-项目定位与目标.md", "02-技术架构.md", "03-推理子系统.md", "04-训练子系统.md",
    "05-实时子系统.md", "06-检索子系统.md", "07-打包与分发.md", "08-历史演进.md",
    "09-当前状态与下一步.md", "10-未解决问题与候选.md", "11-决策记录.md",
    "风险/01-问题清单.md", "风险/02-解决方案清单.md",
    "冗余/01-临时任务记录.md", "冗余/02-候选池.md", "冗余/03-任务清单.md",
    "参考/11-训练图下沉Zig设计.md",
]

problems: list[tuple[str, str, str]] = []
stats: list[str] = []


def add(level: str, cat: str, msg: str) -> None:
    problems.append((level, cat, msg))


def doc_list() -> list[str]:
    out = []
    for p in sorted(DOCS.rglob("*.md")):
        rel = p.relative_to(DOCS)
        if rel.parts and rel.parts[0] in SKIP_TOP:
            continue
        out.append(rel.as_posix())
    return out


def load(rel: str):
    p = DOCS / rel
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8", errors="replace")


def check_links(files: list[str]) -> int:
    total = 0
    for rel in files:
        text = load(rel)
        if text is None:
            continue
        base = (DOCS / rel).parent
        for raw in LINK.findall(text):
            t = raw.strip()
            if t.startswith(("http://", "https://", "mailto:", "#")):
                continue
            t = t.split("#", 1)[0].strip()
            if not t or t.startswith("..."):
                continue
            total += 1
            cand = (ROOT / t) if t.startswith("docs/") else (base / t)
            try:
                ok = cand.resolve().exists()
            except OSError:
                ok = False
            if not ok:
                add("严重", "死链", "docs/%s -> %s 不存在" % (rel, t))
    for rel2 in files:
        text2 = load(rel2)
        if text2 is None:
            continue
        base2 = (DOCS / rel2).parent
        for ref in PATH_REF.findall(text2):
            cand2 = (ROOT / ref) if ref.startswith("docs/") else (base2 / ref)
            try:
                ok2 = cand2.resolve().exists()
            except OSError:
                ok2 = False
            if not ok2:
                add("严重", "死链", "docs/%s 纯路径引用 -> %s 不存在" % (rel2, ref))
    return total


def check_pr() -> None:
    issue = load(ISSUE)
    sol = load(SOLUTION)
    if issue is None or sol is None:
        add("严重", "缺失", "问题清单或解决方案清单不存在")
        return
    p_all = P_DEF.findall(issue)
    r_all = R_DEF.findall(sol)
    for x in sorted({v for v in p_all if p_all.count(v) > 1}):
        add("严重", "重复编号", "问题清单 %s 重复定义" % x)
    for x in sorted({v for v in r_all if r_all.count(v) > 1}):
        add("严重", "重复编号", "解决方案清单 %s 重复定义" % x)
    p_defs, r_defs = set(p_all), set(r_all)

    p_blocks = SPLIT_P.split(issue)
    p_to_r: dict[str, set[str]] = {}
    for i in range(1, len(p_blocks), 2):
        pid = p_blocks[i]
        body = p_blocks[i + 1] if i + 1 < len(p_blocks) else ""
        p_to_r.setdefault(pid, set()).update(ANY_R.findall(body[:1500]))

    r_blocks = SPLIT_R.split(sol)
    r_to_p: dict[str, set[str]] = {}
    for i in range(1, len(r_blocks), 2):
        rid = r_blocks[i]
        body = r_blocks[i + 1] if i + 1 < len(r_blocks) else ""
        r_to_p.setdefault(rid, set()).update(ANY_P.findall(body[:1500]))

    for pid in sorted(p_defs):
        rs = p_to_r.get(pid) or set()
        if not rs:
            add("严重", "孤儿问题", "%s 未指向任何 R-XXX" % pid)
        for r in sorted(rs):
            if r not in r_defs:
                add("严重", "悬空引用", "%s -> %s 不存在（方案清单缺该条）" % (pid, r))
    for rid in sorted(r_defs):
        ps = r_to_p.get(rid) or set()
        if not ps:
            add("严重", "孤儿方案", "%s 未指向任何 P-XXX" % rid)
        for p in sorted(ps):
            if p not in p_defs:
                add("严重", "悬空引用", "%s -> %s 不存在（问题清单缺该条）" % (rid, p))
    stats.append("P 定义 %d 条 / R 定义 %d 条" % (len(p_defs), len(r_defs)))


def check_tasks() -> None:
    roadmap = load(ROADMAP)
    if roadmap is None:
        add("严重", "缺失", "ROADMAP-v1.0.md 不存在")
        return
    plan_tasks: dict[str, set[str]] = {}
    for rel, prefix in PLAN_MAP.items():
        text = load(rel)
        if text is None:
            add("严重", "缺失", "%s 不存在" % rel)
            continue
        ids = TASK_DEF.findall(text)
        plan_tasks[prefix] = set(ids)
        blocks = re.split(r"(?m)^#{2,4}\s*((?:VK|CL)-\d{2})\b", text)
        for i in range(1, len(blocks), 2):
            tid = blocks[i]
            body = blocks[i + 1] if i + 1 < len(blocks) else ""
            miss = [k for k in REQ_KEYS if not _has(body, k)]
            if miss:
                add("警告", "任务块不完整", "%s %s 缺：%s" % (rel, tid, "、".join(miss)))
    for tid in sorted(set(TASK_ANY.findall(roadmap))):
        pre = tid.split("-")[0]
        if tid not in plan_tasks.get(pre, set()):
            add("严重", "任务缺定义", "ROADMAP 引用 %s，但 %s 轨任务分解未定义" % (tid, pre))
    stats.append("任务定义 VK %d / CL %d" % (len(plan_tasks.get("VK", set())), len(plan_tasks.get("CL", set()))))


def check_deliverables() -> None:
    for rel in DELIVERABLES:
        if not (DOCS / rel).exists():
            add("严重", "交付缺失", "docs/%s 不存在" % rel)
    if not any(DOCS.joinpath("_backup_2026-09-30", "d6-archive-2026-10-01").rglob("*.md")):
        add("严重", "交付缺失", "docs/_backup_2026-09-30/d6-archive-2026-10-01/ 下无归档文档")
    if not (ROOT / "_diag" / "crossref_check.md").exists():
        add("警告", "交付缺失", "_diag/crossref_check.md 首次运行将由本脚本生成")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    files = doc_list()
    link_total = check_links(files)
    check_pr()
    check_tasks()
    check_deliverables()
    severity = sorted({p[0] for p in problems})
    sev_err = sum(1 for p in problems if p[0] == "严重")

    lines = ["# T7 交叉引用校验报告", ""]
    lines.append("- 生成：%s" % __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"))
    lines.append("- 工具：`tools/crossref_check.py`")
    lines.append("- 扫描文档：%d 份（docs/ 下，排除 archive 与多语言目录）" % len(files))
    lines.append("- 检查 Markdown 链接：%d 条" % link_total)
    for s in stats:
        lines.append("- %s" % s)
    lines.append("- 严重问题：%d 项 / 警告：%d 项" % (sev_err, sum(1 for p in problems if p[0] == "警告")))
    lines.append("")
    if not problems:
        lines.append("## 结论：全部通过 ✅")
        lines.append("")
        lines.append("无死链、无孤儿编号、ROADMAP 任务均在规划文档中有定义且四要素齐全。")
    else:
        lines.append("## 问题明细")
        lines.append("")
        lines.append("| 级别 | 类别 | 说明 |")
        lines.append("|---|---|---|")
        for lv, cat, msg in problems:
            lines.append("| %s | %s | %s |" % (lv, cat, msg))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print("... 报告已写入 _diag/crossref_check.md")
    return 1 if sev_err else 0


if __name__ == "__main__":
    sys.exit(main())