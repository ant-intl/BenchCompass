"""
tools/wiki_ingest.py — CBP Bench v7 实验 Wiki 摄入工具

基于 Karpathy LLM Wiki 模式，将每轮迭代的 step7_summary.json 摄入到
wiki/ 目录，维护持久化的实验经验知识库，并生成供 Generator 注入的
结构化经验摘要（wiki/prompt_context.md）。

三层架构：
  sources/  → output/{exp_id}/iter*/step7_summary.json  (immutable)
  wiki/     → wiki/{findings,patterns,...}.md           (LLM-maintained)
  schema/   → wiki/WIKI_SCHEMA.md                       (rules)

Usage:
    # 摄入所有已有 iter
    python tools/wiki_ingest.py --exp v7-wf-0428 --all

    # 摄入指定 iter（新一轮结束后调用）
    python tools/wiki_ingest.py --exp v7-wf-0428 --iter 9

    # 仅刷新 prompt_context.md（不新建 finding 页）
    python tools/wiki_ingest.py --exp v7-wf-0428 --context-only

    # 输出 prompt_context 到 stdout（供外部脚本读取）
    python tools/wiki_ingest.py --exp v7-wf-0428 --print-context

集成到 run_v7.py（在每轮 step7 之后调用）:
    from tools.wiki_ingest import ingest_iter_to_wiki, get_wiki_prompt_context
    ...
    # 在 run_bank_and_analysis 之后
    ingest_iter_to_wiki(output_dir, iter_num)
    iter_lessons_list = [get_wiki_prompt_context(output_dir)]  # 替代 prev_lessons
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

# ─── 路径 ─────────────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent


# ─── 核心数据加载 ─────────────────────────────────────────────────────────────

def _load_iter_summaries(exp_dir: Path, up_to_iter: Optional[int] = None) -> list[dict]:
    summaries = []
    for p in sorted(exp_dir.glob("iter*/step7_summary.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            if up_to_iter is not None and s.get("iter_num", 0) > up_to_iter:
                continue
            summaries.append(s)
        except Exception:
            pass
    summaries.sort(key=lambda x: x.get("iter_num", 0))
    return summaries


def _load_single_summary(exp_dir: Path, iter_num: int) -> Optional[dict]:
    p = exp_dir / f"iter{iter_num}" / "step7_summary.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# ─── 累计 Pattern 统计 ────────────────────────────────────────────────────────

def _aggregate_patterns(all_summaries: list[dict]) -> dict[tuple, dict]:
    """
    聚合所有 iter 的 pattern_stats，返回以 (level, domain, recipe) 为 key 的累计统计。
    """
    agg: dict[tuple, dict] = {}
    for s in all_summaries:
        for ps in s.get("pattern_stats", []):
            key = (ps.get("level", "?"), ps.get("domain", "?"), ps.get("recipe", ""))
            if key not in agg:
                agg[key] = {
                    "level": ps.get("level"),
                    "domain": ps.get("domain"),
                    "recipe": ps.get("recipe", ""),
                    "count": 0,
                    "hard_count": 0,
                    "easy_count": 0,
                    "iters_seen": [],
                }
            agg[key]["count"] += ps.get("count", 0)
            agg[key]["hard_count"] += ps.get("hard_count", 0)
            agg[key]["easy_count"] += ps.get("easy_count", 0)
            agg[key]["iters_seen"].append(s.get("iter_num", "?"))
    # 计算 hard_rate
    for v in agg.values():
        v["hard_rate"] = v["hard_count"] / v["count"] if v["count"] > 0 else 0.0
    return agg


# ─── 页面生成函数 ─────────────────────────────────────────────────────────────

def _render_finding_page(s: dict, all_summaries: list[dict]) -> str:
    """生成 wiki/findings/iterN.md 的内容。"""
    n = s.get("iter_num", "?")
    lessons = s.get("iter_lessons", "(无经验记录)")
    pattern_stats = s.get("pattern_stats", [])
    recs = s.get("next_iter_recommendations", [])
    bank_snap = s.get("bank_snapshot", {})
    today = datetime.now().strftime("%Y-%m-%d")

    # Pattern 表格
    pattern_rows = ""
    for ps in sorted(pattern_stats, key=lambda x: -x.get("hard_rate", 0)):
        hr = ps.get("hard_rate", 0)
        hr_pct = f"{hr:.0%}"
        trend = "🔴" if hr < 0.3 else ("🟡" if hr < 0.6 else "🟢")
        pattern_rows += (
            f"| {ps.get('level')} | {ps.get('domain', '—')} | "
            f"{ps.get('recipe', '—') or '—'} | "
            f"{ps.get('count')} | {ps.get('hard_count')} | {hr_pct} {trend} |\n"
        )

    # 下轮建议
    rec_lines = ""
    for r in recs:
        action_cn = "✅ 维持" if r.get("action") == "maintain" else "⚠️ 加强攻击"
        rec_lines += f"- {action_cn} | {r.get('level')}/{r.get('domain', '—')}: {r.get('reason', '')}\n"
    if not rec_lines:
        rec_lines = "- (未生成建议)\n"

    # Bank 状态
    bank_rows = ""
    for k, v in sorted(bank_snap.items()):
        bank_rows += f"- **{k}**: {v}\n"

    # 过去几轮同配方的趋势（简单文字）
    # 找出本轮最高 hard_rate 的组合
    best_pattern = max(pattern_stats, key=lambda x: x.get("hard_rate", 0), default=None)
    worst_pattern = min(pattern_stats, key=lambda x: x.get("hard_rate", 0), default=None)

    insights = ""
    if best_pattern and best_pattern.get("hard_rate", 0) >= 0.6:
        insights += f"- 高效攻击：**{best_pattern['level']}/{best_pattern.get('recipe', best_pattern.get('domain', ''))}"
        insights += f"** Hard Rate={best_pattern['hard_rate']:.0%} → 参考 [[concepts/attack-recipes.md]]\n"
    if worst_pattern and worst_pattern.get("hard_rate", 1) < 0.3 and worst_pattern.get("count", 0) >= 2:
        insights += f"- 低效攻击：**{worst_pattern['level']}/{worst_pattern.get('recipe', worst_pattern.get('domain', ''))}"
        insights += f"** Hard Rate={worst_pattern['hard_rate']:.0%}，建议调整配方 → [[wiki/patterns.md]]\n"

    return f"""---
title: "Iter {n} 实验发现"
date: {today}
tags:
  - cbp-bench-v7
  - finding
iter: {n}
status: stable
---

# Iter {n} — {today}

## Pattern 统计（本轮）

| Level | Domain | Recipe | Count | Hard | Hard% |
|-------|--------|--------|-------|------|-------|
{pattern_rows}
## 本轮经验（LLM 生成）

{lessons}

## 关键洞察

{insights if insights else "- (无显著洞察)"}

## Bank 快照

{bank_rows}
## 下轮建议

{rec_lines}
---

相关页面：[[patterns.md]] | [[concepts/attack-recipes.md]] | [[concepts/levels.md]]
"""


def _render_patterns_page(all_summaries: list[dict]) -> str:
    """生成 wiki/patterns.md — 累计攻击模式效果表。"""
    agg = _aggregate_patterns(all_summaries)
    today = datetime.now().strftime("%Y-%m-%d")
    n_iters = len(all_summaries)

    # 按 hard_rate 降序排序
    sorted_patterns = sorted(agg.values(), key=lambda x: -x["hard_rate"])

    rows = ""
    for p in sorted_patterns:
        hr = p["hard_rate"]
        trend = "🔴" if hr < 0.3 else ("🟡" if hr < 0.6 else "🟢")
        iters_str = ",".join(str(i) for i in p["iters_seen"])
        rows += (
            f"| {p['level']} | {p['domain'] or '—'} | {p['recipe'] or '—'} | "
            f"{p['count']} | {p['hard_count']} | {hr:.0%} {trend} | iter {iters_str} |\n"
        )

    # 高效 / 低效摘要
    effective = [p for p in sorted_patterns if p["hard_rate"] >= 0.6 and p["count"] >= 2]
    ineffective = [p for p in sorted_patterns if p["hard_rate"] < 0.3 and p["count"] >= 2]

    eff_lines = "\n".join(
        f"- **{p['level']}/{p['recipe'] or p['domain']}**: {p['hard_rate']:.0%} ({p['count']}次)"
        for p in effective
    ) or "- (数据不足)"

    ineff_lines = "\n".join(
        f"- **{p['level']}/{p['recipe'] or p['domain']}**: {p['hard_rate']:.0%} ({p['count']}次)"
        for p in ineffective
    ) or "- (数据不足)"

    return f"""---
title: 累计攻击模式效果
date: {today}
tags:
  - cbp-bench-v7
  - pattern
status: stable
---

# 累计攻击模式效果表

基于 {n_iters} 轮迭代数据的汇总。Hard Rate ≥ 60% 🟢 | 30-60% 🟡 | < 30% 🔴

## 完整统计

| Level | Domain | Recipe | Count | Hard | Hard% | 出现 Iter |
|-------|--------|--------|-------|------|-------|----------|
{rows}
## 高效攻击组合（Hard Rate ≥ 60%，样本 ≥ 2）

{eff_lines}

## 低效攻击组合（Hard Rate < 30%，样本 ≥ 2）

{ineff_lines}

---

数据来源：`output/*/iter*/step7_summary.json`

相关页面：[[concepts/attack-recipes.md]] | [[concepts/levels.md]]
"""


def _render_prompt_context(all_summaries: list[dict], exp_id: str) -> str:
    """
    生成 wiki/prompt_context.md — 注入 Generator 的结构化经验摘要。

    设计原则：
    - 控制在 600-1000 字符（generator prompt 空间有限）
    - 结构化，便于 LLM 解读
    - 包含：高效攻击、失效攻击、最近经验、bank 状态
    """
    if not all_summaries:
        return "*(暂无实验数据)*\n"

    agg = _aggregate_patterns(all_summaries)
    n_iters = len(all_summaries)

    # 高效 / 低效（count >= 2）
    effective = sorted(
        [p for p in agg.values() if p["hard_rate"] >= 0.6 and p["count"] >= 2],
        key=lambda x: -x["hard_rate"]
    )[:4]
    ineffective = sorted(
        [p for p in agg.values() if p["hard_rate"] < 0.3 and p["count"] >= 2],
        key=lambda x: x["hard_rate"]
    )[:3]

    latest = all_summaries[-1]
    prev = all_summaries[-2] if len(all_summaries) >= 2 else None

    # 格式化
    eff_lines = "\n".join(
        f"  - {p['level']}/{p['recipe'] or p['domain']}: {p['hard_rate']:.0%} ({p['count']}次)"
        for p in effective
    ) or "  - (数据不足)"

    ineff_lines = "\n".join(
        f"  - {p['level']}/{p['recipe'] or p['domain']}: {p['hard_rate']:.0%} ({p['count']}次) ← 建议回避"
        for p in ineffective
    ) or "  - (数据不足)"

    # 最近 2 轮经验（截断到 200 字各）
    latest_lessons = (latest.get("iter_lessons") or "").strip()
    if len(latest_lessons) > 200:
        latest_lessons = latest_lessons[:197] + "..."

    prev_lessons = ""
    if prev:
        prev_lessons = (prev.get("iter_lessons") or "").strip()
        if len(prev_lessons) > 150:
            prev_lessons = prev_lessons[:147] + "..."

    # bank 状态（最新快照）
    bank_snap = latest.get("bank_snapshot", {})
    bank_lines = " | ".join(f"{k}:{v}" for k, v in sorted(bank_snap.items())) or "(空)"

    today = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""---
title: Generator 注入上下文
date: {today}
tags:
  - cbp-bench-v7
  - prompt_ctx
iter_range: 1~{n_iters}
exp_id: {exp_id}
status: stable
---

## 实验累计经验（{exp_id}，iter 1~{n_iters}）

### 高效攻击组合（Hard Rate ≥ 60%，优先选用）
{eff_lines}

### 低效攻击（Hard Rate < 30%，避免重复使用）
{ineff_lines}

### 最近经验（iter {latest.get("iter_num", "?")}）
{latest_lessons or "(无)"}
{f"### 上轮经验（iter {prev.get('iter_num', '?')}）{chr(10)}{prev_lessons}" if prev_lessons else ""}
### 当前 Bank
{bank_lines}
"""


def _render_index(wiki_dir: Path, exp_id: str) -> str:
    """生成 wiki/index.md。"""
    today = datetime.now().strftime("%Y-%m-%d")

    # 扫描 findings/
    finding_links = ""
    for p in sorted((wiki_dir / "findings").glob("iter*.md"), key=lambda x: x.name):
        finding_links += f"- [[findings/{p.name}]] — {p.stem.replace('iter', 'Iter ')} 发现\n"

    return f"""---
title: Wiki Index
date: {today}
tags:
  - cbp-bench-v7
  - meta
exp_id: {exp_id}
status: stable
---

# CBP Bench v7 Wiki Index

实验 ID：**{exp_id}** | 最后更新：{today}

## 热缓存（Generator 注入）

- [[prompt_context.md]] — 结构化经验摘要（注入 Generator Prompt）

## 实验数据

- [[patterns.md]] — 累计攻击模式效果统计

## 迭代发现

{finding_links if finding_links else "- (暂无)"}

## 概念参考

- [[concepts/attack-recipes.md]] — 配方 A~G 说明
- [[concepts/levels.md]] — L0~L4 及 V7Category 说明

## 元信息

- [[WIKI_SCHEMA.md]] — Wiki 规范与操作说明
- [[log.md]] — 操作日志
"""


def _append_log(wiki_dir: Path, entry: str) -> None:
    log_path = wiki_dir / "log.md"
    prefix = f"## [{datetime.now().strftime('%Y-%m-%d %H:%M')}]"
    line = f"{prefix} {entry}\n"
    if log_path.exists():
        log_path.write_text(log_path.read_text(encoding="utf-8") + line, encoding="utf-8")
    else:
        log_path.write_text(f"# Wiki 操作日志\n\n{line}", encoding="utf-8")


# ─── 主要操作函数 ─────────────────────────────────────────────────────────────


async def agent_lint_wiki(
    output_dir: Path,
    llm,  # LLMClient，避免循环 import 使用 Any 类型
    wiki_dir: Optional[Path] = None,
) -> str:
    """
    使用 LLM（analyst 角色）对 wiki 内容做语义质检，返回并写入 lint 报告。

    检查项：
    1. 经验描述是否具体可操作（避免"多尝试"等含糊表达）
    2. 有效/无效攻击总结有无矛盾
    3. prompt_context.md 对 Generator 的建议是否清晰不误导

    在 run_v7.py 中每 N 轮调用一次（config.wiki_lint_every_n_iters）。
    报告写入 wiki/agent_lint_report.md。
    """
    if wiki_dir is None:
        wiki_dir = _default_wiki_dir(output_dir)

    ctx_path = wiki_dir / "prompt_context.md"
    patterns_path = wiki_dir / "patterns.md"

    if not ctx_path.exists():
        return "[agent_lint] wiki 尚未初始化，跳过"

    ctx_text = ctx_path.read_text(encoding="utf-8")[:1500]
    patterns_text = patterns_path.read_text(encoding="utf-8")[:1200] if patterns_path.exists() else "(无)"

    prompt = f"""你是 CBP Bench 实验 wiki 质量审查员。请检查以下 wiki 内容，每点用1-2句简洁中文回答，总字数不超过 250 字。

## 待检查：wiki/prompt_context.md
{ctx_text}

## 待检查：wiki/patterns.md（节选）
{patterns_text}

请逐点检查：
1. **可操作性**：经验建议是否具体（指出某攻击配方或 Level），还是含糊（如"多尝试不同方法"）？
2. **一致性**：有效攻击和无效攻击的总结之间有无矛盾（例如同一配方被同时标记为有效和无效）？
3. **Generator 建议清晰度**：prompt_context 给 Generator 的指令是否清晰且不会引发歧义？

格式（请严格按此输出）：
问题1（可操作性）：...
问题2（一致性）：...
问题3（Generator建议）：...
总体评分（1-5）：X/5"""

    messages = [
        {"role": "system", "content": "你是严格的实验 wiki 质量检查员，只关注内容质量问题，不做无用夸奖。"},
        {"role": "user", "content": prompt},
    ]

    content, _ = await llm.chat(role="analyst", messages=messages, max_tokens=400)

    # 写入 lint 报告
    report_path = wiki_dir / "agent_lint_report.md"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    report = f"# Agent Lint Report\n\n_Generated: {timestamp}_\n\n{content}\n"
    report_path.write_text(report, encoding="utf-8")
    _append_log(wiki_dir, f"agent_lint | report written to {report_path.name}")

    return content


def _default_wiki_dir(output_dir: Path) -> Path:
    """wiki 默认路径：output/{exp_id}/wiki/（与实验绑定）。"""
    return output_dir / "wiki"


def lint_wiki(
    output_dir: Path,
    wiki_dir: Optional[Path] = None,
) -> list[str]:
    """
    检查 wiki 健康状态，返回 warnings 列表（空列表 = 全部通过）。

    检查项：
    1. prompt_context.md 长度 600-1200 chars（Generator prompt 空间）
    2. 每个 findings/iterN.md 对应的 iter 摘要文件存在
    3. patterns.md 已存在
    """
    if wiki_dir is None:
        wiki_dir = _default_wiki_dir(output_dir)
    warnings: list[str] = []

    # 1. prompt_context.md 长度
    ctx_path = wiki_dir / "prompt_context.md"
    if not ctx_path.exists():
        warnings.append("WARN: prompt_context.md 不存在，wiki 尚未初始化")
    else:
        ctx_len = len(ctx_path.read_text(encoding="utf-8"))
        if ctx_len < 200:
            warnings.append(f"WARN: prompt_context.md 太短 ({ctx_len} chars)，经验可能未正确聚合")
        elif ctx_len > 1500:
            warnings.append(f"WARN: prompt_context.md 过长 ({ctx_len} chars > 1500)，可能超出 Generator prompt 空间")

    # 2. finding 页面与 step7_summary.json 一致性
    if (wiki_dir / "findings").exists():
        for md_path in sorted((wiki_dir / "findings").glob("iter*.md")):
            iter_num = int(md_path.stem.replace("iter", ""))
            src = output_dir / f"iter{iter_num}" / "step7_summary.json"
            if not src.exists():
                warnings.append(f"WARN: {md_path.name} 存在但对应 step7_summary.json 缺失")

    # 3. patterns.md
    if not (wiki_dir / "patterns.md").exists():
        warnings.append("WARN: patterns.md 不存在")

    return warnings


def ingest_iter_to_wiki(
    output_dir: Path,
    iter_num: int,
    wiki_dir: Optional[Path] = None,
) -> None:
    """
    摄入单个 iter 的 step7_summary.json 到 wiki。

    Args:
        output_dir: 实验 output 目录，e.g. output/v7-wf-0428
        iter_num:   要摄入的 iter 编号
        wiki_dir:   wiki 目录（默认为 output_dir/wiki/）
    """
    exp_id = output_dir.name
    if wiki_dir is None:
        wiki_dir = _default_wiki_dir(output_dir)

    wiki_dir.mkdir(parents=True, exist_ok=True)
    (wiki_dir / "findings").mkdir(exist_ok=True)
    (wiki_dir / "concepts").mkdir(exist_ok=True)

    single = _load_single_summary(output_dir, iter_num)
    if single is None:
        print(f"[wiki_ingest] No step7_summary.json for iter{iter_num} in {output_dir}")
        return

    all_summaries = _load_iter_summaries(output_dir, up_to_iter=iter_num)

    # 1. Finding 页面
    finding_path = wiki_dir / "findings" / f"iter{iter_num}.md"
    finding_path.write_text(_render_finding_page(single, all_summaries), encoding="utf-8")
    print(f"[wiki_ingest] Written: {finding_path.relative_to(_ROOT)}")

    # 2. Patterns 页（累计）
    patterns_path = wiki_dir / "patterns.md"
    patterns_path.write_text(_render_patterns_page(all_summaries), encoding="utf-8")
    print(f"[wiki_ingest] Updated: {patterns_path.relative_to(_ROOT)}")

    # 3. Prompt context（热缓存）
    ctx_path = wiki_dir / "prompt_context.md"
    ctx_path.write_text(_render_prompt_context(all_summaries, exp_id), encoding="utf-8")
    print(f"[wiki_ingest] Updated: {ctx_path.relative_to(_ROOT)}")

    # 4. Index
    index_path = wiki_dir / "index.md"
    index_path.write_text(_render_index(wiki_dir, exp_id), encoding="utf-8")
    print(f"[wiki_ingest] Updated: {index_path.relative_to(_ROOT)}")

    # 5. Log
    n_patterns = len(single.get("pattern_stats", []))
    _append_log(wiki_dir, f"ingest | iter{iter_num} | {n_patterns} patterns | exp={exp_id}")
    print(f"[wiki_ingest] Log appended: iter{iter_num}")


def ingest_all_to_wiki(
    output_dir: Path,
    wiki_dir: Optional[Path] = None,
) -> None:
    """摄入所有已有 iter 的 summaries。"""
    all_summaries = _load_iter_summaries(output_dir)
    if not all_summaries:
        print(f"[wiki_ingest] No iter summaries found in {output_dir}")
        return
    for s in all_summaries:
        ingest_iter_to_wiki(output_dir, s["iter_num"], wiki_dir)


def get_wiki_prompt_context(output_dir: Path, wiki_dir: Optional[Path] = None) -> str:
    """
    读取 wiki/prompt_context.md 并返回纯文本（用于 Generator 注入）。
    供 run_v7.py 调用替代 prev_lessons。
    """
    if wiki_dir is None:
        wiki_dir = _default_wiki_dir(output_dir)
    ctx_path = wiki_dir / "prompt_context.md"
    if not ctx_path.exists():
        return ""
    content = ctx_path.read_text(encoding="utf-8")
    # 去掉 frontmatter（--- ... ---）
    lines = content.splitlines()
    if lines and lines[0].strip() == "---":
        try:
            end_idx = lines.index("---", 1)
            content = "\n".join(lines[end_idx + 1:]).strip()
        except ValueError:
            pass
    return content


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="CBP Bench v7 Wiki Ingest Tool")
    parser.add_argument("--exp", required=True, help="exp_id, e.g. v7-wf-0428")
    parser.add_argument("--iter", type=int, help="摄入指定 iter（与 --all 互斥）")
    parser.add_argument("--all", action="store_true", help="摄入全部已有 iter")
    parser.add_argument("--context-only", action="store_true",
                        help="仅重建 prompt_context.md（不新建 finding 页）")
    parser.add_argument("--print-context", action="store_true",
                        help="打印 prompt_context.md 到 stdout")
    parser.add_argument("--lint", action="store_true", help="脚本检查 wiki 健康状态（无 LLM）")
    parser.add_argument("--agent-lint", action="store_true", help="使用 LLM（analyst）做 wiki 语义质检")
    parser.add_argument("--api-config", help="--agent-lint 时指定 experiment yaml（读取 analyst API 配置）")
    parser.add_argument("--wiki-dir", help="wiki 目录路径（默认 output/{exp}/wiki/）")
    args = parser.parse_args()

    output_dir = _ROOT / "output" / args.exp
    if not output_dir.exists():
        print(f"Error: experiment directory not found: {output_dir}", file=sys.stderr)
        sys.exit(1)

    wiki_dir = Path(args.wiki_dir) if args.wiki_dir else None

    if args.lint:
        warns = lint_wiki(output_dir, wiki_dir)
        if warns:
            for w in warns:
                print(w)
            sys.exit(1)
        else:
            print("[wiki_ingest] lint OK")
        return

    if args.agent_lint:
        import asyncio
        cfg_path = args.api_config or str(_ROOT / "config" / "experiment.yaml")
        try:
            from engine.config_loader import load_config
            from engine.llm_client import LLMClient
        except ImportError:
            print("Error: engine/ not found in sys.path. Run from cbp-Bench-design-v7/ root.", file=sys.stderr)
            sys.exit(1)
        cfg = load_config(cfg_path)
        llm = LLMClient(cfg.apis, cfg.api_prices)
        result = asyncio.run(agent_lint_wiki(output_dir, llm, wiki_dir))
        print(result)
        return

    if args.print_context:
        print(get_wiki_prompt_context(output_dir, wiki_dir))
        return

    if args.context_only:
        # 只重建 prompt_context.md 和 patterns.md
        _wiki = wiki_dir or _default_wiki_dir(output_dir)
        all_summaries = _load_iter_summaries(output_dir)
        exp_id = output_dir.name
        (_wiki / "prompt_context.md").write_text(
            _render_prompt_context(all_summaries, exp_id), encoding="utf-8"
        )
        (_wiki / "patterns.md").write_text(
            _render_patterns_page(all_summaries), encoding="utf-8"
        )
        print(f"[wiki_ingest] Rebuilt prompt_context.md and patterns.md")
        return

    if args.all:
        ingest_all_to_wiki(output_dir, wiki_dir)
    elif args.iter is not None:
        ingest_iter_to_wiki(output_dir, args.iter, wiki_dir)
    else:
        # 默认：摄入最新可用的 iter
        all_summaries = _load_iter_summaries(output_dir)
        if all_summaries:
            latest_iter = all_summaries[-1]["iter_num"]
            ingest_iter_to_wiki(output_dir, latest_iter, wiki_dir)
        else:
            print("[wiki_ingest] No summaries found", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
