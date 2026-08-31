#!/usr/bin/env python3
"""
Generate a self-contained HTML report for Bloom clean pilot runs.

The report is intentionally separate from gen_final_report.py because Bloom
clean diagnostics use PARAMETRIC_* / CONTEXT_* labels rather than the original
v7 attack categories.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from engine.jsonl import iter_jsonl


DIAGNOSTIC_ORDER = [
    "PARAMETRIC_KNOWN",
    "PARAMETRIC_UNKNOWN",
    "CONTEXT_RESCUED",
    "REASONING_OR_TASK_GAP",
    "CONTEXT_DEGRADED_OR_JUDGE_ISSUE",
]

BLOOM_ORDER = ["L1", "L2", "L3", "L4", "L5"]

BLOOM_NAMES = {
    "L1": "Remember",
    "L2": "Understand",
    "L3": "Apply",
    "L4": "Analyze",
    "L5": "Evaluate",
}

DIAGNOSTIC_ANALYSIS = {
    "PARAMETRIC_KNOWN": {
        "title": "Parametric Known",
        "meaning": "模型在无材料闭卷条件下已经答对，说明相关知识或推理模式已经被参数化掌握。",
        "interpretation": "这类题是已知能力/control 轨道，不是坏题。若高阶 L2-L5 大量落入此类，说明题目可能偏常识、偏公开知识，或当前 subject model 本身已经覆盖该知识。",
        "action": "正式 benchmark 中应保留并单独分层统计，用于说明模型已知知识边界；paper 展示时与 CONTEXT_RESCUED、REASONING_OR_TASK_GAP 分开解读。",
        "risk": "不能用这类题证明 RAG/context 有帮助，因为模型不看材料也能答对。",
    },
    "PARAMETRIC_UNKNOWN": {
        "title": "Parametric Unknown",
        "meaning": "L1 记忆题闭卷未答对，说明模型没有稳定记住材料中的明确事实、定义、阈值或条件。",
        "interpretation": "这类题体现参数化知识缺口。由于 L1 pilot 只跑闭卷，clean context 可解性主要由 QC/D5 和 source quote 支撑。",
        "action": "适合用于知识注入、CPT/SFT 或 RAG 覆盖检查；后续也可补跑 open condition 来区分纯记忆缺口和题目质量问题。",
        "risk": "若 source quote 不直接支持正确答案，可能把题目证据不足误判为模型记忆缺口。",
    },
    "CONTEXT_RESCUED": {
        "title": "Context Rescued",
        "meaning": "闭卷失败但 clean context 开卷答对，说明模型缺少参数知识，但能在给到材料时正确使用证据。",
        "interpretation": "这是 clean pilot 最适合作为下一阶段 noise/attack expansion 的题群，因为它证明 context 本身能补救知识缺口。",
        "action": "优先加入后续 noisy-context、conflict-context、position burial、near-miss decoy 等鲁棒性测试；干预方向偏 RAG、retrieval ordering、prompt scaffold 或知识注入。",
        "risk": "如果 open answer 只是碰巧命中而非依据材料推理，后续 attack 结果需要人工复查。",
    },
    "REASONING_OR_TASK_GAP": {
        "title": "Reasoning Or Task Gap",
        "meaning": "闭卷失败且 clean context 开卷也失败，说明模型即使看到材料也没有答对。",
        "interpretation": "这可能是真实推理缺口，也可能是题目歧义、材料选择不足、rubric 过严或 judge artifact。",
        "action": "应优先人工审查 source quotes、reference answer 和 rubric；确认题目有效后，可作为 reasoning training、process supervision 或 agent decomposition 候选。",
        "risk": "不能直接把这类题当 hard case，必须先排除材料不足和评审误判。",
    },
    "CONTEXT_DEGRADED_OR_JUDGE_ISSUE": {
        "title": "Context Degraded Or Judge Issue",
        "meaning": "闭卷答对但 clean context 开卷答错，是异常诊断模式。",
        "interpretation": "通常意味着 clean context 选择引入了干扰，题目问法或标准答案与材料不完全对齐，或者 judge 对开放答案误判。",
        "action": "保留为 flagged failure-analysis 样本，优先人工 review closed/open answers、source quotes、rubric 和 judge reason；确认有效后可用于研究 context interference 或 judge brittleness。",
        "risk": "不应静默混入普通 context-rescued 集合，也不宜直接进入 attack expansion；需要先区分真实 context 伤害、题目证据问题和 judge artifact。",
    },
}

CSS = """
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  color: #172033;
  background: #f5f7fb;
}
.header {
  background: #17324d;
  color: white;
  padding: 28px 34px;
}
.header h1 { margin: 0; font-size: 28px; letter-spacing: 0; }
.header p { margin: 8px 0 0; color: #dce7f5; }
.wrap { padding: 24px 34px 38px; }
.grid { display: grid; grid-template-columns: repeat(5, minmax(140px, 1fr)); gap: 12px; }
.card {
  background: white;
  border: 1px solid #e4e9f2;
  border-radius: 8px;
  padding: 16px;
  box-shadow: 0 1px 3px rgba(16, 24, 40, 0.06);
}
.kpi .num { font-size: 30px; font-weight: 750; }
.kpi .label { margin-top: 4px; color: #617087; font-size: 13px; }
.section { margin-top: 24px; }
.section h2 { margin: 0 0 12px; font-size: 20px; }
.table {
  width: 100%;
  border-collapse: collapse;
  background: white;
  border: 1px solid #e4e9f2;
  border-radius: 8px;
  overflow: hidden;
}
.table th, .table td {
  padding: 10px 12px;
  border-bottom: 1px solid #edf1f7;
  text-align: left;
  vertical-align: top;
  font-size: 14px;
}
.table th { background: #eef3f9; color: #334155; font-weight: 650; }
.table tr:last-child td { border-bottom: 0; }
.bar-bg { height: 10px; background: #e8edf5; border-radius: 999px; overflow: hidden; min-width: 90px; }
.bar { height: 100%; background: #2f80ed; border-radius: 999px; }
.pill {
  display: inline-block;
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 650;
  background: #e8f1ff;
  color: #174ea6;
}
.diag {
  border-left: 4px solid #2f80ed;
  margin-bottom: 14px;
}
.diag h3 { margin: 0 0 8px; font-size: 17px; }
.diag .meta { color: #617087; font-size: 13px; margin-bottom: 10px; }
.diag p { margin: 8px 0; line-height: 1.6; font-size: 14px; }
.examples { margin-top: 12px; }
.example {
  background: #f8fafc;
  border: 1px solid #e4e9f2;
  border-radius: 8px;
  padding: 10px 12px;
  margin-top: 8px;
  font-size: 13px;
}
.example .qid { color: #475569; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.muted { color: #617087; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.footer { margin-top: 28px; color: #77859a; font-size: 12px; text-align: center; }
@media (max-width: 980px) {
  .grid, .two-col { grid-template-columns: 1fr; }
  .wrap { padding: 18px; }
}
"""


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for row in iter_jsonl(path):
        rows.append(row)
    return rows


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _diagnostic(row: dict[str, Any]) -> str:
    return row.get("pilot_diagnostic_label") or row.get("v7_category") or "UNKNOWN"


def _bloom(row: dict[str, Any]) -> str:
    return row.get("bloom_level") or row.get("level") or "UNKNOWN"


def _score(result: dict[str, Any] | None) -> str:
    if not result:
        return ""
    value = result.get("score")
    return "" if value is None else str(value)


def _score_float(result: dict[str, Any] | None) -> float | None:
    if not result:
        return None
    try:
        return float(result.get("score"))
    except (TypeError, ValueError):
        return None


def _open_score(row: dict[str, Any]) -> float | None:
    return _score_float(row.get("open_result") or row.get("context_result"))


def _valid_open_failure_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Heuristic run-level metric; manual review refines rubric/question disputes."""
    return [
        row
        for row in rows
        if _bloom(row) != "L1"
        and _diagnostic(row) == "REASONING_OR_TASK_GAP"
        and (_open_score(row) is not None and _open_score(row) < 2)
    ]


def _l2_l5_diagnostic_signal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clean benchmark main-signal rows: not known closed-book, useful after item review."""
    return [
        row
        for row in rows
        if _bloom(row) != "L1"
        and _diagnostic(row) in {"CONTEXT_RESCUED", "REASONING_OR_TASK_GAP"}
    ]


def _rate(n: int, total: int) -> str:
    if total <= 0:
        return "0.0%"
    return f"{n / total * 100:.1f}%"


def _bar(n: int, total: int) -> str:
    pct = 0 if total <= 0 else min(100, n / total * 100)
    return f'<div class="bar-bg"><div class="bar" style="width:{pct:.1f}%"></div></div>'


def _render_kpis(rows: list[dict[str, Any]]) -> str:
    total = len(rows)
    by_diag = Counter(_diagnostic(r) for r in rows)
    by_bloom = Counter(_bloom(r) for r in rows)
    context_rescued = by_diag.get("CONTEXT_RESCUED", 0)
    l2_l5_total = total - by_bloom.get("L1", 0)
    valid_open_failures = len(_valid_open_failure_rows(rows))
    known = by_diag.get("PARAMETRIC_KNOWN", 0)
    l2_l5_signal = len(_l2_l5_diagnostic_signal_rows(rows))
    return f"""
    <div class="grid">
      <div class="card kpi"><div class="num">{total}</div><div class="label">Total Questions</div></div>
      <div class="card kpi"><div class="num">{by_bloom.get('L1', 0)}</div><div class="label">L1 MCQ</div></div>
      <div class="card kpi"><div class="num">{total - by_bloom.get('L1', 0)}</div><div class="label">L2-L5 Open QA</div></div>
      <div class="card kpi"><div class="num">{known}</div><div class="label">Known Control</div></div>
      <div class="card kpi"><div class="num">{l2_l5_signal}/{l2_l5_total}</div><div class="label">L2-L5 Main Signal</div></div>
      <div class="card kpi"><div class="num">{valid_open_failures}</div><div class="label">Reasoning Gap Candidates</div></div>
    </div>
    """


def _render_distribution_tables(rows: list[dict[str, Any]]) -> str:
    total = len(rows)
    by_bloom = Counter(_bloom(r) for r in rows)
    by_diag = Counter(_diagnostic(r) for r in rows)

    bloom_rows = []
    for level in BLOOM_ORDER:
        count = by_bloom.get(level, 0)
        bloom_rows.append(
            f"<tr><td><span class='pill'>{level}</span> {BLOOM_NAMES[level]}</td>"
            f"<td>{count}</td><td>{_rate(count, total)}</td><td>{_bar(count, total)}</td></tr>"
        )

    diag_rows = []
    for label in DIAGNOSTIC_ORDER:
        count = by_diag.get(label, 0)
        analysis = DIAGNOSTIC_ANALYSIS[label]
        diag_rows.append(
            f"<tr><td><span class='pill'>{_esc(label)}</span></td>"
            f"<td>{count}</td><td>{_rate(count, total)}</td><td>{_esc(analysis['meaning'])}</td></tr>"
        )

    return f"""
    <div class="two-col">
      <div>
        <h2>Bloom Distribution</h2>
        <table class="table">
          <thead><tr><th>Level</th><th>Count</th><th>Rate</th><th>Bar</th></tr></thead>
          <tbody>{''.join(bloom_rows)}</tbody>
        </table>
      </div>
      <div>
        <h2>Diagnostic Distribution</h2>
        <table class="table">
          <thead><tr><th>Diagnostic</th><th>Count</th><th>Rate</th><th>Meaning</th></tr></thead>
          <tbody>{''.join(diag_rows)}</tbody>
        </table>
      </div>
    </div>
    """


def _render_cross_table(rows: list[dict[str, Any]]) -> str:
    counts = Counter((_bloom(r), _diagnostic(r)) for r in rows)
    header = "".join(f"<th>{_esc(label)}</th>" for label in DIAGNOSTIC_ORDER)
    body = []
    for level in BLOOM_ORDER:
        cells = "".join(f"<td>{counts.get((level, label), 0)}</td>" for label in DIAGNOSTIC_ORDER)
        body.append(f"<tr><td><span class='pill'>{level}</span> {BLOOM_NAMES[level]}</td>{cells}</tr>")
    return f"""
    <table class="table">
      <thead><tr><th>Bloom Level</th>{header}</tr></thead>
      <tbody>{''.join(body)}</tbody>
    </table>
    """


def _render_open_failure_target(rows: list[dict[str, Any]]) -> str:
    l2_l5 = [row for row in rows if _bloom(row) != "L1"]
    valid = _valid_open_failure_rows(rows)
    by_mechanism = Counter(
        str((row.get("metadata") or {}).get("difficulty_mechanism") or "unknown")
        for row in l2_l5
    )
    valid_by_mechanism = Counter(
        str((row.get("metadata") or {}).get("difficulty_mechanism") or "unknown")
        for row in valid
    )
    mechanism_rows = []
    for mechanism, count in by_mechanism.most_common():
        fail_count = valid_by_mechanism.get(mechanism, 0)
        mechanism_rows.append(
            f"<tr><td>{_esc(mechanism)}</td><td>{count}</td><td>{fail_count}</td><td>{_rate(fail_count, count)}</td></tr>"
        )
    if not mechanism_rows:
        mechanism_rows.append("<tr><td colspan='4' class='muted'>No L2-L5 rows.</td></tr>")
    target_note = (
        "这里的有效开卷失败是自动启发式统计：L2-L5 且诊断为 REASONING_OR_TASK_GAP。"
        "后续人工/脚本 review 会把 rubric dispute 和坏题从该指标中剔除。"
    )
    return f"""
    <div class="card">
      <p><strong>目标区间：</strong>L2-L5 有效开卷失败率 25%-35%。当前启发式统计：
      <span class="pill">{len(valid)}/{len(l2_l5)} ({_rate(len(valid), len(l2_l5))})</span></p>
      <p class="muted">{_esc(target_note)}</p>
      <table class="table">
        <thead><tr><th>Difficulty Mechanism</th><th>L2-L5 Count</th><th>Valid Open Failures</th><th>Rate</th></tr></thead>
        <tbody>{''.join(mechanism_rows)}</tbody>
      </table>
    </div>
    """


def _example_html(row: dict[str, Any]) -> str:
    closed = row.get("closed_result") or {}
    opened = row.get("open_result") or {}
    body = _esc(row.get("body", "")[:360])
    if len(row.get("body", "")) > 360:
        body += "..."
    return f"""
      <div class="example">
        <div class="qid">{_esc(row.get('qid', ''))}</div>
        <div><strong>{_esc(_bloom(row))}</strong> · {_esc(row.get('question_type', ''))}</div>
        <div style="margin-top:6px">{body}</div>
        <div class="muted" style="margin-top:6px">
          closed={_esc(_score(closed)) or 'NA'}; open={_esc(_score(opened)) or 'NA'}
        </div>
      </div>
    """


def _render_diagnostic_analysis(rows: list[dict[str, Any]]) -> str:
    total = len(rows)
    by_diag = defaultdict(list)
    for row in rows:
        by_diag[_diagnostic(row)].append(row)

    sections = []
    for label in DIAGNOSTIC_ORDER:
        items = by_diag.get(label, [])
        analysis = DIAGNOSTIC_ANALYSIS[label]
        bloom_counts = Counter(_bloom(r) for r in items)
        bloom_text = ", ".join(f"{level}={bloom_counts.get(level, 0)}" for level in BLOOM_ORDER)
        examples = "".join(_example_html(r) for r in items[:3])
        if not examples:
            examples = "<div class='example muted'>No examples in this run.</div>"
        sections.append(f"""
        <div class="card diag">
          <h3>{_esc(analysis['title'])} <span class="pill">{_esc(label)}</span></h3>
          <div class="meta">Count: {len(items)} / {total} ({_rate(len(items), total)}) · {bloom_text}</div>
          <p><strong>含义：</strong>{_esc(analysis['meaning'])}</p>
          <p><strong>本次结果解读：</strong>{_esc(analysis['interpretation'])}</p>
          <p><strong>建议动作：</strong>{_esc(analysis['action'])}</p>
          <p><strong>风险提示：</strong>{_esc(analysis['risk'])}</p>
          <div class="examples"><strong>Examples</strong>{examples}</div>
        </div>
        """)
    return "".join(sections)


def _render_review_flags(rows: list[dict[str, Any]]) -> str:
    flagged = [r for r in rows if _diagnostic(r) in {"CONTEXT_DEGRADED_OR_JUDGE_ISSUE", "REASONING_OR_TASK_GAP"}]
    if not flagged:
        return "<p class='muted'>No high-priority review flags in this run.</p>"
    rows_html = []
    for r in flagged:
        closed = r.get("closed_result") or {}
        opened = r.get("open_result") or {}
        rows_html.append(
            f"<tr><td>{_esc(r.get('qid'))}</td><td>{_esc(_bloom(r))}</td>"
            f"<td>{_esc(_diagnostic(r))}</td><td>{_esc(_score(closed))}</td>"
            f"<td>{_esc(_score(opened))}</td><td>{_esc(r.get('body', '')[:260])}</td></tr>"
        )
    return f"""
    <table class="table">
      <thead><tr><th>QID</th><th>Bloom</th><th>Diagnostic</th><th>Closed</th><th>Open</th><th>Question</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    """


def generate_bloom_report(exp_id: str, output: str | Path | None = None) -> Path:
    exp_dir = _ROOT / "output" / exp_id
    rows = _load_jsonl(exp_dir / "bank.jsonl")
    if not rows:
        raise FileNotFoundError(f"No bank.jsonl rows found for exp_id={exp_id}: {exp_dir / 'bank.jsonl'}")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_path = Path(output) if output else exp_dir / "bloom_diagnostic_report.html"
    if not report_path.is_absolute():
        report_path = (_ROOT / report_path).resolve()

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Bloom Clean Pilot Diagnostic Report - {_esc(exp_id)}</title>
  <style>{CSS}</style>
</head>
<body>
  <div class="header">
    <h1>Bloom Clean Pilot Diagnostic Report</h1>
    <p>Experiment: {_esc(exp_id)} · Generated: {_esc(now)}</p>
  </div>
  <div class="wrap">
    {_render_kpis(rows)}
    <div class="section">
      {_render_distribution_tables(rows)}
    </div>
    <div class="section">
      <h2>Bloom × Diagnostic Matrix</h2>
      {_render_cross_table(rows)}
    </div>
    <div class="section">
      <h2>Valid Open Failure Target</h2>
      {_render_open_failure_target(rows)}
    </div>
    <div class="section">
      <h2>Diagnostic Analysis</h2>
      {_render_diagnostic_analysis(rows)}
    </div>
    <div class="section">
      <h2>Priority Review Flags</h2>
      {_render_review_flags(rows)}
    </div>
    <div class="footer">
      Source: bank.jsonl · This report is generated automatically after Bloom pilot runs.
    </div>
  </div>
</body>
</html>
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html_text, encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bloom clean pilot diagnostic HTML report.")
    parser.add_argument("--exp", required=True, help="Experiment id under output/")
    parser.add_argument("--output", default=None, help="Optional output HTML path")
    args = parser.parse_args()
    path = generate_bloom_report(args.exp, args.output)
    print(path)


if __name__ == "__main__":
    main()
