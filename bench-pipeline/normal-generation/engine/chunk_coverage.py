"""
engine/chunk_coverage.py — coverage accounting for chunk-first dataset generation.

Coverage is intentionally split into:
- primary coverage: a chunk was the main slot target.
- support coverage: a chunk appeared in the Evidence Pack for another slot.
- any coverage: primary or support.

For benchmark construction, primary coverage is the strict signal; support
coverage is useful but should not silently replace primary coverage.
"""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Any

from .models import KnowledgeChunk, Slot


def slot_primary_chunk_id(slot: Slot) -> str:
    pack = (slot.blueprint or {}).get("evidence_pack", {}) if isinstance(slot.blueprint, dict) else {}
    if isinstance(pack, dict):
        primary = str(pack.get("primary_chunk_id") or "").strip()
        if primary:
            return primary
    return slot.chunk_id


def slot_support_chunk_ids(slot: Slot) -> list[str]:
    pack = (slot.blueprint or {}).get("evidence_pack", {}) if isinstance(slot.blueprint, dict) else {}
    items = pack.get("context_chunks") if isinstance(pack, dict) else []
    support: list[str] = []
    if not isinstance(items, list):
        return support
    primary_id = slot_primary_chunk_id(slot)
    for item in items:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("chunk_id") or "").strip()
        if cid and cid != primary_id and cid not in support:
            support.append(cid)
    return support


def slot_any_chunk_ids(slot: Slot) -> list[str]:
    ids = [slot_primary_chunk_id(slot)]
    for cid in slot_support_chunk_ids(slot):
        if cid not in ids:
            ids.append(cid)
    return [cid for cid in ids if cid]


def coverage_counts(slots: Iterable[Slot]) -> dict[str, Counter[str]]:
    primary: Counter[str] = Counter()
    support: Counter[str] = Counter()
    any_counts: Counter[str] = Counter()
    for slot in slots:
        primary_id = slot_primary_chunk_id(slot)
        if primary_id:
            primary[primary_id] += 1
            any_counts[primary_id] += 1
        for cid in slot_support_chunk_ids(slot):
            support[cid] += 1
            any_counts[cid] += 1
    return {"primary": primary, "support": support, "any": any_counts}


def coverage_summary(chunks: list[KnowledgeChunk], slots: Iterable[Slot]) -> dict[str, Any]:
    slot_list = list(slots)
    counts = coverage_counts(slot_list)
    all_chunk_ids = [c.chunk_id for c in chunks]
    total = len(all_chunk_ids)
    primary_covered = {cid for cid in all_chunk_ids if counts["primary"].get(cid, 0) > 0}
    support_covered = {cid for cid in all_chunk_ids if counts["support"].get(cid, 0) > 0}
    any_covered = {cid for cid in all_chunk_ids if counts["any"].get(cid, 0) > 0}

    def _pct(n: int) -> float:
        return round(n / total, 4) if total else 0.0

    level_counts = Counter(getattr(slot, "bloom_level", "") or slot.level for slot in slot_list)
    scenario_counts = Counter(
        ((slot.blueprint or {}).get("scenario_frame", {}) or {}).get("scenario_id", "")
        for slot in slot_list
    )
    scenario_counts.pop("", None)

    return {
        "total_chunks": total,
        "total_slots": len(slot_list),
        "primary_covered_chunks": len(primary_covered),
        "support_covered_chunks": len(support_covered),
        "any_covered_chunks": len(any_covered),
        "primary_coverage_rate": _pct(len(primary_covered)),
        "support_coverage_rate": _pct(len(support_covered)),
        "any_coverage_rate": _pct(len(any_covered)),
        "uncovered_primary_chunk_ids": [cid for cid in all_chunk_ids if cid not in primary_covered],
        "uncovered_any_chunk_ids": [cid for cid in all_chunk_ids if cid not in any_covered],
        "level_counts": dict(level_counts),
        "scenario_counts": dict(scenario_counts),
        "primary_usage_counts": dict(counts["primary"]),
        "support_usage_counts": dict(counts["support"]),
        "any_usage_counts": dict(counts["any"]),
    }


def save_coverage_report(
    chunks: list[KnowledgeChunk],
    current_slots: list[Slot],
    iter_dir: Path,
    historical_slots: Iterable[Slot] | None = None,
) -> dict[str, Any]:
    """Save current-iter and cumulative chunk coverage reports."""
    iter_dir.mkdir(parents=True, exist_ok=True)
    historical = list(historical_slots or [])
    current = coverage_summary(chunks, current_slots)
    cumulative = coverage_summary(chunks, [*historical, *current_slots])
    report = {
        "current_iter": current,
        "cumulative": cumulative,
        "notes": [
            "primary_coverage means the chunk was the main slot target",
            "support_coverage means the chunk appeared in an Evidence Pack",
            "strict full-corpus coverage should use primary_coverage unless manually overridden",
        ],
    }
    json_path = iter_dir / "chunk_coverage.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_html_report(report, iter_dir / "chunk_coverage.html")
    return report


def _question_from_obj(obj: Any) -> Any:
    if isinstance(obj, dict) and isinstance(obj.get("question"), dict):
        return obj["question"]
    return getattr(obj, "question", obj)


def _field(obj: Any, name: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _question_source_ids(question: Any, slot_to_chunk_id: dict[str, str] | None = None) -> list[str]:
    ids = [str(cid).strip() for cid in (_field(question, "source_chunk_ids", None) or []) if str(cid).strip()]
    if not ids and slot_to_chunk_id:
        slot_id = str(_field(question, "slot_id", "") or "").strip()
        fallback = str(slot_to_chunk_id.get(slot_id, "") or "").strip()
        if fallback:
            ids = [fallback]
    deduped: list[str] = []
    for cid in ids:
        if cid not in deduped:
            deduped.append(cid)
    return deduped


def final_bank_coverage_summary(
    chunks: list[KnowledgeChunk],
    bank_entries_or_questions: Iterable[Any],
    slot_to_chunk_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Coverage summary for final kept questions only.

    Unlike slot coverage, this intentionally ignores candidates that were
    generated, QCed, or validated but not kept in the final bank.
    """
    items = list(bank_entries_or_questions)
    all_chunk_ids = [c.chunk_id for c in chunks]
    total = len(all_chunk_ids)
    primary_counts: Counter[str] = Counter()
    any_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    diagnostic_counts: Counter[str] = Counter()

    for item in items:
        question = _question_from_obj(item)
        source_ids = _question_source_ids(question, slot_to_chunk_id=slot_to_chunk_id)
        if source_ids:
            primary_counts[source_ids[0]] += 1
        for cid in source_ids:
            any_counts[cid] += 1
        level = _field(question, "bloom_level", "") or _field(question, "level", "") or "UNKNOWN"
        level_counts[level] += 1
        diagnostic = (
            _field(question, "pilot_diagnostic_label", "")
            or _field(question, "final_category", "")
            or _field(question, "v7_category", "")
            or _field(item, "category", "")
            or "UNKNOWN"
        )
        diagnostic_counts[str(diagnostic)] += 1

    primary_covered = {cid for cid in all_chunk_ids if primary_counts.get(cid, 0) > 0}
    any_covered = {cid for cid in all_chunk_ids if any_counts.get(cid, 0) > 0}

    def _pct(n: int) -> float:
        return round(n / total, 4) if total else 0.0

    return {
        "total_chunks": total,
        "total_final_questions": len(items),
        "primary_covered_chunks": len(primary_covered),
        "any_covered_chunks": len(any_covered),
        "primary_coverage_rate": _pct(len(primary_covered)),
        "any_coverage_rate": _pct(len(any_covered)),
        "uncovered_primary_chunk_ids": [cid for cid in all_chunk_ids if cid not in primary_covered],
        "uncovered_any_chunk_ids": [cid for cid in all_chunk_ids if cid not in any_covered],
        "level_counts": dict(level_counts),
        "diagnostic_counts": dict(diagnostic_counts),
        "primary_usage_counts": dict(primary_counts),
        "any_usage_counts": dict(any_counts),
    }


def save_final_bank_coverage_report(
    chunks: list[KnowledgeChunk],
    bank_entries_or_questions: Iterable[Any],
    iter_dir: Path,
    slot_to_chunk_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    iter_dir.mkdir(parents=True, exist_ok=True)
    summary = final_bank_coverage_summary(
        chunks,
        bank_entries_or_questions,
        slot_to_chunk_id=slot_to_chunk_id,
    )
    report = {
        "final_bank": summary,
        "notes": [
            "This report counts only questions kept in the final bank.",
            "Generated or QC-passed candidates that were later rejected are excluded.",
            "primary_coverage uses the first source_chunk_ids entry as the main evidence chunk.",
        ],
    }
    (iter_dir / "final_bank_chunk_coverage.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_final_bank_html_report(report, iter_dir / "final_bank_chunk_coverage.html")
    return report


def _write_html_report(report: dict[str, Any], path: Path) -> None:
    cumulative = report["cumulative"]
    current = report["current_iter"]

    def row(label: str, key: str) -> str:
        return (
            "<tr>"
            f"<th>{html.escape(label)}</th>"
            f"<td>{html.escape(str(current.get(key, '')))}</td>"
            f"<td>{html.escape(str(cumulative.get(key, '')))}</td>"
            "</tr>"
        )

    uncovered = cumulative.get("uncovered_primary_chunk_ids", [])[:80]
    scenario_counts = cumulative.get("scenario_counts", {})
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Chunk Coverage Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #202124; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
    th, td {{ border: 1px solid #dadce0; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f8fafd; }}
    code {{ background: #f1f3f4; padding: 1px 4px; border-radius: 4px; }}
    .muted {{ color: #5f6368; }}
  </style>
</head>
<body>
  <h1>Chunk Coverage Report</h1>
  <p class="muted">Primary coverage is the strict signal for full chunk coverage; support coverage only means the chunk appeared in an Evidence Pack.</p>
  <table>
    <thead><tr><th>Metric</th><th>Current Iter</th><th>Cumulative</th></tr></thead>
    <tbody>
      {row("Total Chunks", "total_chunks")}
      {row("Total Slots", "total_slots")}
      {row("Primary Covered Chunks", "primary_covered_chunks")}
      {row("Support Covered Chunks", "support_covered_chunks")}
      {row("Any Covered Chunks", "any_covered_chunks")}
      {row("Primary Coverage Rate", "primary_coverage_rate")}
      {row("Any Coverage Rate", "any_coverage_rate")}
    </tbody>
  </table>
  <h2>Scenario Counts</h2>
  <pre>{html.escape(json.dumps(scenario_counts, ensure_ascii=False, indent=2))}</pre>
  <h2>First Uncovered Primary Chunks</h2>
  <pre>{html.escape(json.dumps(uncovered, ensure_ascii=False, indent=2))}</pre>
</body>
</html>
"""
    path.write_text(html_text, encoding="utf-8")


def _write_final_bank_html_report(report: dict[str, Any], path: Path) -> None:
    summary = report["final_bank"]
    uncovered = summary.get("uncovered_primary_chunk_ids", [])[:80]
    level_counts = summary.get("level_counts", {})
    diagnostic_counts = summary.get("diagnostic_counts", {})

    def row(label: str, key: str) -> str:
        return (
            "<tr>"
            f"<th>{html.escape(label)}</th>"
            f"<td>{html.escape(str(summary.get(key, '')))}</td>"
            "</tr>"
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Final Bank Chunk Coverage</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #202124; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
    th, td {{ border: 1px solid #dadce0; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f8fafd; }}
    .muted {{ color: #5f6368; }}
  </style>
</head>
<body>
  <h1>Final Bank Chunk Coverage</h1>
  <p class="muted">This report counts only final kept questions. It is the correct coverage artifact for final-yield analysis.</p>
  <table>
    <tbody>
      {row("Total Chunks", "total_chunks")}
      {row("Total Final Questions", "total_final_questions")}
      {row("Primary Covered Chunks", "primary_covered_chunks")}
      {row("Any Covered Chunks", "any_covered_chunks")}
      {row("Primary Coverage Rate", "primary_coverage_rate")}
      {row("Any Coverage Rate", "any_coverage_rate")}
    </tbody>
  </table>
  <h2>Bloom Level Counts</h2>
  <pre>{html.escape(json.dumps(level_counts, ensure_ascii=False, indent=2))}</pre>
  <h2>Diagnostic Counts</h2>
  <pre>{html.escape(json.dumps(diagnostic_counts, ensure_ascii=False, indent=2))}</pre>
  <h2>First Uncovered Primary Chunks</h2>
  <pre>{html.escape(json.dumps(uncovered, ensure_ascii=False, indent=2))}</pre>
</body>
</html>
"""
    path.write_text(html_text, encoding="utf-8")
