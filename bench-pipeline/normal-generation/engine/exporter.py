"""
engine/exporter.py — 将 bank.jsonl + quality_gate 结果导出为最终 dataset

流程：
  1. 读取 bank.jsonl（所有 done 条目）
  2. 合并 quality_gate 验证结果（HARD 类别）
  3. 应用修正规则：
     - 非 HARD 类别：直接进 valid
     - HARD 类别，verdict=题目有效，judge_misjudge=否 → valid（保持原 category）
     - HARD 类别，verdict=题目有效，judge_misjudge=是 → valid，但降级为 MEDIUM_L234，
       对应 eval_result 中被误判的 score 修正为 1，标记 score_corrected=true
     - HARD 类别，verdict=题目存在缺陷 → invalid
     - HARD 类别，qg_status=failed/unknown → valid（保守保留，带 qg_warning 标记）
  4. 输出 output/{exp_id}/dataset/
       all_valid.jsonl / all_valid.csv
       invalid.jsonl   / invalid.csv
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from .jsonl import load_jsonl

logger = logging.getLogger(__name__)

_HARD_CATEGORIES = {"HARD_EXTREME", "HARD_L234"}
_RESEARCH_TARGET_CATEGORIES = {
    "PARAMETRIC_UNKNOWN",
    "CONTEXT_RESCUED",
    "REASONING_OR_TASK_GAP",
    "CONTEXT_DEGRADED_OR_JUDGE_ISSUE",
    "HARD_L234",
    "HARD_EXTREME",
}
_CONTROL_KNOWN_CATEGORIES = {"PARAMETRIC_KNOWN"}
# 导出时跳过的类别（不进 all_valid）
_SKIP_CATEGORIES = {"DISCARDED", "MISLEADING"}
# RETRY_SLOT 兜底处理：repair_bank.py 运行后 bank 中应无 RETRY_SLOT
# 若仍存在（未 repair），则归为 MEDIUM_L234（B类已由repair_bank处理）
_RETRY_SLOT_AS_MEDIUM = True
_PASS_THRESHOLD = 1  # 与 validator.py 保持一致

# CSV 导出的列
_CSV_FIELDS = [
    "qid", "v7_category", "final_category", "level", "question_type",
    "body", "answer", "explanation", "hint",
    "context",                                      # KB 原文（CSV 截取前300字，完整版见 JSONL）
    "open_score", "hint_score",
    "ctx_answer", "ctx_thinking",                   # 开卷模型回答 & Reasoning
    "closed_answer", "closed_thinking",             # 闭卷模型回答 & Reasoning
    "hint_answer", "hint_thinking",                 # 有hint模型回答 & Reasoning
    "score_corrected", "judge_misjudge", "judge_misjudge_detail",
    "qg_verdict", "qg_basis", "qg_defect",
    "iter_created", "qg_warning",
]


def _get_score(entry: dict, key: str) -> float | None:
    r = entry.get(key)
    if r and isinstance(r, dict):
        return r.get("score")
    return None


def _apply_score_correction(entry: dict) -> dict:
    """
    对 judge_misjudge=是 的条目，将 score=0 的 eval_result 提升到 1。
    返回修改后的 entry（不修改原始 bank 数据，操作在副本上）。
    """
    entry = dict(entry)
    corrected = False
    for key in ["open_result", "context_result", "hint_result", "closed_result"]:
        r = entry.get(key)
        if r and isinstance(r, dict) and r.get("score", 1) < _PASS_THRESHOLD:
            r = dict(r)
            r["score_original"] = r["score"]
            r["score"] = float(_PASS_THRESHOLD)
            r["score_corrected"] = True
            entry[key] = r
            corrected = True
    entry["score_corrected"] = corrected
    return entry


def export_dataset(
    exp_dir: Path,
    output_dir: Path,
    qg_results: list[dict] | None = None,
) -> tuple[Path, Path]:
    """
    导出 dataset。

    Args:
        exp_dir:    实验目录（含 bank.jsonl）
        output_dir: 输出根目录
        qg_results: quality_gate 返回的结果列表（可选，没有则从 qg_results.jsonl 加载）

    Returns:
        (all_valid_jsonl_path, invalid_jsonl_path)
    """
    bank_path = exp_dir / "bank.jsonl"
    if not bank_path.exists():
        raise FileNotFoundError(f"bank.jsonl not found: {bank_path}")

    dataset_dir = output_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # ── 加载 quality_gate 结果 ────────────────────────────────────────────────
    qg_map: dict[str, dict] = {}
    if qg_results:
        for r in qg_results:
            qg_map[r["qid"]] = r
    else:
        # 尝试从文件加载
        chk_path = output_dir / "quality_gate" / "qg_results.jsonl"
        if chk_path.exists():
            for r in load_jsonl(chk_path):
                qg_map[r["qid"]] = r
            logger.info(f"[exporter] 加载 quality_gate 结果: {len(qg_map)} 条")
        else:
            logger.warning("[exporter] 未找到 quality_gate 结果，HARD 类别直接保留")

    # ── 处理每条 bank entry ───────────────────────────────────────────────────
    valid_entries: list[dict] = []
    invalid_entries: list[dict] = []

    # ── qid 级去重（防止同一 qid 多次写入，取首次出现）────────────────────────
    _seen_qids: set[str] = set()

    # ── RETRY_SLOT 去重预处理 ─────────────────────────────────────────────────
    # 规则：
    #   1. 若某 slot_id 已产出更强类别（MEDIUM_L234/HARD_L234/HARD_EXTREME）→ 跳过该 slot 所有 RETRY_SLOT
    #   2. 若 slot_id 只有 RETRY_SLOT → 只保留最后一次（iter_created 最大）
    _all_entries = load_jsonl(bank_path)

    # 找出已升级的 slot_id 集合
    _upgraded_slots: set[str] = set()
    _retry_latest: dict[str, dict] = {}  # slot_id → latest RETRY_SLOT entry
    for _e in _all_entries:
        _cat = _e.get("v7_category", "")
        _sid = (_e.get("question") or {}).get("slot_id") or _e.get("slot_id", "")
        if _cat in ("MEDIUM_L234", "HARD_L234", "HARD_EXTREME") and _e.get("status") == "done":
            _upgraded_slots.add(_sid)
        elif _cat == "RETRY_SLOT":
            prev = _retry_latest.get(_sid)
            if prev is None or _e.get("iter_created", 0) > prev.get("iter_created", 0):
                _retry_latest[_sid] = _e

    # 最终可导出的 RETRY_SLOT：去掉已升级 slot 的
    _exportable_retry_qids: set[str] = {
        e["qid"] for sid, e in _retry_latest.items()
        if sid not in _upgraded_slots
    }
    _retry_skipped = sum(
        1 for e in _all_entries
        if e.get("v7_category") == "RETRY_SLOT" and e["qid"] not in _exportable_retry_qids
    )
    logger.info(
        f"[exporter] RETRY_SLOT 去重: 共 {sum(1 for e in _all_entries if e.get('v7_category')=='RETRY_SLOT')} 条 → "
        f"保留 {len(_exportable_retry_qids)} 条（每 slot 最后一次，已升级 slot 跳过），"
        f"跳过 {_retry_skipped} 条冗余"
    )

    for entry in _all_entries:
        # qid 级去重：同一 qid 只保留首次
        _qid = entry.get("qid", "")
        if _qid in _seen_qids:
            logger.warning(f"[exporter] Duplicate qid={_qid} skipped")
            continue
        _seen_qids.add(_qid)

        # RETRY_SLOT 旧数据 status="retry"，新数据 status="done"，两种都要纳入
        cat = entry.get("v7_category", "")
        qid = entry.get("qid", "")
        if cat == "RETRY_SLOT":
            if qid not in _exportable_retry_qids:
                continue  # 冗余：多次重试的中间版本 或 已升级 slot 的早期版本
            entry["final_category"] = "MEDIUM_L234"
            entry["qg_verdict"] = "skipped"
            entry["qg_warning"] = False
            entry["score_corrected"] = False
            entry["judge_misjudge"] = ""
            entry["judge_misjudge_detail"] = ""
            valid_entries.append(entry)
            continue
        elif entry.get("status") != "done":
            continue

        # 废弃类别直接跳过
        if cat in _SKIP_CATEGORIES:
            entry["final_category"] = cat
            invalid_entries.append(entry)
            continue

        # 非 HARD 类别直接进 valid
        if cat not in _HARD_CATEGORIES:
            entry["final_category"] = cat
            entry["qg_verdict"] = "skipped"
            entry["qg_warning"] = False
            entry["score_corrected"] = False
            entry["judge_misjudge"] = ""
            entry["judge_misjudge_detail"] = ""
            valid_entries.append(entry)
            continue

        # HARD 类别需要 quality_gate 结果
        qg = qg_map.get(qid)
        if qg is None:
            # 没有验证结果，保守保留，标记 warning
            logger.warning(f"[exporter] {qid} 无 quality_gate 结果，保守保留")
            entry["final_category"] = cat
            entry["qg_verdict"] = "no_result"
            entry["qg_warning"] = True
            entry["judge_misjudge"] = "unknown"
            entry["judge_misjudge_detail"] = ""
            entry["score_corrected"] = False
            valid_entries.append(entry)
            continue

        verdict = qg.get("verdict", "unknown")
        judge_misjudge = qg.get("judge_misjudge", "unknown")
        qg_status = qg.get("qg_status", "ok")

        # 验证失败的条目保守保留
        if qg_status != "ok" or verdict == "unknown":
            entry["final_category"] = cat
            entry["qg_verdict"] = verdict
            entry["qg_basis"] = qg.get("basis", "")
            entry["qg_defect"] = qg.get("defect", "")
            entry["qg_warning"] = True
            entry["judge_misjudge"] = judge_misjudge
            entry["judge_misjudge_detail"] = qg.get("judge_misjudge_detail", "")
            entry["score_corrected"] = False
            valid_entries.append(entry)
            continue

        if verdict == "题目存在缺陷":
            # → invalid
            entry["final_category"] = "INVALID"
            entry["qg_verdict"] = verdict
            entry["qg_basis"] = qg.get("basis", "")
            entry["qg_defect"] = qg.get("defect", "")
            entry["qg_warning"] = False
            entry["judge_misjudge"] = judge_misjudge
            entry["judge_misjudge_detail"] = qg.get("judge_misjudge_detail", "")
            entry["score_corrected"] = False
            invalid_entries.append(entry)
            continue

        # verdict == 题目有效
        entry["qg_verdict"] = verdict
        entry["qg_basis"] = qg.get("basis", "")
        entry["qg_defect"] = qg.get("defect", "")
        entry["qg_warning"] = False
        entry["judge_misjudge"] = judge_misjudge
        entry["judge_misjudge_detail"] = qg.get("judge_misjudge_detail", "")

        if judge_misjudge == "是":
            # 评分误判 → 降级为 MEDIUM_L234，修正 score
            entry = _apply_score_correction(entry)
            entry["final_category"] = "MEDIUM_L234"
            logger.info(f"[exporter] {qid}: {cat} → MEDIUM_L234 (judge_misjudge, score corrected)")
        else:
            entry["final_category"] = cat
            entry["score_corrected"] = False

        valid_entries.append(entry)

    # ── 写文件 ────────────────────────────────────────────────────────────────
    valid_jsonl = dataset_dir / "all_valid.jsonl"
    invalid_jsonl = dataset_dir / "invalid.jsonl"

    def _write_jsonl(path: Path, entries: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def _write_csv(path: Path, entries: list[dict]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for e in entries:
                row = {k: e.get(k, "") for k in _CSV_FIELDS}
                row["open_score"] = _get_score(e, "open_result") or _get_score(e, "context_result") or ""
                row["hint_score"] = _get_score(e, "hint_result") or ""
                # context 截取前300字（完整版在 JSONL）；其他字段不截断
                row["context"] = str(e.get("context", ""))[:300]
                # 开卷：优先 context_result，fallback open_result（旧实验字段名）
                _ctx = e.get("context_result") or e.get("open_result") or {}
                if isinstance(_ctx, str):
                    import json as _json
                    try: _ctx = _json.loads(_ctx)
                    except Exception: _ctx = {}
                row["ctx_answer"] = _ctx.get("model_answer", "")
                row["ctx_thinking"] = _ctx.get("thinking", "")
                # 闭卷
                _closed = e.get("closed_result") or {}
                if isinstance(_closed, str):
                    try: _closed = _json.loads(_closed)
                    except Exception: _closed = {}
                row["closed_answer"] = _closed.get("model_answer", "")
                row["closed_thinking"] = _closed.get("thinking", "")
                # 有hint
                _hint = e.get("hint_result") or {}
                if isinstance(_hint, str):
                    try: _hint = _json.loads(_hint)
                    except Exception: _hint = {}
                row["hint_answer"] = _hint.get("model_answer", "")
                row["hint_thinking"] = _hint.get("thinking", "")
                writer.writerow(row)

    _write_jsonl(valid_jsonl, valid_entries)
    _write_jsonl(invalid_jsonl, invalid_entries)
    _write_csv(dataset_dir / "all_valid.csv", valid_entries)
    _write_csv(dataset_dir / "invalid.csv", invalid_entries)

    research_target_entries = [
        e for e in valid_entries
        if e.get("final_category") in _RESEARCH_TARGET_CATEGORIES
    ]
    control_known_entries = [
        e for e in valid_entries
        if e.get("final_category") in _CONTROL_KNOWN_CATEGORIES
    ]
    _write_jsonl(dataset_dir / "research_targets.jsonl", research_target_entries)
    _write_csv(dataset_dir / "research_targets.csv", research_target_entries)
    _write_jsonl(dataset_dir / "control_known.jsonl", control_known_entries)
    _write_csv(dataset_dir / "control_known.csv", control_known_entries)

    # ── 统计 ──────────────────────────────────────────────────────────────────
    from collections import Counter
    final_cats = Counter(e.get("final_category", "?") for e in valid_entries)
    corrected_count = sum(1 for e in valid_entries if e.get("score_corrected"))
    warned_count = sum(1 for e in valid_entries if e.get("qg_warning"))

    logger.info("\n=== Dataset Export 汇总 ===")
    logger.info(f"  有效题目: {len(valid_entries)}")
    for cat, n in sorted(final_cats.items()):
        logger.info(f"    {cat:<20}: {n}")
    logger.info(f"  research_targets: {len(research_target_entries)}")
    logger.info(f"  control_known: {len(control_known_entries)}")
    logger.info(f"  无效题目 (INVALID): {len(invalid_entries)}")
    if corrected_count:
        logger.info(f"  误判修正 (降级+score修正): {corrected_count}")
    if warned_count:
        logger.info(f"  qg_warning (无验证结果): {warned_count}")
    logger.info(f"\n  输出目录: {dataset_dir}")
    logger.info(f"    {valid_jsonl.name}: {len(valid_entries)} 条")
    logger.info(f"    {invalid_jsonl.name}: {len(invalid_entries)} 条")

    return valid_jsonl, invalid_jsonl
