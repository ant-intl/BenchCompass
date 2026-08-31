#!/usr/bin/env python3
"""
run_v7.py — CBP Bench v7 主入口

Usage:
    python run_v7.py --config config/experiment.yaml
    python run_v7.py --config config/experiment.yaml --resume
    python run_v7.py --config config/experiment.yaml --resume --start-from step4_qc
    python run_v7.py --config config/experiment.yaml --monitor
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import Counter
from copy import copy
from math import ceil
from pathlib import Path
from typing import Optional

# ─── 项目根目录加入 sys.path ──────────────────────────────────────────────────
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from engine.analyzer import (
    compute_pattern_stats,
    generate_iter_lessons,
    load_iter_summary,
    save_iter_summary,
    update_slot_recommendations,
)
from engine.bank import (
    ExperimentState,
    all_targets_met,
    build_bank_entries,
    get_bank_counts,
    get_pending_slots,
    load_bank,
    update_bank,
)
from engine.config_loader import load_config
from engine.chunk_coverage import (
    coverage_counts,
    coverage_summary,
    save_coverage_report,
    save_final_bank_coverage_report,
)
from engine.generator import run_generator
from engine.knowledge_loader import load_knowledge
from engine.llm_client import LLMClient
from engine.models import (
    IterSummary,
    KnowledgeChunk,
    Question,
    Slot,
    SlotStatus,
    V7Category,
)
from engine.prescreen import run_prescreen
from engine.qc_gate import run_qc
from engine.slot_planner import plan_slots
from engine.validator import run_validator
from tools.wiki_ingest import agent_lint_wiki, get_wiki_prompt_context, ingest_iter_to_wiki
from engine.quality_gate import run_quality_gate
from engine.exporter import export_dataset
from engine.final_good_item_gate import filter_final_good_items

logger = logging.getLogger(__name__)


# ─── 日志初始化 ──────────────────────────────────────────────────────────────

def setup_logging(output_dir: Path, log_level: str, use_rich: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "experiment.log"

    level = getattr(logging, log_level.upper(), logging.INFO)
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"

    handlers: list[logging.Handler] = [
        logging.FileHandler(log_path, encoding="utf-8"),
    ]
    if use_rich:
        try:
            from rich.logging import RichHandler
            handlers.append(RichHandler(rich_tracebacks=True, markup=False))
        except ImportError:
            handlers.append(logging.StreamHandler())
    else:
        handlers.append(logging.StreamHandler())

    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)
    logger.info(f"Logging initialised → {log_path}")


# ─── 监控服务（可选） ──────────────────────────────────────────────────────────

def start_monitor_thread(config) -> None:
    """在独立线程启动 FastAPI SSE 监控服务（如果 tools/monitor_server.py 存在）。"""
    monitor_path = _HERE / "tools" / "monitor_server.py"
    if not monitor_path.exists():
        logger.warning("[Monitor] tools/monitor_server.py not found, skipping monitor start")
        return
    import threading
    import importlib.util

    def _run():
        spec = importlib.util.spec_from_file_location("monitor_server", monitor_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.start(config)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    mon = config.monitoring
    port = mon.port if hasattr(mon, "port") else mon.get("port", 7370)
    logger.info(f"[Monitor] SSE server starting on port {port}")


# ─── Step 0: 知识库加载 ─────────────────────────────────────────────────────

def step0_load_knowledge(config) -> list[KnowledgeChunk]:
    chunks = load_knowledge(config)
    logger.info(f"[Step 0] Loaded {len(chunks)} chunks")
    return chunks


# ─── Step 1: 预筛 ──────────────────────────────────────────────────────────

async def step1_prescreen(
    chunks: list[KnowledgeChunk],
    config,
    llm: LLMClient,
) -> list[KnowledgeChunk]:
    accepted, all_chunks = await run_prescreen(chunks, config, llm)
    n_accepted = sum(1 for c in all_chunks if c.prescreen_status == "accept")
    n_total = len(all_chunks)
    logger.info(f"[Step 1] Prescreen: {n_accepted}/{n_total} accepted")
    return [c for c in all_chunks if c.prescreen_status == "accept"]


# ─── Step 2: Slot Planning ─────────────────────────────────────────────────

def step2_plan_slots(
    chunks: list[KnowledgeChunk],
    config,
    iter_num: int,
    prev_summary: Optional[dict],
    output_dir: Path,
    pending_slots: Optional[list[Slot]] = None,
) -> list[Slot]:
    """生成本轮 slots。hybrid 模式迭代阶段只用 pending_slots。"""
    gen_mode = getattr(config, "generation_mode", {})
    mode = gen_mode.get("mode", "fresh") if isinstance(gen_mode, dict) else getattr(gen_mode, "mode", "fresh")
    switch_at = gen_mode.get("hybrid_switch_at_iter", 4) if isinstance(gen_mode, dict) else getattr(gen_mode, "hybrid_switch_at_iter", 4)
    slots_path = output_dir / f"iter{iter_num}" / "slots.json"
    generated_path = output_dir / f"iter{iter_num}" / "step3_generated.jsonl"

    if slots_path.exists() and generated_path.exists():
        try:
            with open(slots_path, encoding="utf-8") as f:
                slot_records = json.load(f)
            slots = [_slot_from_dict(record) for record in slot_records]
            logger.info(
                f"[Step 2][iter{iter_num}] Resume: reusing {len(slots)} existing slots from {slots_path}"
            )
            return slots
        except Exception as exc:
            logger.warning(f"[Step 2][iter{iter_num}] Failed to reuse existing slots: {exc}; replanning")

    if mode == "iterative" or (mode == "hybrid" and iter_num >= switch_at):
        if pending_slots:
            logger.info(f"[Step 2][iter{iter_num}] Hybrid/Iterative mode: using {len(pending_slots)} pending slots")
            # 保存 slot plan
            slots_path.parent.mkdir(parents=True, exist_ok=True)
            with open(slots_path, "w", encoding="utf-8") as f:
                json.dump([_slot_to_dict(s) for s in pending_slots], f, ensure_ascii=False, indent=2)
            save_coverage_report(
                chunks=chunks,
                current_slots=pending_slots,
                iter_dir=slots_path.parent,
                historical_slots=list(_load_historical_original_slots(output_dir, iter_num - 1).values()),
            )
            return pending_slots
        else:
            logger.info(f"[Step 2][iter{iter_num}] No pending slots in iterative mode, fallback to fresh")

    historical_slots = list(_load_historical_original_slots(output_dir, iter_num - 1).values())
    historical_coverage = coverage_counts(historical_slots)

    slots = plan_slots(
        chunks=chunks,
        config=config,
        prev_summary=prev_summary,
        iter_num=iter_num,
        initial_primary_usage_counts=dict(historical_coverage["primary"]),
        initial_support_usage_counts=dict(historical_coverage["support"]),
    )

    # 保存 slot plan
    slots_path.parent.mkdir(parents=True, exist_ok=True)
    with open(slots_path, "w", encoding="utf-8") as f:
        json.dump([_slot_to_dict(s) for s in slots], f, ensure_ascii=False, indent=2)

    coverage_report = save_coverage_report(
        chunks=chunks,
        current_slots=slots,
        iter_dir=slots_path.parent,
        historical_slots=historical_slots,
    )
    logger.info(
        f"[Step 2][iter{iter_num}] Chunk coverage current primary="
        f"{coverage_report['current_iter']['primary_covered_chunks']}/"
        f"{coverage_report['current_iter']['total_chunks']}, cumulative primary="
        f"{coverage_report['cumulative']['primary_covered_chunks']}/"
        f"{coverage_report['cumulative']['total_chunks']}"
    )

    logger.info(f"[Step 2][iter{iter_num}] Planned {len(slots)} slots")
    return slots


def _slot_to_dict(s: Slot) -> dict:
    return {
        "slot_id": s.slot_id,
        "chunk_id": s.chunk_id,
        "level": s.level,
        "question_type": s.question_type,
        "attack_patterns": s.attack_patterns,
        "attack_recipe": s.attack_recipe,
        "bloom_level": getattr(s, "bloom_level", ""),
        "bloom_standard_level": getattr(s, "bloom_standard_level", ""),
        "attack_enabled": getattr(s, "attack_enabled", True),
        "subtype": getattr(s, "subtype", ""),
        "blueprint": getattr(s, "blueprint", {}) or {},
        "status": s.status.value,
        "prev_category": s.prev_category,
        "iter_count": s.iter_count,
        "last_fail_reason": s.last_fail_reason,
    }


def _slot_from_dict(data: dict) -> Slot:
    status = data.get("status", SlotStatus.PENDING.value)
    return Slot(
        slot_id=data["slot_id"],
        chunk_id=data["chunk_id"],
        level=data["level"],
        question_type=data["question_type"],
        attack_patterns=list(data.get("attack_patterns", [])),
        attack_recipe=data.get("attack_recipe", ""),
        bloom_level=data.get("bloom_level", ""),
        bloom_standard_level=data.get("bloom_standard_level", ""),
        attack_enabled=bool(data.get("attack_enabled", True)),
        subtype=data.get("subtype", ""),
        blueprint=data.get("blueprint", {}) or {},
        status=SlotStatus(status),
        prev_category=data.get("prev_category"),
        iter_count=int(data.get("iter_count", 0)),
        last_fail_reason=data.get("last_fail_reason", ""),
    )


def _load_historical_original_slots(output_dir: Path, end_iter: int) -> dict[str, Slot]:
    original_slots: dict[str, Slot] = {}
    for past_iter in range(1, end_iter + 1):
        slots_path = output_dir / f"iter{past_iter}" / "slots.json"
        if not slots_path.exists():
            continue
        try:
            with open(slots_path, encoding="utf-8") as f:
                slot_records = json.load(f)
        except Exception as exc:
            logger.warning(f"[Resume] Failed to load {slots_path}: {exc}")
            continue
        for record in slot_records:
            try:
                slot = _slot_from_dict(record)
            except Exception as exc:
                logger.warning(f"[Resume] Failed to parse slot record from {slots_path}: {exc}")
                continue
            original_slots[slot.slot_id] = slot
    return original_slots


def _rebuild_pending_slots_for_resume(output_dir: Path, original_slots: dict[str, Slot], config) -> list[Slot]:
    if not original_slots:
        return []
    bank_entries = load_bank(output_dir)
    if not bank_entries:
        return []

    _max_retries = getattr(config, "max_slot_retries", None)
    if _max_retries is None:
        _gm = getattr(config, "generation_mode", {})
        _max_retries = _gm.get("max_slot_retries", 3) if isinstance(_gm, dict) else getattr(_gm, "max_slot_retries", 3)
    return get_pending_slots(bank_entries, original_slots, max_retries=int(_max_retries), config=config)


def _bloom_pilot_enabled(config) -> bool:
    bloom_cfg = getattr(config, "bloom_pilot", None)
    return bool(getattr(bloom_cfg, "enabled", False))


BLOOM_LEVELS = ("L1", "L2", "L3", "L4", "L5")
_BLOOM_RESEARCH_TARGET_CATEGORIES = {
    "PARAMETRIC_UNKNOWN",
    "CONTEXT_RESCUED",
    "REASONING_OR_TASK_GAP",
    "CONTEXT_DEGRADED_OR_JUDGE_ISSUE",
}


def _normalize_bloom_quota(raw_quota: Optional[dict]) -> dict[str, int]:
    raw_quota = raw_quota or {}
    return {level: int(raw_quota.get(level, 0)) for level in BLOOM_LEVELS}


def _bloom_quota(config) -> dict[str, int]:
    bloom_cfg = getattr(config, "bloom_pilot", None)
    raw_quota = getattr(bloom_cfg, "pilot_quota", None) or {}
    return _normalize_bloom_quota(raw_quota)


def _bloom_level_from_slot(slot: Slot) -> str:
    return getattr(slot, "bloom_level", "") or getattr(slot, "level", "")


def _bloom_effective_quota_from_slots(slots: list[Slot]) -> dict[str, int]:
    """Use the planner output as the effective target after capacity balancing."""
    counts = Counter(_bloom_level_from_slot(slot) for slot in slots)
    return _normalize_bloom_quota(counts)


def _bloom_absorb_planned_replacements(
    target_quota: dict[str, int],
    missing_quota: dict[str, int],
    planned_slots: list[Slot],
) -> dict[str, int]:
    """Retarget impossible missing levels to the actual replacement slots planned.

    Capacity-balanced supplements may turn a requested L4 replacement into L2/L3
    slots when no L4-capable source remains. In that case the effective target
    should move with the actual planned replacements instead of repeatedly
    chasing an unavailable level.
    """
    target = Counter(_normalize_bloom_quota(target_quota))
    remaining_missing = Counter({level: int(count) for level, count in (missing_quota or {}).items()})
    planned = Counter(_bloom_level_from_slot(slot) for slot in planned_slots)

    for level in BLOOM_LEVELS:
        same_level = min(int(remaining_missing.get(level, 0)), int(planned.get(level, 0)))
        if same_level:
            remaining_missing[level] -= same_level
            planned[level] -= same_level

    fallback_levels: list[str] = []
    for level in BLOOM_LEVELS:
        fallback_levels.extend([level] * max(0, int(planned.get(level, 0))))

    missing_order = ("L5", "L4", "L3", "L2", "L1")
    for fallback_level in fallback_levels:
        victim_level = next(
            (level for level in missing_order if int(remaining_missing.get(level, 0)) > 0),
            None,
        )
        if victim_level:
            target[victim_level] = max(0, int(target.get(victim_level, 0)) - 1)
            remaining_missing[victim_level] -= 1
        target[fallback_level] += 1

    return _normalize_bloom_quota(target)


def _validation_category_value(validation_result) -> str:
    category = getattr(validation_result, "v7_category", "")
    return getattr(category, "value", category) or ""


def _bloom_research_target_count(validation_results: list) -> int:
    return sum(
        1
        for vr in validation_results
        if _validation_category_value(vr) in _BLOOM_RESEARCH_TARGET_CATEGORIES
    )


def _bloom_min_research_target_count(config, target_quota: dict[str, int]) -> int:
    bloom_cfg = getattr(config, "bloom_pilot", None)
    if bloom_cfg is None:
        return 0
    absolute_target = int(getattr(bloom_cfg, "min_research_target_count", 0) or 0)
    ratio = float(getattr(bloom_cfg, "min_research_target_ratio", 0.0) or 0.0)
    if ratio > 0:
        absolute_target = max(absolute_target, int(ceil(sum(target_quota.values()) * ratio)))
    return absolute_target


def _bloom_diagnostic_supplement_quota(config, gap: int) -> dict[str, int]:
    bloom_cfg = getattr(config, "bloom_pilot", None)
    configured = getattr(bloom_cfg, "diagnostic_supplement_quota", None) if bloom_cfg is not None else None
    raw = dict(configured or {})
    if not raw:
        raw = {"L3": max(1, gap)}
    return {
        level: max(0, int(raw.get(level, 0)))
        for level in BLOOM_LEVELS
        if int(raw.get(level, 0) or 0) > 0
    }


def _bloom_missing_quota(
    questions: list[Question],
    passed_qids: set[str],
    config,
    target_quota: Optional[dict[str, int]] = None,
) -> dict[str, int]:
    target = _normalize_bloom_quota(target_quota) if target_quota is not None else _bloom_quota(config)
    passed_levels = Counter(
        (getattr(q, "bloom_level", "") or q.level)
        for q in questions
        if q.qid in passed_qids
    )
    return {
        level: max(0, target_count - int(passed_levels.get(level, 0)))
        for level, target_count in target.items()
        if target_count > int(passed_levels.get(level, 0))
    }


def _bloom_missing_quota_from_validation(
    validation_results: list,
    questions_by_qid: dict[str, Question],
    config,
    target_quota: Optional[dict[str, int]] = None,
) -> dict[str, int]:
    target = _normalize_bloom_quota(target_quota) if target_quota is not None else _bloom_quota(config)
    passed_levels = Counter(
        (getattr(questions_by_qid.get(vr.qid), "bloom_level", "") or getattr(vr, "bloom_level", "") or getattr(vr, "level", ""))
        for vr in validation_results
    )
    return {
        level: max(0, target_count - int(passed_levels.get(level, 0)))
        for level, target_count in target.items()
        if target_count > int(passed_levels.get(level, 0))
    }


def _make_bloom_supplement_config(config, missing_quota: dict[str, int]):
    """Create a shallow config clone with Bloom quota replaced by the missing slots."""
    supplement_config = copy(config)
    supplement_bloom = copy(getattr(config, "bloom_pilot"))
    supplement_bloom.pilot_quota = dict(missing_quota)
    supplement_config.bloom_pilot = supplement_bloom
    return supplement_config


def _save_iter_slots(slots: list[Slot], iter_dir: Path) -> None:
    with open(iter_dir / "slots.json", "w", encoding="utf-8") as f:
        json.dump([_slot_to_dict(s) for s in slots], f, ensure_ascii=False, indent=2)


# ─── Steps 3-6: 一轮迭代核心 ─────────────────────────────────────────────────

async def run_one_iter(
    iter_num: int,
    slots: list[Slot],
    chunks: list[KnowledgeChunk],
    config,
    llm: LLMClient,
    output_dir: Path,
    iter_lessons: Optional[list[str]] = None,
    state: Optional["ExperimentState"] = None,
) -> tuple[list, list, list]:
    """
    执行一轮 Step 3~6，返回 (validation_results, questions_by_qid, thinking_by_qid)。
    """
    iter_dir = output_dir / f"iter{iter_num}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    slot_to_chunk_id = {s.slot_id: s.chunk_id for s in slots}

    # ── Step 3: 生成 ─────────────────────────────────────────────────────────
    logger.info(f"[iter{iter_num}][Step 3] Generating questions for {len(slots)} slots...")
    successes, failures = await run_generator(
        slots=slots,
        chunks_by_id=chunks_by_id,
        config=config,
        llm=llm,
        iter_num=iter_num,
        output_dir=iter_dir,
        iter_lessons=iter_lessons,
        include_existing=True,
    )

    questions: list[Question] = [q for (q, _, _) in successes]
    thinking_by_qid: dict[str, Optional[str]] = {q.qid: t for (q, t, _) in successes}
    gen_usages = {q.qid: u for (q, _, u) in successes}
    logger.info(f"[iter{iter_num}][Step 3] Generated {len(questions)}, failed {len(failures)}")

    if not questions:
        logger.warning(f"[iter{iter_num}] No questions generated, skipping QC/Validator")
        return [], {}, {}

    # ── Step 4: QC ─────────────────────────────────────────────────────────
    if state is not None:
        state.current_step = "step4_qc"
        state.save(output_dir)
    logger.info(f"[iter{iter_num}][Step 4] Running QC...")
    qc_passed, qc_failed = await run_qc(
        questions=questions,
        chunks_by_id=chunks_by_id,
        config=config,
        llm=llm,
        iter_num=iter_num,
        output_dir=iter_dir,
        slot_to_chunk_id=slot_to_chunk_id,
        include_existing=True,
    )
    pass_rate = len(qc_passed) / len(questions) * 100 if questions else 0
    logger.info(f"[iter{iter_num}][Step 4] QC: {len(qc_passed)}/{len(questions)} passed ({pass_rate:.1f}%)")

    bloom_target_quota = _bloom_effective_quota_from_slots(slots) if _bloom_pilot_enabled(config) else {}
    if _bloom_pilot_enabled(config):
        logger.info(
            f"[iter{iter_num}][Bloom] Effective target quota from planned slots: "
            f"{ {k: v for k, v in bloom_target_quota.items() if v} }"
        )
        supplement_rounds = int(getattr(config.bloom_pilot, "supplement_max_rounds", 0) or 0)
        for supplement_round in range(1, supplement_rounds + 1):
            passed_qids = {r.qid for r in qc_passed}
            missing_quota = _bloom_missing_quota(questions, passed_qids, config, bloom_target_quota)
            if not missing_quota:
                break

            logger.info(
                f"[iter{iter_num}][Step 4][Bloom supplement {supplement_round}/{supplement_rounds}] "
                f"Planning replacement slots for missing quota: {missing_quota}"
            )
            supplement_config = _make_bloom_supplement_config(config, missing_quota)
            used_chunk_ids = set(slot_to_chunk_id.values())
            unused_chunks = [c for c in chunks if c.chunk_id not in used_chunk_ids]
            supplement_chunks = unused_chunks or chunks
            if not unused_chunks:
                logger.warning(
                    f"[iter{iter_num}][Step 4][Bloom supplement] "
                    "No unused chunks remain; replacement planning may reuse prior sources"
                )
            extra_slots = plan_slots(
                chunks=supplement_chunks,
                config=supplement_config,
                iter_num=iter_num * 100 + supplement_round,
            )
            if not extra_slots:
                logger.warning(
                    f"[iter{iter_num}][Step 4][Bloom supplement] No replacement slots available for {missing_quota}"
                )
                break
            updated_target_quota = _bloom_absorb_planned_replacements(
                bloom_target_quota,
                missing_quota,
                extra_slots,
            )
            if updated_target_quota != bloom_target_quota:
                logger.info(
                    f"[iter{iter_num}][Step 4][Bloom supplement] "
                    f"Retargeted effective quota from "
                    f"{ {k: v for k, v in bloom_target_quota.items() if v} } to "
                    f"{ {k: v for k, v in updated_target_quota.items() if v} } "
                    "based on planned replacement capacity"
                )
                bloom_target_quota = updated_target_quota

            slots.extend(extra_slots)
            slot_to_chunk_id.update({s.slot_id: s.chunk_id for s in extra_slots})
            _save_iter_slots(slots, iter_dir)
            save_coverage_report(
                chunks=chunks,
                current_slots=slots,
                iter_dir=iter_dir,
                historical_slots=list(_load_historical_original_slots(output_dir, iter_num - 1).values()),
            )

            extra_successes, extra_failures = await run_generator(
                slots=extra_slots,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                iter_lessons=iter_lessons,
            )
            extra_questions = [q for (q, _, _) in extra_successes]
            questions.extend(extra_questions)
            thinking_by_qid.update({q.qid: t for (q, t, _) in extra_successes})
            gen_usages.update({q.qid: u for (q, _, u) in extra_successes})

            if extra_failures:
                logger.warning(
                    f"[iter{iter_num}][Step 4][Bloom supplement] "
                    f"{len(extra_failures)} replacement generation failures"
                )
            if not extra_questions:
                continue

            extra_qc_passed, extra_qc_failed = await run_qc(
                questions=extra_questions,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                slot_to_chunk_id=slot_to_chunk_id,
            )
            qc_passed.extend(extra_qc_passed)
            qc_failed.extend(extra_qc_failed)
            logger.info(
                f"[iter{iter_num}][Step 4][Bloom supplement] "
                f"replacement QC: {len(extra_qc_passed)}/{len(extra_questions)} passed"
            )

        final_missing = _bloom_missing_quota(questions, {r.qid for r in qc_passed}, config, bloom_target_quota)
        if final_missing:
            logger.warning(
                f"[iter{iter_num}][Step 4][Bloom supplement] "
                f"Still missing Bloom quota after supplements: {final_missing}"
            )
        elif len(qc_passed) != len(questions):
            logger.info(
                f"[iter{iter_num}][Step 4][Bloom supplement] "
                f"Reached target quota with {len(qc_passed)} QC-passed questions "
                f"from {len(questions)} generated candidates"
            )

    if not qc_passed:
        logger.warning(f"[iter{iter_num}] No questions passed QC, skipping Validator")
        return [], {}, {}

    # ── Step 5: 验证 ──────────────────────────────────────────────────────────
    if state is not None:
        state.current_step = "step5_validate"
        state.save(output_dir)
    passed_qids = {r.qid for r in qc_passed}
    qc_passed_questions = [q for q in questions if q.qid in passed_qids]
    logger.info(f"[iter{iter_num}][Step 5] Validating {len(qc_passed_questions)} questions...")
    validation_results = await run_validator(
        questions=qc_passed_questions,
        chunks_by_id=chunks_by_id,
        config=config,
        llm=llm,
        iter_num=iter_num,
        output_dir=iter_dir,
        slot_to_chunk_id=slot_to_chunk_id,
    )
    logger.info(f"[iter{iter_num}][Step 5] Validated {len(validation_results)} questions")

    questions_by_qid = {q.qid: q for q in qc_passed_questions}
    if _bloom_pilot_enabled(config):
        validation_results, final_gate_rejected = filter_final_good_items(
            validation_results=validation_results,
            questions_by_qid=questions_by_qid,
            chunks_by_id=chunks_by_id,
            slot_to_chunk_id=slot_to_chunk_id,
            output_dir=iter_dir,
            config=config,
        )
        if final_gate_rejected:
            logger.info(
                f"[iter{iter_num}][Step 5.5] Final good-item gate rejected "
                f"{len(final_gate_rejected)} item(s) before bank"
            )

        final_supplement_rounds = int(
            getattr(
                config.bloom_pilot,
                "final_supplement_max_rounds",
                getattr(config.bloom_pilot, "supplement_max_rounds", 0) or 0,
            )
            or 0
        )
        for final_round in range(1, final_supplement_rounds + 1):
            missing_quota = _bloom_missing_quota_from_validation(
                validation_results,
                questions_by_qid,
                config,
                bloom_target_quota,
            )
            if not missing_quota:
                break

            logger.info(
                f"[iter{iter_num}][Step 5.5][Bloom final supplement {final_round}/{final_supplement_rounds}] "
                f"Planning replacement slots for final-gate missing quota: {missing_quota}"
            )
            supplement_config = _make_bloom_supplement_config(config, missing_quota)
            used_chunk_ids = set(slot_to_chunk_id.values())
            unused_chunks = [c for c in chunks if c.chunk_id not in used_chunk_ids]
            supplement_chunks = unused_chunks or chunks
            if not unused_chunks:
                logger.warning(
                    f"[iter{iter_num}][Step 5.5][Bloom final supplement] "
                    "No unused chunks remain; replacement planning may reuse prior sources"
                )

            extra_slots = plan_slots(
                chunks=supplement_chunks,
                config=supplement_config,
                iter_num=iter_num * 1000 + final_round,
            )
            if not extra_slots:
                logger.warning(
                    f"[iter{iter_num}][Step 5.5][Bloom final supplement] "
                    f"No replacement slots available for {missing_quota}"
                )
                break
            updated_target_quota = _bloom_absorb_planned_replacements(
                bloom_target_quota,
                missing_quota,
                extra_slots,
            )
            if updated_target_quota != bloom_target_quota:
                logger.info(
                    f"[iter{iter_num}][Step 5.5][Bloom final supplement] "
                    f"Retargeted effective quota from "
                    f"{ {k: v for k, v in bloom_target_quota.items() if v} } to "
                    f"{ {k: v for k, v in updated_target_quota.items() if v} } "
                    "based on planned replacement capacity"
                )
                bloom_target_quota = updated_target_quota

            slots.extend(extra_slots)
            slot_to_chunk_id.update({s.slot_id: s.chunk_id for s in extra_slots})
            _save_iter_slots(slots, iter_dir)
            save_coverage_report(
                chunks=chunks,
                current_slots=slots,
                iter_dir=iter_dir,
                historical_slots=list(_load_historical_original_slots(output_dir, iter_num - 1).values()),
            )

            extra_successes, extra_failures = await run_generator(
                slots=extra_slots,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                iter_lessons=iter_lessons,
            )
            extra_questions = [q for (q, _, _) in extra_successes]
            questions.extend(extra_questions)
            thinking_by_qid.update({q.qid: t for (q, t, _) in extra_successes})
            gen_usages.update({q.qid: u for (q, _, u) in extra_successes})

            if extra_failures:
                logger.warning(
                    f"[iter{iter_num}][Step 5.5][Bloom final supplement] "
                    f"{len(extra_failures)} replacement generation failures"
                )
            if not extra_questions:
                continue

            extra_qc_passed, extra_qc_failed = await run_qc(
                questions=extra_questions,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                slot_to_chunk_id=slot_to_chunk_id,
            )
            qc_passed.extend(extra_qc_passed)
            qc_failed.extend(extra_qc_failed)
            logger.info(
                f"[iter{iter_num}][Step 5.5][Bloom final supplement] "
                f"replacement QC: {len(extra_qc_passed)}/{len(extra_questions)} passed"
            )

            if not extra_qc_passed:
                continue

            extra_passed_qids = {r.qid for r in extra_qc_passed}
            extra_qc_passed_questions = [q for q in extra_questions if q.qid in extra_passed_qids]
            extra_validation_results = await run_validator(
                questions=extra_qc_passed_questions,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                slot_to_chunk_id=slot_to_chunk_id,
            )
            extra_questions_by_qid = {q.qid: q for q in extra_qc_passed_questions}
            existing_kept_questions = [
                questions_by_qid[kept_vr.qid]
                for kept_vr in validation_results
                if kept_vr.qid in questions_by_qid
            ]
            extra_kept, extra_rejected = filter_final_good_items(
                validation_results=extra_validation_results,
                questions_by_qid=extra_questions_by_qid,
                chunks_by_id=chunks_by_id,
                slot_to_chunk_id=slot_to_chunk_id,
                output_dir=iter_dir,
                config=config,
                existing_questions=existing_kept_questions,
            )
            validation_results.extend(extra_kept)
            questions_by_qid.update(extra_questions_by_qid)
            if extra_rejected:
                logger.info(
                    f"[iter{iter_num}][Step 5.5][Bloom final supplement] "
                    f"final gate rejected {len(extra_rejected)} replacement item(s)"
                )

        final_missing = _bloom_missing_quota_from_validation(
            validation_results,
            questions_by_qid,
            config,
            bloom_target_quota,
        )
        if final_missing:
            logger.warning(
                f"[iter{iter_num}][Step 5.5][Bloom final supplement] "
                f"Still missing Bloom quota after final gate: {final_missing}"
            )

        min_research_targets = _bloom_min_research_target_count(config, bloom_target_quota)
        diagnostic_supplement_rounds = int(
            getattr(config.bloom_pilot, "diagnostic_supplement_max_rounds", 0) or 0
        )
        for diagnostic_round in range(1, diagnostic_supplement_rounds + 1):
            current_research_targets = _bloom_research_target_count(validation_results)
            if min_research_targets <= 0 or current_research_targets >= min_research_targets:
                break

            gap = min_research_targets - current_research_targets
            diagnostic_quota = _bloom_diagnostic_supplement_quota(config, gap)
            if not diagnostic_quota:
                break

            logger.info(
                f"[iter{iter_num}][Step 5.6][Bloom diagnostic supplement {diagnostic_round}/{diagnostic_supplement_rounds}] "
                f"research_targets={current_research_targets}/{min_research_targets}; "
                f"planning extra slots with quota: {diagnostic_quota}"
            )
            supplement_config = _make_bloom_supplement_config(config, diagnostic_quota)
            used_chunk_ids = set(slot_to_chunk_id.values())
            unused_chunks = [c for c in chunks if c.chunk_id not in used_chunk_ids]
            supplement_chunks = unused_chunks or chunks
            if not unused_chunks:
                logger.warning(
                    f"[iter{iter_num}][Step 5.6][Bloom diagnostic supplement] "
                    "No unused chunks remain; replacement planning may reuse prior sources"
                )

            extra_slots = plan_slots(
                chunks=supplement_chunks,
                config=supplement_config,
                iter_num=iter_num * 10000 + diagnostic_round,
            )
            if not extra_slots:
                logger.warning(
                    f"[iter{iter_num}][Step 5.6][Bloom diagnostic supplement] "
                    f"No extra slots available for {diagnostic_quota}"
                )
                break

            slots.extend(extra_slots)
            slot_to_chunk_id.update({s.slot_id: s.chunk_id for s in extra_slots})
            _save_iter_slots(slots, iter_dir)
            save_coverage_report(
                chunks=chunks,
                current_slots=slots,
                iter_dir=iter_dir,
                historical_slots=list(_load_historical_original_slots(output_dir, iter_num - 1).values()),
            )

            extra_successes, extra_failures = await run_generator(
                slots=extra_slots,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                iter_lessons=iter_lessons,
            )
            extra_questions = [q for (q, _, _) in extra_successes]
            questions.extend(extra_questions)
            thinking_by_qid.update({q.qid: t for (q, t, _) in extra_successes})
            gen_usages.update({q.qid: u for (q, _, u) in extra_successes})

            if extra_failures:
                logger.warning(
                    f"[iter{iter_num}][Step 5.6][Bloom diagnostic supplement] "
                    f"{len(extra_failures)} generation failures"
                )
            if not extra_questions:
                continue

            extra_qc_passed, extra_qc_failed = await run_qc(
                questions=extra_questions,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                slot_to_chunk_id=slot_to_chunk_id,
            )
            qc_passed.extend(extra_qc_passed)
            qc_failed.extend(extra_qc_failed)
            logger.info(
                f"[iter{iter_num}][Step 5.6][Bloom diagnostic supplement] "
                f"extra QC: {len(extra_qc_passed)}/{len(extra_questions)} passed"
            )
            if not extra_qc_passed:
                continue

            extra_passed_qids = {r.qid for r in extra_qc_passed}
            extra_qc_passed_questions = [q for q in extra_questions if q.qid in extra_passed_qids]
            extra_validation_results = await run_validator(
                questions=extra_qc_passed_questions,
                chunks_by_id=chunks_by_id,
                config=config,
                llm=llm,
                iter_num=iter_num,
                output_dir=iter_dir,
                slot_to_chunk_id=slot_to_chunk_id,
            )
            extra_questions_by_qid = {q.qid: q for q in extra_qc_passed_questions}
            existing_kept_questions = [
                questions_by_qid[kept_vr.qid]
                for kept_vr in validation_results
                if kept_vr.qid in questions_by_qid
            ]
            extra_kept, extra_rejected = filter_final_good_items(
                validation_results=extra_validation_results,
                questions_by_qid=extra_questions_by_qid,
                chunks_by_id=chunks_by_id,
                slot_to_chunk_id=slot_to_chunk_id,
                output_dir=iter_dir,
                config=config,
                existing_questions=existing_kept_questions,
            )
            validation_results.extend(extra_kept)
            questions_by_qid.update(extra_questions_by_qid)
            logger.info(
                f"[iter{iter_num}][Step 5.6][Bloom diagnostic supplement] "
                f"kept {len(extra_kept)} extra item(s); research_targets="
                f"{_bloom_research_target_count(validation_results)}/{min_research_targets}"
            )
            if extra_rejected:
                logger.info(
                    f"[iter{iter_num}][Step 5.6][Bloom diagnostic supplement] "
                    f"final gate rejected {len(extra_rejected)} extra item(s)"
                )

    return validation_results, questions_by_qid, thinking_by_qid


# ─── Steps 6-7: Bank + Pattern 分析 ──────────────────────────────────────────

async def run_bank_and_analysis(
    iter_num: int,
    validation_results: list,
    questions_by_qid: dict,
    thinking_by_qid: dict,
    output_dir: Path,
    config,
    llm: LLMClient,
    prev_lessons: str,
    original_slots: dict[str, Slot],
    chunks_by_id: Optional[dict] = None,
    slot_to_chunk_id: Optional[dict[str, str]] = None,
) -> tuple[IterSummary, list[Slot]]:
    """
    Step 6: 写入 bank + Step 7: 生成经验总结。
    返回 (IterSummary, pending_slots)。
    """
    if not validation_results:
        empty_summary = IterSummary(iter_num=iter_num)
        save_iter_summary(empty_summary, output_dir)
        return empty_summary, []

    # ── Step 6: 写入 Bank ─────────────────────────────────────────────────────
    logger.info(f"[iter{iter_num}][Step 6] Updating bank...")
    entries = build_bank_entries(
        validation_results=validation_results,
        questions_by_qid=questions_by_qid,
        thinking_by_qid=thinking_by_qid,
        cost_by_qid={},  # P2-T4: 成本将在下一阶段集成
        iter_num=iter_num,
        chunks_by_id=chunks_by_id,
        slot_to_chunk_id=slot_to_chunk_id,
    )
    # 孤儿 slot 防线：检查 entry 的 slot_id 是否在 original_slots 中
    # （不阻断写入，但 WARNING 供后续诊断）
    if original_slots:
        orphan_sids = [
            e.question.slot_id for e in entries
            if e.question.slot_id and e.question.slot_id not in original_slots
        ]
        if orphan_sids:
            logger.warning(
                f"[iter{iter_num}][Step 6] {len(orphan_sids)} orphan slot_id(s) detected "
                f"(not in original_slots, will be written but excluded from future pending): "
                f"{orphan_sids[:5]}"
            )
    update_bank(entries, output_dir, iter_num=iter_num)
    bank_counts = get_bank_counts(output_dir)
    logger.info(f"[iter{iter_num}][Step 6] Bank counts: {bank_counts}")

    if getattr(getattr(config, "bloom_pilot", None), "enabled", False) and chunks_by_id:
        final_cov = save_final_bank_coverage_report(
            chunks=list(chunks_by_id.values()),
            bank_entries_or_questions=entries,
            iter_dir=output_dir / f"iter{iter_num}",
            slot_to_chunk_id=slot_to_chunk_id,
        )
        final_summary = final_cov["final_bank"]
        logger.info(
            f"[iter{iter_num}][Step 6] Final bank chunk coverage: "
            f"{final_summary['primary_covered_chunks']}/{final_summary['total_chunks']} primary chunks, "
            f"{final_summary['total_final_questions']} final questions"
        )

    if getattr(getattr(config, "bloom_pilot", None), "enabled", False):
        iter_summary = IterSummary(
            iter_num=iter_num,
            bank_snapshot=dict(bank_counts),
            iter_lessons="Bloom clean pilot: attack/noise and iterative hardening skipped.",
        )
        save_iter_summary(iter_summary, output_dir)
        logger.info(f"[iter{iter_num}][Step 7] Bloom pilot mode: skipped attack pattern analysis")
        return iter_summary, []

    # pending slots（供下轮重做）
    bank_entries = load_bank(output_dir)
    _max_retries = getattr(config, "max_slot_retries", None)
    if _max_retries is None:
        _gm = getattr(config, "generation_mode", {})
        _max_retries = _gm.get("max_slot_retries", 3) if isinstance(_gm, dict) else getattr(_gm, "max_slot_retries", 3)
    pending_slots = get_pending_slots(bank_entries, original_slots, max_retries=int(_max_retries), config=config)

    # ── Step 7: Pattern 分析 + 经验生成 ──────────────────────────────────────
    logger.info(f"[iter{iter_num}][Step 7] Computing pattern stats...")
    level_by_qid = {vr.qid: vr.level for vr in validation_results}
    domain_by_qid = {
        vr.qid: questions_by_qid[vr.qid].attack_patterns_used[0]
                 if vr.qid in questions_by_qid and questions_by_qid[vr.qid].attack_patterns_used
                 else "unknown"
        for vr in validation_results
    }
    # 从 slot 提取 recipe
    slots_by_qid = {
        q.qid: original_slots.get(q.slot_id)
        for q in questions_by_qid.values()
    }
    recipe_by_qid = {
        qid: (slots_by_qid[qid].attack_recipe if slots_by_qid.get(qid) else "")
        for qid in questions_by_qid
    }

    pattern_stats = compute_pattern_stats(
        validation_results, level_by_qid, domain_by_qid, recipe_by_qid
    )

    lessons = prev_lessons
    try:
        lessons, _ = await generate_iter_lessons(pattern_stats, prev_lessons, llm)
        logger.info(f"[iter{iter_num}][Step 7] Lessons: {lessons[:100]}...")
    except Exception as e:
        logger.warning(f"[iter{iter_num}][Step 7] generate_iter_lessons failed: {e}")

    recommendations = update_slot_recommendations(pattern_stats)

    iter_summary = IterSummary(
        iter_num=iter_num,
        pattern_stats=list(pattern_stats.values()),
        iter_lessons=lessons,
        next_iter_recommendations=recommendations,
        bank_snapshot=dict(bank_counts),
    )
    save_iter_summary(iter_summary, output_dir)
    logger.info(f"[iter{iter_num}][Step 7] Summary saved")

    return iter_summary, pending_slots


# ─── 终止条件检查 ────────────────────────────────────────────────────────────

def should_stop(
    iter_num: int,
    config,
    bank_counts: dict[str, int],
    iter_summaries: list[IterSummary],
    pending_slots: list[Slot],
    gen_mode: str,
    switch_at: int,
    chunks: Optional[list[KnowledgeChunk]] = None,
    all_slots: Optional[list[Slot]] = None,
) -> tuple[bool, str]:
    """
    检查是否达到任意终止条件。
    Returns (should_stop: bool, reason: str)
    """
    target_counts = _get_target_counts(config)
    coverage_target = float(getattr(getattr(config, "bloom_pilot", None), "primary_coverage_target_rate", 0.0) or 0.0)
    coverage_met = True
    coverage_detail = ""
    if coverage_target > 0 and chunks is not None and all_slots is not None:
        cov = coverage_summary(chunks, all_slots)
        coverage_met = cov["primary_coverage_rate"] >= coverage_target
        coverage_detail = (
            f"; primary coverage {cov['primary_covered_chunks']}/{cov['total_chunks']} "
            f"({cov['primary_coverage_rate']:.2%}, target {coverage_target:.2%})"
        )

    # 条件 1：所有目标达成
    if all_targets_met(bank_counts, target_counts) and coverage_met:
        return True, "all targets met" + coverage_detail

    # 条件 2：max_iters 用完
    max_iters = getattr(config, "max_iters", 10)
    if iter_num >= max_iters:
        return True, f"max_iters={max_iters} reached"

    # 条件 3：pure iterative 模式下 pending 队列为空 + hard_rate 连续 2 轮无提升
    # hybrid 模式允许回退到 fresh，因此不应在这里提前终止。
    if gen_mode == "iterative" and iter_num >= switch_at:
        if not pending_slots:
            # 检查最近 2 轮的 hard_rate 是否停滞
            if len(iter_summaries) >= 2:
                hard_now = bank_counts.get("HARD_L234", 0) + bank_counts.get("HARD_RESISTANT", 0)
                prev_summary = iter_summaries[-2]
                hard_prev = prev_summary.bank_snapshot.get("HARD_L234", 0) + \
                             prev_summary.bank_snapshot.get("HARD_RESISTANT", 0)
                if hard_now <= hard_prev:
                    return True, "pending queue empty + hard_rate stagnant 2 iters"

    return False, ""


def _get_target_counts(config) -> dict[str, int]:
    """从 config 提取 target_counts（支持 dataclass 和 dict）。"""
    tc = getattr(config, "target_counts", {})
    if isinstance(tc, dict):
        return tc
    return {k: v for k, v in tc.__dict__.items()} if hasattr(tc, "__dict__") else {}


# ─── 主循环 ────────────────────────────────────────────────────────────────

async def main_loop(args: argparse.Namespace) -> None:
    # ── 配置加载 ─────────────────────────────────────────────────────────────
    config = load_config(args.config)
    output_dir = config.output_dir

    # ── 日志 ─────────────────────────────────────────────────────────────────
    log_cfg = getattr(config, "logging", {})
    if isinstance(log_cfg, dict):
        log_level = log_cfg.get("level", "INFO")
        use_rich = log_cfg.get("rich_console", True)
    else:
        log_level = getattr(log_cfg, "level", "INFO")
        use_rich = getattr(log_cfg, "rich_console", True)
    setup_logging(output_dir, log_level, use_rich)
    logger.info(f"=== CBP Bench v7 — exp_id={config.exp_id} ===")

    # ── 监控服务 ─────────────────────────────────────────────────────────────
    monitoring = getattr(config, "monitoring", {})
    monitoring_enabled = monitoring.get("enabled", False) if isinstance(monitoring, dict) else getattr(monitoring, "enabled", False)
    if args.monitor or monitoring_enabled:
        start_monitor_thread(config)

    # ── 断点恢复状态 ─────────────────────────────────────────────────────────
    state = ExperimentState.load_or_create(config.exp_id, output_dir)
    start_iter = state.current_iter
    resume_iter = start_iter
    resume_step = state.current_step

    if args.resume:
        logger.info(f"[Resume] Resuming from iter={resume_iter} step={resume_step}")
    else:
        start_iter = 0
        resume_iter = 0
        resume_step = ""
        state = ExperimentState(exp_id=config.exp_id)

    # ── --from-iter 覆盖：强制从指定 iter 重新开始 ─────────────────────────
    from_iter_n = getattr(args, "from_iter", None)
    if from_iter_n is not None:
        if not args.resume:
            logger.error("[--from-iter] 必须与 --resume 一起使用。退出。")
            sys.exit(1)
        if from_iter_n < 1:
            logger.error(f"[--from-iter] iter 编号必须 ≥ 1，收到 {from_iter_n}。")
            sys.exit(1)
        logger.info(f"[--from-iter] 强制从 iter {from_iter_n} 开始（覆盖 state.json 的 current_iter）")
        logger.info(f"  如需完全重新运行 iter {from_iter_n}，请先删除 output/{config.exp_id}/iter{from_iter_n}/ 目录")
        # 将 start_iter 设置为 N-1，让循环从 N 开始
        start_iter = from_iter_n - 1
        resume_iter = start_iter
        resume_step = "step7_done"
        state.current_iter = start_iter
        state.current_step = "step7_done"
        state.save(output_dir)

    state.max_iters = config.max_iters  # 写入供监控前端展示

    # ── LLM Client ───────────────────────────────────────────────────────────
    llm = LLMClient(config)

    # ── Step 0: 知识库加载（仅首轮）─────────────────────────────────────────
    state.current_step = "step0_load"
    state.save(output_dir)
    chunks = step0_load_knowledge(config)

    # ── Step 1: 预筛（run_prescreen 内置 resume，已筛过的 chunk 直接从缓存读取）
    state.current_step = "step1_prescreen"
    state.save(output_dir)
    chunks = await step1_prescreen(chunks, config, llm)

    if not chunks:
        logger.error("[Step 1] No accepted chunks after prescreen! Exiting.")
        sys.exit(1)

    # ── 迭代循环 ──────────────────────────────────────────────────────────────
    gen_mode_cfg = getattr(config, "generation_mode", {})
    gen_mode = gen_mode_cfg.get("mode", "fresh") if isinstance(gen_mode_cfg, dict) else getattr(gen_mode_cfg, "mode", "fresh")
    switch_at = gen_mode_cfg.get("hybrid_switch_at_iter", 4) if isinstance(gen_mode_cfg, dict) else getattr(gen_mode_cfg, "hybrid_switch_at_iter", 4)

    iter_summaries: list[IterSummary] = []
    prev_lessons = ""
    prev_summary_dict: Optional[dict] = None
    pending_slots: list[Slot] = []
    original_slots: dict[str, Slot] = {}

    # 加载历史 iter summaries（resume 时）
    for past_iter in range(1, start_iter + 1):
        s = load_iter_summary(output_dir, past_iter)
        if s:
            iter_summaries.append(s)
            prev_lessons = s.iter_lessons
            prev_summary_dict = {
                "next_iter_recommendations": s.next_iter_recommendations,
            }

    if args.resume and start_iter > 0:
        original_slots = _load_historical_original_slots(output_dir, start_iter)
        pending_slots = _rebuild_pending_slots_for_resume(output_dir, original_slots, config)
        logger.info(
            f"[Resume] Restored {len(original_slots)} historical slots and {len(pending_slots)} pending retry slots"
        )

    max_iters = getattr(config, "max_iters", 10)
    # 若 resume 时处于某个 iter 中途（step4/step5/step6/step7），则从该 iter 重新开始
    # （gen/qc/validator 内部均支持 resume，会跳过已完成的 qid）
    mid_iter_steps = {"step3_generate", "step4_qc", "step5_validate", "step6_bank", "step7_lessons"}
    if args.resume and resume_iter > 0 and resume_step in mid_iter_steps:
        loop_start = resume_iter
        logger.info(f"[Resume] Detected mid-iter crash at iter={resume_iter} step={resume_step}, re-running iter from step3")
    else:
        loop_start = start_iter + 1
    for iter_num in range(loop_start, max_iters + 1):
        logger.info(f"\n{'='*60}\n[Iter {iter_num}/{max_iters}] Starting\n{'='*60}")

        # 更新 state
        state.current_iter = iter_num
        state.current_step = "step2_slot_plan"
        state.bank_counts = dict(get_bank_counts(output_dir))
        state.save(output_dir)

        # ── Step 2: Slot Planning ──────────────────────────────────────────
        # 优先使用 wiki 累积经验；wiki 尚不存在时退回 prev_lessons 单字符串
        wiki_ctx = get_wiki_prompt_context(output_dir)
        if wiki_ctx:
            iter_lessons_list = [wiki_ctx]
        else:
            iter_lessons_list = [prev_lessons] if prev_lessons else None
        slots = step2_plan_slots(
            chunks=chunks,
            config=config,
            iter_num=iter_num,
            prev_summary=prev_summary_dict,
            output_dir=output_dir,
            pending_slots=pending_slots if iter_num > 1 else None,
        )
        original_slots.update({s.slot_id: s for s in slots})

        if not slots:
            logger.warning(f"[iter{iter_num}] No slots to process, stopping")
            break

        # ── Steps 3-5: 生成 + QC + 验证 ──────────────────────────────────
        state.current_step = "step3_generate"
        state.save(output_dir)

        validation_results, questions_by_qid, thinking_by_qid = await run_one_iter(
            iter_num=iter_num,
            slots=slots,
            chunks=chunks,
            config=config,
            llm=llm,
            output_dir=output_dir,
            iter_lessons=iter_lessons_list,
            state=state,
        )
        # Bloom supplement slots are appended inside run_one_iter; register them
        # before bank/update logic so resume and pending-slot tracking stay complete.
        original_slots.update({s.slot_id: s for s in slots})

        # ── Step 6-7: Bank + Analysis ──────────────────────────────────────
        state.current_step = "step6_bank"
        state.save(output_dir)

        iter_summary, new_pending_slots = await run_bank_and_analysis(
            iter_num=iter_num,
            validation_results=validation_results,
            questions_by_qid=questions_by_qid,
            thinking_by_qid=thinking_by_qid,
            output_dir=output_dir,
            config=config,
            llm=llm,
            prev_lessons=prev_lessons,
            original_slots=original_slots,
            chunks_by_id={c.chunk_id: c for c in chunks},
            slot_to_chunk_id={s.slot_id: s.chunk_id for s in slots},
        )

        iter_summaries.append(iter_summary)
        pending_slots = new_pending_slots
        prev_lessons = iter_summary.iter_lessons

        # ── Wiki 更新（非阻塞，失败不中断流程）────────────────────────────
        try:
            ingest_iter_to_wiki(output_dir, iter_num)
            logger.info(f"[iter{iter_num}] wiki updated")
        except Exception as _we:
            logger.warning(f"[iter{iter_num}] wiki_ingest failed (non-fatal): {_we}")

        # ── Agent Wiki Lint（每 N 轮一次，0=关闭）──────────────────────────
        lint_freq = getattr(config, "wiki_lint_every_n_iters", 0)
        if lint_freq > 0 and iter_num % lint_freq == 0:
            try:
                lint_result = await agent_lint_wiki(output_dir, llm)
                logger.info(f"[iter{iter_num}] Agent wiki lint report:\n{lint_result}")
            except Exception as _le:
                logger.warning(f"[iter{iter_num}] agent_lint_wiki failed (non-fatal): {_le}")
        prev_summary_dict = {
            "next_iter_recommendations": iter_summary.next_iter_recommendations,
        }

        # ── 更新 state ─────────────────────────────────────────────────────
        bank_counts = get_bank_counts(output_dir)
        state.current_step = "step7_done"
        state.bank_counts = dict(bank_counts)
        state.pending_slot_ids = [s.slot_id for s in pending_slots]
        state.completed_slots += len(slots)
        state.save(output_dir)

        # 打印当前进度
        target_counts = _get_target_counts(config)
        _print_progress(iter_num, bank_counts, target_counts, iter_summary)

        # ── 终止条件 ───────────────────────────────────────────────────────
        stop, reason = should_stop(
            iter_num=iter_num,
            config=config,
            bank_counts=bank_counts,
            iter_summaries=iter_summaries,
            pending_slots=pending_slots,
            gen_mode=gen_mode,
            switch_at=switch_at,
            chunks=chunks,
            all_slots=list(original_slots.values()),
        )
        if stop:
            logger.info(f"\n[Loop] Stopping: {reason}")
            break

    # ── 完成 ─────────────────────────────────────────────────────────────────
    final_counts = get_bank_counts(output_dir)
    logger.info(f"\n=== Experiment complete. Final bank counts: {final_counts} ===")
    _print_final_summary(final_counts, _get_target_counts(config))

    # ── Step 8: Quality Gate + Dataset Export ────────────────────────────────
    qg_role = config.apis.get("quality_gate")
    if qg_role is not None:
        logger.info("\n[Step 8] Starting Quality Gate validation + dataset export...")
        state.current_step = "step8_quality_gate"
        state.save(output_dir)
        qg_cfg = {
            "base_url": qg_role.base_url,
            "api_key": qg_role.api_key,
            "model": qg_role.model,
            "max_concurrency": qg_role.max_concurrency,
            "max_tokens": qg_role.max_tokens,
            "temperature": qg_role.temperature,
        }
        qg_results = await run_quality_gate(
            exp_dir=output_dir,
            output_dir=output_dir,
            qg_cfg=qg_cfg,
            resume=True,
        )
        export_dataset(exp_dir=output_dir, output_dir=output_dir, qg_results=qg_results)
        _run_training_exports(config, output_dir)
        state.current_step = "step8_done"
        state.save(output_dir)
        logger.info("[Step 8] Done. Dataset written to output/{exp_id}/dataset/")
    else:
        logger.info("[Step 8] 'quality_gate' not in apis config — skipped.")
        logger.info("  Run manually: python tools/run_quality_gate.py --config <yaml>")
        # Still run exporter with whatever QG results exist (may be empty)
        export_dataset(exp_dir=output_dir, output_dir=output_dir, qg_results=None)
        _run_training_exports(config, output_dir)

    # ── Step 9: 生成 Final Report ───────────────────────────────────────
    try:
        from tools.gen_final_report import generate_final_report  # noqa: E402
        report_path = generate_final_report(config.exp_id)
        logger.info(f"[Step 9] Final report: {report_path}")
    except Exception as _e:
        logger.warning(f"[Step 9] Final report generation failed (non-fatal): {_e}")

    if getattr(getattr(config, "bloom_pilot", None), "enabled", False):
        try:
            from tools.gen_bloom_report import generate_bloom_report  # noqa: E402
            bloom_report_path = generate_bloom_report(config.exp_id)
            logger.info(f"[Step 9] Bloom diagnostic report: {bloom_report_path}")
        except Exception as _e:
            logger.warning(f"[Step 9] Bloom diagnostic report generation failed (non-fatal): {_e}")

    await llm.close()


def _print_progress(iter_num: int, bank_counts: dict, target_counts: dict, summary: IterSummary) -> None:
    lines = [f"\n[iter{iter_num}] Progress:"]
    for cat, target in sorted(target_counts.items()):
        current = bank_counts.get(cat, 0)
        pct = current / target * 100 if target > 0 else 0
        bar = "█" * min(20, int(pct / 5)) + "░" * (20 - min(20, int(pct / 5)))
        lines.append(f"  {cat:<20} {current:>4}/{target:<4} [{bar}] {pct:5.1f}%")
    if summary.iter_lessons:
        lines.append(f"\n  Lessons: {summary.iter_lessons[:100]}...")
    logger.info("\n".join(lines))


def _run_training_exports(config, output_dir: Path) -> None:
    """Run optional SFT/DPO exports configured under export:."""
    try:
        from tools.export import export_dpo, export_sft, export_summary  # noqa: E402
    except Exception as exc:
        logger.warning(f"[Export] tools.export unavailable, skipping SFT/DPO export: {exc}")
        return

    try:
        entries = load_bank(output_dir)
        export_cfg = getattr(config, "export", None)
        if not export_cfg:
            return

        if getattr(export_cfg, "sft_enabled", False):
            cats = set(getattr(export_cfg, "sft_include_categories", []) or [])
            out_file = output_dir / getattr(export_cfg, "sft_output_file", "export_sft.jsonl")
            export_sft(entries, out_file, include_categories=cats or None)

        if getattr(export_cfg, "dpo_enabled", False):
            out_file = output_dir / getattr(export_cfg, "dpo_output_file", "export_dpo.jsonl")
            export_dpo(entries, out_file)

        export_summary(entries, output_dir / "export_summary.json")
    except Exception as exc:
        logger.warning(f"[Export] SFT/DPO export failed (non-fatal): {exc}")


def _print_final_summary(bank_counts: dict, target_counts: dict) -> None:
    lines = ["\n=== Final Bank Summary ==="]
    for cat, target in sorted(target_counts.items()):
        current = bank_counts.get(cat, 0)
        status = "✓" if current >= target else "✗"
        lines.append(f"  {status} {cat:<20} {current}/{target}")
    other = {k: v for k, v in bank_counts.items() if k not in target_counts}
    if other:
        lines.append("  Other categories (no target):")
        for k, v in other.items():
            lines.append(f"    {k}: {v}")
    logger.info("\n".join(lines))


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CBP Bench v7 Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/experiment.yaml",
        help="Path to experiment.yaml (default: config/experiment.yaml)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last checkpoint (reads state.json)",
    )
    parser.add_argument(
        "--start-from",
        type=str,
        default=None,
        metavar="STEP",
        help="Override start step within current iter (e.g. step4_qc)",
    )
    parser.add_argument(
        "--monitor",
        action="store_true",
        help="Start local SSE monitor server (requires tools/monitor_server.py)",
    )
    parser.add_argument(
        "--from-iter",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Resume experiment but restart from iter N (requires --resume). "
            "Updates state.json to set current_iter=N-1 before running. "
            "To cleanly re-run iter N, also delete output/{exp_id}/iter{N}/ beforehand."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config and validate, then exit without running",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # 配置文件路径处理
    config_path = Path(args.config)
    if not config_path.is_absolute():
        cwd_candidate = Path.cwd() / config_path
        config_path = cwd_candidate if cwd_candidate.exists() else _HERE / config_path
    args.config = str(config_path)

    if args.dry_run:
        config = load_config(args.config)
        print(f"[dry-run] Config loaded OK: exp_id={config.exp_id}, output_dir={config.output_dir}")
        sys.exit(0)

    asyncio.run(main_loop(args))
