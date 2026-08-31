"""
engine/bank.py — Step 6: Bank 管理 + State 机制

职责：
1. update_bank：将通过 QC 的题按 V7Category 写 status 后入 bank
2. load_bank / get_bank_counts：读取累计 bank
3. get_pending_slots：从 bank 中提取 RETRY_SLOT（A类，status=retry）条目，去重后供下轮换配方重做
4. ExperimentState：实验断点状态，load/save state.json
5. save_iter_delta：写 iter{N}/step6_bank_delta.jsonl
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .evidence_pack import materialize_question_context
from .models import (
    BankEntry,
    CATEGORY_STATUS,
    CostSummary,
    EvalResult,
    Question,
    Slot,
    SlotStatus,
    V7Category,
)
from .validator import ValidationResult

if TYPE_CHECKING:
    from .config_loader import ExperimentConfig

logger = logging.getLogger(__name__)


# ─── ExperimentState（断点 state.json）────────────────────────────────────────

@dataclass
class ExperimentState:
    exp_id: str
    current_iter: int = 0
    current_step: str = "step3_generate"     # 当前执行到的步骤
    pending_slot_ids: list[str] = field(default_factory=list)
    bank_counts: dict[str, int] = field(default_factory=dict)
    completed_slots: int = 0
    last_updated: str = ""
    max_iters: int = 0                       # 方便监控前端显示 Iter N / max_iters

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.last_updated = datetime.now(timezone.utc).isoformat()
        path = output_dir / "state.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "exp_id": self.exp_id,
                    "current_iter": self.current_iter,
                    "current_step": self.current_step,
                    "pending_slots": self.pending_slot_ids,
                    "bank_counts": self.bank_counts,
                    "completed_slots": self.completed_slots,
                    "max_iters": self.max_iters,
                    "last_updated": self.last_updated,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.debug(f"[State] Saved: iter={self.current_iter} step={self.current_step}")

    @classmethod
    def load(cls, output_dir: Path) -> "ExperimentState":
        path = output_dir / "state.json"
        if not path.exists():
            raise FileNotFoundError(f"state.json not found at {path}")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            exp_id=data.get("exp_id", ""),
            current_iter=data.get("current_iter", 0),
            current_step=data.get("current_step", "step3_generate"),
            pending_slot_ids=data.get("pending_slots", []),
            bank_counts=data.get("bank_counts", {}),
            completed_slots=data.get("completed_slots", 0),
            max_iters=data.get("max_iters", 0),
            last_updated=data.get("last_updated", ""),
        )

    @classmethod
    def load_or_create(cls, exp_id: str, output_dir: Path) -> "ExperimentState":
        try:
            return cls.load(output_dir)
        except FileNotFoundError:
            return cls(exp_id=exp_id)


# ─── BankEntry 序列化 ─────────────────────────────────────────────────────────

_BLOOM_RESEARCH_TRACK_DESCRIPTIONS = {
    "parametric_control": "Closed-book answer is already fully correct; useful mainly as a control/calibration item.",
    "knowledge_gap": "Closed-book answer is wrong; useful for studying parametric knowledge gaps.",
    "context_rescue_strong": "Closed-book answer is wrong and clean-context answer is fully correct.",
    "context_precision_gain": "Closed-book answer is partial, while clean context improves it to a full answer.",
    "context_partial_gain": "Clean context improves the answer but still does not fully solve the item.",
    "context_use_failure": "Closed-book and clean-context answers are both wrong; inspect reasoning, task clarity, and rubric.",
    "context_degraded_or_ambiguous": "Clean-context answer is worse than closed-book; inspect context interference, ambiguity, and judge stability.",
}


def _score_value(result: Optional[EvalResult]) -> Optional[float]:
    if result is None or result.score is None:
        return None
    try:
        return float(result.score)
    except (TypeError, ValueError):
        return None


def _bloom_research_value_label(
    question: Question,
    category: V7Category,
    closed_score: Optional[float],
    open_score: Optional[float],
) -> str:
    bloom_level = getattr(question, "bloom_level", "") or question.level
    if bloom_level == "L1":
        if category == V7Category.PARAMETRIC_UNKNOWN:
            return "knowledge_gap"
        return "parametric_control"

    if category == V7Category.CONTEXT_RESCUED:
        return "context_rescue_strong" if (closed_score or 0.0) <= 0 and (open_score or 0.0) >= 2 else "context_partial_gain"
    if category == V7Category.PARAMETRIC_KNOWN:
        if closed_score is not None and open_score is not None and open_score > closed_score:
            return "context_precision_gain"
        return "parametric_control"
    if category == V7Category.REASONING_OR_TASK_GAP:
        return "context_use_failure"
    if category == V7Category.CONTEXT_DEGRADED_OR_JUDGE_ISSUE:
        return "context_degraded_or_ambiguous"
    if category == V7Category.PARAMETRIC_UNKNOWN:
        return "knowledge_gap"
    return category.value.lower()


def _annotate_bloom_research_track(
    question: Question,
    category: V7Category,
    closed_result: Optional[EvalResult] = None,
    open_result: Optional[EvalResult] = None,
) -> None:
    closed_score = _score_value(closed_result)
    open_score = _score_value(open_result)
    name = _bloom_research_value_label(question, category, closed_score, open_score)
    description = _BLOOM_RESEARCH_TRACK_DESCRIPTIONS.get(name, "")
    metadata = dict(question.metadata or {})
    metadata["research_track"] = name
    metadata["research_value_label"] = name
    metadata["research_track_description"] = description
    metadata["closed_score"] = closed_score
    metadata["context_score"] = open_score
    metadata["score_delta"] = (
        round(open_score - closed_score, 4)
        if closed_score is not None and open_score is not None
        else None
    )
    question.metadata = metadata


def _eval_result_to_dict(er: Optional[EvalResult]) -> Optional[dict]:
    if er is None:
        return None
    d = {"mode": er.mode, "score": er.score, "model_answer": er.model_answer, "judge_reason": er.judge_reason}
    if er.thinking is not None:
        d["thinking"] = er.thinking
    return d


def _bank_entry_to_record(entry: BankEntry) -> dict:
    q = entry.question
    pilot_label = entry.pilot_diagnostic_label or q.pilot_diagnostic_label
    base_quality_gates = entry.base_quality_gates or q.base_quality_gates
    return {
        "qid": entry.qid,
        "v7_category": entry.v7_category.value,
        "status": entry.status,
        "iter_created": entry.iter_created,
        "level": q.level,
        "bloom_level": q.bloom_level,
        "bloom_standard_level": q.bloom_standard_level,
        "question_type": q.question_type,
        "slot_id": q.slot_id,
        "body": q.body,
        "choices": q.choices,
        "answer": q.answer,
        "reference_answer": q.reference_answer,
        "explanation": q.explanation,
        "hint": q.hint,
        "rubrics": q.rubrics,
        "rubric_items": q.rubric_items,
        "source_chunk_ids": q.source_chunk_ids,
        "source_quotes": q.source_quotes,
        "context": entry.context,
        "kb_line_refs": q.kb_line_refs,
        "attack_patterns_used": q.attack_patterns_used,
        "attack_family": q.attack_family,
        "attack_variant": q.attack_variant,
        "attack_level": q.attack_level,
        "noise_context": q.noise_context,
        "attack_notes": q.attack_notes,
        "metadata": q.metadata,
        "pilot_diagnostic_label": pilot_label,
        "base_quality_gates": base_quality_gates,
        "gen_thinking": entry.gen_thinking,
        "open_result": _eval_result_to_dict(entry.open_result),      # L1 开卷
        "closed_result": _eval_result_to_dict(entry.closed_result),  # L0/L1 闭卷
        "context_result": _eval_result_to_dict(entry.context_result), # L234 context-only
        "hint_result": _eval_result_to_dict(entry.hint_result),      # L234 context+hint
        "cost_summary": {
            "total_cost_usd": entry.cost_summary.total_cost_usd,
            "total_chars": entry.cost_summary.total_chars,
        } if entry.cost_summary else None,
    }


def _record_to_bank_entry(rec: dict) -> BankEntry:
    """从 JSON record 重建 BankEntry（用于 load_bank）。支持旧分类名称向后兼容。"""
    # 旧名称向后兼容 mapping（只读不写）
    _LEGACY_CATEGORY_MAP = {
        "HARD_RESISTANT": "HARD_EXTREME",  # 旧 HARD_RESISTANT（ctx✗ hint✗）→ 新 HARD_EXTREME
        "HARD_L1": "MISLEADING",           # 非常早期的旧名称
        "MEDIUM_EASY": "MEDIUM_L234",      # 旧 MEDIUM_EASY → MEDIUM_L234
    }
    raw_cat = rec.get("v7_category", "MISLEADING")
    cat_str = _LEGACY_CATEGORY_MAP.get(raw_cat, raw_cat)

    def _to_eval(d: Optional[dict]) -> Optional[EvalResult]:
        if not d:
            return None
        return EvalResult(
            mode=d["mode"],
            score=float(d["score"]),
            model_answer=d.get("model_answer", ""),
            judge_reason=d.get("judge_reason", ""),
            thinking=d.get("thinking"),
        )

    q = Question(
        qid=rec["qid"],
        slot_id=rec.get("slot_id", ""),
        level=rec["level"],
        question_type=rec["question_type"],
        body=rec["body"],
        answer=rec["answer"],
        explanation=rec["explanation"],
        hint=rec.get("hint", ""),
        kb_line_refs=rec.get("kb_line_refs", []),
        attack_patterns_used=rec.get("attack_patterns_used", []),
        rubrics=rec.get("rubrics", []),
        thinking=None,
        choices=rec.get("choices", {}) or {},
        source_chunk_ids=rec.get("source_chunk_ids", []) or [],
        source_quotes=rec.get("source_quotes", []) or [],
        reference_answer=rec.get("reference_answer", "") or rec.get("answer", ""),
        rubric_items=rec.get("rubric_items", []) or rec.get("rubrics", []) or [],
        bloom_level=rec.get("bloom_level", "") or "",
        bloom_standard_level=rec.get("bloom_standard_level", "") or "",
        base_quality_gates=rec.get("base_quality_gates", {}) or {},
        pilot_diagnostic_label=rec.get("pilot_diagnostic_label", "") or "",
        attack_family=rec.get("attack_family"),
        attack_variant=rec.get("attack_variant"),
        attack_level=rec.get("attack_level"),
        noise_context=rec.get("noise_context"),
        attack_notes=rec.get("attack_notes"),
        metadata=rec.get("metadata", {}) or {},
    )

    cost = None
    if rec.get("cost_summary"):
        from .models import CostSummary
        cs = rec["cost_summary"]
        cost = CostSummary(qid=rec["qid"])
        cost.total_cost_usd = cs.get("total_cost_usd", 0.0)
        cost.total_chars = cs.get("total_chars", 0)

    # 对于 L234 记录：优先读取 context_result，再回通属于 open_result（向后兼容）
    level = rec.get("level", "")
    raw_ctx = rec.get("context_result") or (rec.get("open_result") if level in ("L2B", "L3", "L4") else None)
    raw_open = rec.get("open_result") if level not in ("L2B", "L3", "L4") else None

    return BankEntry(
        qid=rec["qid"],
        v7_category=V7Category(cat_str),
        status=rec["status"],
        question=q,
        context=rec.get("context", ""),
        open_result=_to_eval(raw_open),
        closed_result=_to_eval(rec.get("closed_result")),
        context_result=_to_eval(raw_ctx),
        hint_result=_to_eval(rec.get("hint_result")),
        gen_thinking=rec.get("gen_thinking"),
        cost_summary=cost,
        iter_created=rec.get("iter_created", 0),
        pilot_diagnostic_label=rec.get("pilot_diagnostic_label", "") or "",
        base_quality_gates=rec.get("base_quality_gates", {}) or {},
    )


# ─── Bank 核心操作 ────────────────────────────────────────────────────────────

def build_bank_entries(
    validation_results: list[ValidationResult],
    questions_by_qid: dict[str, Question],
    thinking_by_qid: dict[str, Optional[str]],
    cost_by_qid: dict[str, Optional[CostSummary]],
    iter_num: int,
    chunks_by_id: Optional[dict] = None,
    slot_to_chunk_id: Optional[dict[str, str]] = None,
) -> list[BankEntry]:
    """
    将 ValidationResult 列表转为 BankEntry 列表（用于 update_bank 写入）。

    Args:
        validation_results: Step 5 输出
        questions_by_qid: qid → Question（Step 3 输出）
        thinking_by_qid: qid → thinking str（generator 提取）
        cost_by_qid: qid → CostSummary（Step 4 + 5 成本汇总）
        iter_num: 当前迭代轮次
        chunks_by_id: chunk_id → KnowledgeChunk（用于写入 context 字段）
        slot_to_chunk_id: slot_id → chunk_id 映射
    """
    entries = []
    for vr in validation_results:
        question = questions_by_qid.get(vr.qid)
        if question is None:
            logger.warning(f"[Bank] Question not found for qid={vr.qid}, skipping")
            continue

        status = CATEGORY_STATUS.get(vr.v7_category, "done")
        if getattr(question, "bloom_level", ""):
            question.pilot_diagnostic_label = vr.pilot_diagnostic_label or vr.v7_category.value
            _annotate_bloom_research_track(question, vr.v7_category, vr.closed_result, vr.open_result)
            minimal_clean = "not_run"
            if vr.open_result is not None:
                minimal_clean = "pass" if vr.open_result.score >= 1 else "needs_review"
            elif vr.closed_result is not None:
                minimal_clean = "closed_only"
            question.base_quality_gates = {
                "format": "pass",
                "evidence_sufficiency": "pass",
                "minimal_clean_solvability": minimal_clean,
                "ambiguity": "pass",
                "rubric_fairness": "pass",
            }

        # 查找对应 chunk 的原始文本
        context = ""
        if chunks_by_id and slot_to_chunk_id:
            chunk = materialize_question_context(question, chunks_by_id, slot_to_chunk_id)
            if chunk:
                context = chunk.content

        entry = BankEntry(
            qid=vr.qid,
            v7_category=vr.v7_category,
            status=status,
            question=question,
            context=context,
            open_result=vr.open_result,
            closed_result=vr.closed_result,
            context_result=vr.context_result,
            hint_result=vr.hint_result,
            gen_thinking=thinking_by_qid.get(vr.qid),
            cost_summary=cost_by_qid.get(vr.qid),
            iter_created=iter_num,
            pilot_diagnostic_label=vr.pilot_diagnostic_label,
            base_quality_gates=question.base_quality_gates,
        )
        entries.append(entry)
    return entries


def update_bank(
    entries: list[BankEntry],
    output_dir: Path,
    iter_num: int,
) -> None:
    """
    将 BankEntry 追加写入累计 bank.jsonl（全局）和 iter{N}/step6_bank_delta.jsonl（本轮增量）。

    append-only，不重写已有条目。
    """
    bank_path = output_dir / "bank.jsonl"
    iter_dir = output_dir / f"iter{iter_num}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    delta_path = iter_dir / "step6_bank_delta.jsonl"

    counts: dict[str, int] = {}
    with open(bank_path, "a", encoding="utf-8") as bf, \
         open(delta_path, "a", encoding="utf-8") as df:
        for entry in entries:
            record = _bank_entry_to_record(entry)
            line = json.dumps(record, ensure_ascii=False)
            bf.write(line + "\n")
            df.write(line + "\n")
            counts[entry.v7_category.value] = counts.get(entry.v7_category.value, 0) + 1

    logger.info(
        f"[iter{iter_num}][Bank] Written {len(entries)} entries. "
        f"Distribution: {counts}"
    )


def load_bank(output_dir: Path) -> list[BankEntry]:
    """读取 bank.jsonl，返回全部 BankEntry 列表。"""
    bank_path = output_dir / "bank.jsonl"
    if not bank_path.exists():
        return []
    entries = []
    with open(bank_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                entries.append(_record_to_bank_entry(rec))
            except Exception as e:
                logger.warning(f"[Bank] Failed to parse bank entry: {e}")
    return entries


def get_bank_counts(output_dir: Path) -> dict[str, int]:
    """快速统计 bank 中各 V7Category 的数量（不需要完整加载）。"""
    bank_path = output_dir / "bank.jsonl"
    if not bank_path.exists():
        return {}
    counts: dict[str, int] = {}
    with open(bank_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cat = rec.get("v7_category", "")
                counts[cat] = counts.get(cat, 0) + 1
            except json.JSONDecodeError:
                pass
    return counts


def get_pending_slots(
    bank_entries: list[BankEntry],
    original_slots: dict[str, Slot],
    max_retries: int = 3,
    config: "ExperimentConfig | None" = None,
) -> list[Slot]:
    """
    从 bank 中提取需要重试的 Slot，返回去重后的列表。

    来源（由 config.generation_mode.retry_source_categories 控制，默认仅 RETRY_SLOT）：
    - RETRY_SLOT：ctx✓ hint✗（B类，hint异常）→ 超过 max_retries 则放弃
    - MEDIUM_L234：ctx✓ hint✓（A类，攻击未穿透）→ 作为 hardening 候选，数量受
      max_medium_l234_per_iter 限制

    毕业去重：
    - 若某 slot_id 最新的 bank entry 已属于 HARD_L234 / HARD_EXTREME，
      则视为"已毕业"，不再放入 pending（不论之前是否有 RETRY_SLOT 记录）

    配方轮换（需传入 config）：
    - 按 retry 次数在该 level 的 (defaults + alternatives) pool 中循环选配方
    """
    # ── 读取 retry_source_categories ────────────────────────────────────────
    retry_source_categories: set[str] = {"RETRY_SLOT"}
    if config is not None:
        gm = getattr(config, "generation_mode", {})
        src_cats = gm.get("retry_source_categories", None) if isinstance(gm, dict) else getattr(gm, "retry_source_categories", None)
        if src_cats:
            retry_source_categories = set(src_cats)

    # ── 建立每个 slot_id 的「最新类别」映射（按 bank 顺序，后覆盖前）─────────
    latest_category: dict[str, V7Category] = {}
    for entry in bank_entries:
        latest_category[entry.question.slot_id] = entry.v7_category

    _GRADUATED = {V7Category.HARD_L234, V7Category.HARD_EXTREME}

    # ── 统计每个 slot_id 的 RETRY_SLOT 历史次数 ──────────────────────────────
    retry_history: dict[str, int] = {}
    for entry in bank_entries:
        if entry.v7_category == V7Category.RETRY_SLOT:
            retry_history[entry.question.slot_id] = retry_history.get(entry.question.slot_id, 0) + 1

    seen_slot_ids: set[str] = set()
    pending: list[Slot] = []
    exhausted: list[str] = []
    graduated_skip: list[str] = []

    # ── Source 1: RETRY_SLOT ──────────────────────────────────────────────────
    if "RETRY_SLOT" in retry_source_categories:
        for entry in bank_entries:
            if entry.v7_category != V7Category.RETRY_SLOT:
                continue
            sid = entry.question.slot_id
            if sid in seen_slot_ids:
                continue
            seen_slot_ids.add(sid)

            # 毕业检查：最新 category 已是 HARD → 不再重试
            if latest_category.get(sid) in _GRADUATED:
                graduated_skip.append(sid)
                logger.info(
                    f"[Bank] slot {sid} graduated to {latest_category[sid].value}, "
                    f"removed from pending"
                )
                continue

            # 超过最大重试次数 → 放弃
            n_retries = retry_history.get(sid, 0)
            if n_retries > max_retries:
                exhausted.append(sid)
                logger.warning(
                    f"[Bank] slot {sid} has {n_retries} RETRY_SLOT records "
                    f"(> max_retries={max_retries}), skipping (marking exhausted)"
                )
                continue

            slot = original_slots.get(sid)
            if slot is None:
                logger.warning(f"[Bank] Original slot not found for slot_id={sid}")
                continue

            slot.status = SlotStatus.RETRY
            slot.iter_count = n_retries
            slot.prev_category = entry.v7_category.value
            slot.last_fail_reason = (
                f"已重试 {n_retries} 次，仍为 RETRY_SLOT（B类：ctx✓ hint✗，hint异常）。"
                f"请换更激进的配方，确保模型无法仅凭 context 作答（目标: ctx✗）。"
            )

            # 配方轮换
            if config is not None:
                level_recipes = config.attack_recipes.get(slot.level, {})
                defaults = level_recipes.get("default", [])
                alternatives = level_recipes.get("alternatives", [])
                all_recipes = defaults + alternatives
                if len(all_recipes) > 1:
                    slot.attack_recipe = all_recipes[n_retries % len(all_recipes)]

            pending.append(slot)

    # ── Source 2: MEDIUM_L234 hardening 候选（全部纳入）────────────────────
    n_medium_added = 0
    if "MEDIUM_L234" in retry_source_categories:
        # 每个 slot_id 只保留最后一次 MEDIUM_L234 记录（按在 bank 中的顺序）
        medium_latest: dict[str, tuple[int, BankEntry]] = {}
        for idx, entry in enumerate(bank_entries):
            if entry.v7_category != V7Category.MEDIUM_L234:
                continue
            sid = entry.question.slot_id
            if sid in seen_slot_ids:
                continue  # 已在 RETRY_SLOT pending 中
            if latest_category.get(sid) in _GRADUATED:
                continue  # 毕业跳过
            # 后出现的覆盖前面的（keep latest per slot_id）
            medium_latest[sid] = (idx, entry)

        # 全部纳入（不限制数量，由 max_questions_per_iter 在生成阶段控制吞吐）
        for _, entry in medium_latest.values():
            sid = entry.question.slot_id
            seen_slot_ids.add(sid)

            slot = original_slots.get(sid)
            if slot is None:
                logger.warning(f"[Bank][MEDIUM_L234] Original slot not found for slot_id={sid}")
                continue

            slot.status = SlotStatus.RETRY
            slot.iter_count = retry_history.get(sid, 0)
            slot.prev_category = V7Category.MEDIUM_L234.value
            slot.last_fail_reason = (
                "MEDIUM_L234 hardening 候选（A类：ctx✓ hint✓，攻击未能穿透 context-only）。"
                "尝试更强攻击配方，目标升级为 HARD_L234/HARD_EXTREME。"
            )

            # hardening 优先用 alternatives（更激进）
            if config is not None:
                level_recipes = config.attack_recipes.get(slot.level, {})
                alternatives = level_recipes.get("alternatives", [])
                defaults = level_recipes.get("default", [])
                all_recipes = alternatives + defaults  # alternatives 优先
                if all_recipes:
                    n_prev = slot.iter_count
                    slot.attack_recipe = all_recipes[n_prev % len(all_recipes)]

            pending.append(slot)
            n_medium_added += 1

    if exhausted:
        logger.info(f"[Bank] {len(exhausted)} slot(s) exhausted (> {max_retries} retries): {exhausted}")
    if graduated_skip:
        logger.info(f"[Bank] {len(graduated_skip)} slot(s) removed (graduated to HARD): {graduated_skip}")
    n_retry = len(pending) - n_medium_added
    logger.info(
        f"[Bank] {len(pending)} slot(s) queued for next iter "
        f"(RETRY_SLOT={n_retry}, MEDIUM_L234={n_medium_added}, "
        f"graduated_skip={len(graduated_skip)}, exhausted={len(exhausted)})"
    )
    return pending


def compute_target_progress(
    bank_counts: dict[str, int],
    target_counts: dict[str, int],
) -> dict[str, dict]:
    """
    计算各 V7Category 相对于目标的完成度。

    Returns:
        dict[category] → {"current": int, "target": int, "done": bool}
    """
    progress = {}
    for cat, target in target_counts.items():
        current = bank_counts.get(cat, 0)
        progress[cat] = {
            "current": current,
            "target": target,
            "done": current >= target,
        }
    return progress


def all_targets_met(
    bank_counts: dict[str, int],
    target_counts: dict[str, int],
) -> bool:
    """判断所有目标类别是否均已达标。"""
    if not target_counts:
        return False
    return all(
        bank_counts.get(cat, 0) >= target
        for cat, target in target_counts.items()
        if target > 0
    )
