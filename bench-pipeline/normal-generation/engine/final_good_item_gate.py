"""
engine/final_good_item_gate.py — Step 5.5: 最终真好题入库门禁

这个 gate 借鉴原 v5 hard-case 复核，但放在 validator 之后、bank 之前。
QC 只能说明题目本身初看可用；最终入库还要结合验证结果和静态语义规则，
拦截坏题、重复题、证据不足题和 Bloom 层级虚高题。

注意：PARAMETRIC_KNOWN 不是默认坏题。它可以作为闭卷能力 control 或
低训练价值样本保留；只有实验配置显式要求 strict context-dependence 时
才会被硬拒。
"""
from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .evidence_pack import materialize_question_context
from .models import KnowledgeChunk, Question, V7Category
from .qc_gate import _bloom_static_failures
from .validator import ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class FinalGoodItemGateResult:
    qid: str
    pass_: bool
    fail_reasons: list[str] = field(default_factory=list)
    warning_reasons: list[str] = field(default_factory=list)
    bloom_level: str = ""
    v7_category: str = ""


_L5_DEFINITION_ONLY_RE = re.compile(
    r"\b(?:means|includes?|does not include|doesn't include|shall not include|"
    r"not include|excludes?|for the avoidance of doubt)\b|"
    r"定义|是指|包括|不包括|不包含|排除|为免(?:生)?疑义",
    re.IGNORECASE,
)

_EXPLICIT_ARBITRATION_RE = re.compile(
    r"\b(?:notwithstanding|prevails?|override|overrides|subject to|in case of conflict|"
    r"where there is a conflict|except where|takes precedence|give priority to|priority)\b|"
    r"优先|冲突|抵触|不一致|以[^。；\n]{1,80}为准|另有规定|尽管|受限于|除非|例外适用|取代|覆盖",
    re.IGNORECASE,
)

_FORBIDDEN_ARBITRATION_WORDING_RE = re.compile(r"仲裁依据|\barbitration basis\b", re.IGNORECASE)
_SOURCE_ARBITRATION_RE = re.compile(r"仲裁|\barbitration\b", re.IGNORECASE)
_PART_V_VI_RE = re.compile(
    r"\bPart\s+(?:V|VI)\b|第\s*[五六]\s*(?:部分|部)",
    re.IGNORECASE,
)


def _metadata_values_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return "\n".join(_metadata_values_text(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(_metadata_values_text(v) for v in value)
    return str(value)


def _question_text_for_static_checks(question: Question) -> str:
    return "\n".join(
        [
            question.body or "",
            question.answer or "",
            question.reference_answer or "",
            question.explanation or "",
            "\n".join(str(r) for r in (question.rubrics or [])),
            _metadata_values_text(question.metadata or {}),
        ]
    )


def _evidence_text(question: Question, chunk: KnowledgeChunk) -> str:
    return "\n".join(
        [
            "\n".join(str(q) for q in (question.source_quotes or [])),
            chunk.content or "",
        ]
    )


def _norm_text(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (text or "").lower())


def _similarity(a: str, b: str) -> float:
    na = _norm_text(a)
    nb = _norm_text(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _quote_similarity(question_a: Question, question_b: Question) -> float:
    quotes_a = [q for q in (question_a.source_quotes or []) if len(_norm_text(str(q))) >= 24]
    quotes_b = [q for q in (question_b.source_quotes or []) if len(_norm_text(str(q))) >= 24]
    if not quotes_a or not quotes_b:
        return 0.0
    return max(_similarity(str(a), str(b)) for a in quotes_a for b in quotes_b)


def _answer_semantic_text(question: Question) -> str:
    """Return answer text, resolving MCQ letters to their choice text."""
    answer = str(question.answer or question.reference_answer or "").strip()
    if question.question_type.upper() == "MCQ" and question.choices:
        key = answer.strip().upper()
        if key in question.choices:
            return str(question.choices.get(key) or "")
    return answer


def _static_semantic_reasons(question: Question, chunk: KnowledgeChunk) -> list[str]:
    reasons: list[str] = []

    question_text = _question_text_for_static_checks(question)
    evidence_text = _evidence_text(question, chunk)
    if _FORBIDDEN_ARBITRATION_WORDING_RE.search(question_text) and not _SOURCE_ARBITRATION_RE.search(evidence_text):
        reasons.append(
            "Static semantic gate: uses '仲裁依据/arbitration basis' although the source is not an arbitration context; use explicit priority/exception/version basis instead"
        )

    bloom_level = getattr(question, "bloom_level", "") or ""
    if bloom_level in {"L4", "L5"}:
        support_text = "\n".join(
            [
                question.answer or "",
                question.reference_answer or "",
                question.explanation or "",
                "\n".join(str(q) for q in (question.source_quotes or [])),
                _metadata_values_text(question.metadata or {}),
            ]
        )
        if _PART_V_VI_RE.search(support_text) and not _PART_V_VI_RE.search(question.body or ""):
            reasons.append(
                "Static semantic gate: answer/evidence depends on a Part V/VI scope condition, but the question body does not state that scope trigger"
            )

    return reasons


def _duplicate_reasons(question: Question, accepted_questions: list[Question]) -> list[str]:
    level = getattr(question, "bloom_level", "") or question.level
    answer_key = _norm_text(_answer_semantic_text(question))
    for prev in accepted_questions:
        prev_level = getattr(prev, "bloom_level", "") or prev.level
        if prev_level != level:
            continue

        body_sim = _similarity(question.body, prev.body)
        quote_sim = _quote_similarity(question, prev)
        prev_answer_key = _norm_text(_answer_semantic_text(prev))
        same_answer = bool(answer_key and prev_answer_key and answer_key == prev_answer_key)
        answer_sim = _similarity(_answer_semantic_text(question), _answer_semantic_text(prev))

        if body_sim >= 0.82:
            return [f"Duplicate gate: near-duplicate body of already kept item {prev.qid} (similarity={body_sim:.2f})"]
        if same_answer and body_sim >= 0.70:
            return [f"Duplicate gate: same answer and very similar body to already kept item {prev.qid} (similarity={body_sim:.2f})"]
        if level == "L1" and same_answer and quote_sim >= 0.92:
            return [f"Duplicate gate: L1 repeats the same source fact as already kept item {prev.qid} (quote_similarity={quote_sim:.2f})"]
        if level != "L1" and quote_sim >= 0.98 and answer_sim >= 0.25:
            return [f"Duplicate gate: repeats nearly identical evidence and answer pattern as already kept item {prev.qid} (quote_similarity={quote_sim:.2f}, answer_similarity={answer_sim:.2f})"]
        if quote_sim >= 0.96 and body_sim >= 0.55:
            return [f"Duplicate gate: repeats the same evidence and similar task as already kept item {prev.qid}"]

    return []


def _bloom_gate_enabled(question: Question, config) -> bool:
    if not getattr(question, "bloom_level", ""):
        return False
    bloom_cfg = getattr(config, "bloom_pilot", None)
    if bloom_cfg is None:
        return True
    return bool(getattr(bloom_cfg, "enabled", True))


def _chunk_for_question(
    question: Question,
    chunks_by_id: dict[str, KnowledgeChunk],
    slot_to_chunk_id: Optional[dict[str, str]] = None,
) -> Optional[KnowledgeChunk]:
    materialized = materialize_question_context(question, chunks_by_id, slot_to_chunk_id)
    if materialized is not None:
        return materialized
    if slot_to_chunk_id:
        cid = slot_to_chunk_id.get(question.slot_id)
        if cid and cid in chunks_by_id:
            return chunks_by_id[cid]
    for cid in getattr(question, "source_chunk_ids", []) or []:
        if cid in chunks_by_id:
            return chunks_by_id[cid]
    for cid, chunk in chunks_by_id.items():
        if cid and cid in question.slot_id:
            return chunk
    return None


def _l5_level_inflation_reasons(question: Question, chunk: KnowledgeChunk) -> list[str]:
    """Reject L5 cases that are only definition inclusion/exclusion or timing application."""
    if (getattr(question, "bloom_level", "") or "") != "L5":
        return []

    metadata = getattr(question, "metadata", {}) or {}
    priority_basis = str(metadata.get("priority_basis") or metadata.get("arbitration_basis") or "").strip()
    text = "\n".join([
        question.body or "",
        question.answer or "",
        question.explanation or "",
        priority_basis,
        "\n".join(str(q) for q in (getattr(question, "source_quotes", []) or [])),
    ])

    # A real L5 needs an explicit material-level priority/conflict/exception
    # marker. A term definition's "includes / does not include" is usually
    # L3/L4 definition application, not evaluation.
    if not _EXPLICIT_ARBITRATION_RE.search(text):
        return ["L5 level inflation: no explicit conflict/priority/exception arbitration marker in material-backed text"]

    if _L5_DEFINITION_ONLY_RE.search(text):
        basis_is_only_definition = bool(priority_basis) and _L5_DEFINITION_ONLY_RE.search(priority_basis)
        basis_has_arbitration = bool(priority_basis) and _EXPLICIT_ARBITRATION_RE.search(priority_basis)
        if basis_is_only_definition and not basis_has_arbitration:
            return ["L5 level inflation: single term definition inclusion/exclusion is not enough for Evaluate"]

    return []


def evaluate_final_good_item(
    question: Question,
    chunk: KnowledgeChunk,
    validation_result: ValidationResult,
    config,
) -> FinalGoodItemGateResult:
    """
    Evaluate one question before it is admitted to bank.jsonl.

    Non-Bloom attack/noise experiments are left untouched here; their quality
    path remains QC + validator categories.
    """
    bloom_level = getattr(question, "bloom_level", "") or ""
    category = validation_result.v7_category
    if not _bloom_gate_enabled(question, config):
        return FinalGoodItemGateResult(
            qid=question.qid,
            pass_=True,
            bloom_level=bloom_level,
            v7_category=category.value,
        )

    fail_reasons: list[str] = []
    warning_reasons: list[str] = []

    fail_reasons.extend(_bloom_static_failures(question, chunk))
    fail_reasons.extend(_l5_level_inflation_reasons(question, chunk))
    fail_reasons.extend(_static_semantic_reasons(question, chunk))

    bloom_cfg = getattr(config, "bloom_pilot", None)
    reject_parametric_known_levels = set(getattr(bloom_cfg, "reject_parametric_known_levels", []) or [])
    strict_min_closed_score = float(getattr(bloom_cfg, "strict_parametric_known_min_closed_score", 1.0) or 1.0)

    if category == V7Category.REASONING_OR_TASK_GAP:
        warning_reasons.append(
            "Final gate warning: context-use failure research sample; closed-book failed and clean context still did not rescue"
        )
    elif category == V7Category.CONTEXT_DEGRADED_OR_JUDGE_ISSUE:
        warning_reasons.append(
            "Final gate warning: context-degraded or judge-instability research sample; keep for failure analysis before attack expansion"
        )
    elif category == V7Category.PARAMETRIC_KNOWN and bloom_level != "L1":
        if bloom_level in reject_parametric_known_levels:
            closed_score = (
                float(validation_result.closed_result.score)
                if validation_result.closed_result is not None and validation_result.closed_result.score is not None
                else 0.0
            )
            if closed_score >= strict_min_closed_score:
                fail_reasons.append(
                    "Final gate: model already knows this without context; strict context-dependence requires closed-book failure"
                )
            else:
                warning_reasons.append(
                    "Final gate warning: partial closed-book answer kept because it did not reach the configured strict parametric-known score"
                )
        else:
            warning_reasons.append("Final gate warning: model already knows this without context; useful as control but not context-rescued")

    return FinalGoodItemGateResult(
        qid=question.qid,
        pass_=not fail_reasons,
        fail_reasons=fail_reasons,
        warning_reasons=warning_reasons,
        bloom_level=bloom_level,
        v7_category=category.value,
    )


def filter_final_good_items(
    validation_results: list[ValidationResult],
    questions_by_qid: dict[str, Question],
    chunks_by_id: dict[str, KnowledgeChunk],
    slot_to_chunk_id: Optional[dict[str, str]],
    output_dir: Path,
    config,
    existing_questions: Optional[list[Question]] = None,
) -> tuple[list[ValidationResult], list[ValidationResult]]:
    """
    Filter validation results before bank update.

    Writes `step5_final_good_item_gate.jsonl` in the iter directory. The file is
    append-only so supplement rounds can add records without disturbing earlier
    evidence.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    gate_path = output_dir / "step5_final_good_item_gate.jsonl"

    kept: list[ValidationResult] = []
    rejected: list[ValidationResult] = []
    records: list[dict] = []
    accepted_questions: list[Question] = list(existing_questions or [])

    for vr in validation_results:
        question = questions_by_qid.get(vr.qid)
        if question is None:
            rejected.append(vr)
            records.append({
                "qid": vr.qid,
                "pass": False,
                "fail_reasons": ["Final gate: question object missing before bank"],
                "warning_reasons": [],
                "bloom_level": vr.bloom_level,
                "v7_category": vr.v7_category.value,
            })
            continue

        chunk = _chunk_for_question(question, chunks_by_id, slot_to_chunk_id)
        if chunk is None:
            rejected.append(vr)
            records.append({
                "qid": vr.qid,
                "pass": False,
                "fail_reasons": ["Final gate: source chunk missing before bank"],
                "warning_reasons": [],
                "bloom_level": getattr(question, "bloom_level", ""),
                "v7_category": vr.v7_category.value,
            })
            continue

        gate = evaluate_final_good_item(question, chunk, vr, config)
        if gate.pass_:
            dup_reasons = _duplicate_reasons(question, accepted_questions)
            if dup_reasons:
                gate.pass_ = False
                gate.fail_reasons.extend(dup_reasons)

        if gate.pass_:
            kept.append(vr)
            accepted_questions.append(question)
        else:
            rejected.append(vr)

        records.append({
            "qid": gate.qid,
            "pass": gate.pass_,
            "fail_reasons": gate.fail_reasons,
            "warning_reasons": gate.warning_reasons,
            "bloom_level": gate.bloom_level,
            "v7_category": gate.v7_category,
        })

    with open(gate_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if rejected:
        logger.info(
            f"[FinalGoodItemGate] kept={len(kept)} rejected={len(rejected)} "
            f"reasons={[r['fail_reasons'][0] for r in records if not r['pass']][:5]}"
        )
    else:
        logger.info(f"[FinalGoodItemGate] kept={len(kept)} rejected=0")

    return kept, rejected
