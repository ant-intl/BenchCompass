"""
engine/generator.py — Step 3: 基于 Slot + KnowledgeChunk 调用 LLM 生成 Question

功能：
- 逐 slot 生成题目，generator 角色，启用 extract_thinking
- 解析 LLM 返回的 JSON，校验必需字段
- 追加写入 iter{N}/step3_generated.jsonl（resume 支持）
- 发现已有 slot_id 则跳过
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Optional

from .config_loader import ExperimentConfig
from .evidence_pack import materialize_evidence_pack
from .llm_client import LLMClient
from .models import KnowledgeChunk, LLMUsage, Question, Slot
from .prompt_builder import build_gen_prompt
from .rubric_policy import sanitize_rubrics

logger = logging.getLogger(__name__)

# ─── 必须字段 ─────────────────────────────────────────────────────────────────

_REQUIRED_FIELDS = {"body", "answer", "explanation"}
_HINT_REQUIRED_LEVELS = {"L2B", "L3", "L4"}
_BLOOM_LEVELS = {"L1", "L2", "L3", "L4", "L5"}
_GENERATION_ATTEMPTS = 3
_DEFAULT_BLOOM_OPEN_RUBRICS = {
    "L2": ["解释核心概念或规则", "说明该规则的业务含义"],
    "L3": ["识别适用规则或定义", "将规则正确应用到给定场景", "得出明确结论"],
    "L4": ["识别至少两个相关规则或条件", "解释规则或条件之间的关系", "基于关系得出结论"],
    "L5": ["识别需要取舍的两条规则或例外", "说明明确的优先或例外适用依据", "得出正确最终结论"],
}


def _question_from_generated_record(rec: dict) -> Question:
    metadata = dict(rec.get("metadata", {}) or {})
    if rec.get("blueprint") and "blueprint" not in metadata:
        metadata["blueprint"] = rec.get("blueprint") or {}
    return Question(
        qid=rec["qid"],
        slot_id=rec.get("slot_id", ""),
        level=rec.get("level", "") or rec.get("bloom_level", ""),
        question_type=rec.get("question_type", ""),
        body=rec.get("body", ""),
        answer=rec.get("answer", ""),
        explanation=rec.get("explanation", ""),
        hint=rec.get("hint", "") or "",
        choices=rec.get("choices", {}) or {},
        source_chunk_ids=rec.get("source_chunk_ids", []) or [],
        source_quotes=rec.get("source_quotes", []) or [],
        reference_answer=rec.get("reference_answer", "") or rec.get("answer", ""),
        rubric_items=rec.get("rubric_items", []) or rec.get("rubrics", []) or [],
        rubrics=rec.get("rubrics", []) or rec.get("rubric_items", []) or [],
        bloom_level=rec.get("bloom_level", "") or "",
        bloom_standard_level=rec.get("bloom_standard_level", "") or "",
        kb_line_refs=rec.get("kb_line_refs", []) or [],
        attack_patterns_used=rec.get("attack_patterns_used", []) or [],
        attack_family=rec.get("attack_family"),
        attack_variant=rec.get("attack_variant"),
        attack_level=rec.get("attack_level"),
        noise_context=rec.get("noise_context"),
        attack_notes=rec.get("attack_notes"),
        metadata=metadata,
    )


def _usage_from_generated_record(rec: dict) -> LLMUsage:
    usage = rec.get("usage", {}) or {}
    return LLMUsage(
        model=usage.get("model", ""),
        role=usage.get("role", "generator"),
        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        thinking_tokens=int(usage.get("thinking_tokens", 0) or 0),
        cost_usd=float(usage.get("cost_usd", 0.0) or 0.0),
    )

# ─── JSON 提取 ────────────────────────────────────────────────────────────────

def _fix_control_chars(s: str) -> str:
    """将 JSON 字符串值内的裸控制字符转为合法转义序列。"""
    out: list[str] = []
    in_str = False
    i = 0
    while i < len(s):
        ch = s[i]
        if in_str:
            if ch == "\\" and i + 1 < len(s):
                # 已转义字符，原样保留
                out.append(ch)
                out.append(s[i + 1])
                i += 2
                continue
            elif ch == '"':
                in_str = False
            elif ord(ch) < 0x20:
                # 裸控制字符 → 转义
                _esc = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
                out.append(_esc.get(ch, f"\\u{ord(ch):04x}"))
                i += 1
                continue
        else:
            if ch == '"':
                in_str = True
        out.append(ch)
        i += 1
    return "".join(out)


def _safe_loads(s: str) -> dict:
    """json.loads，失败时尝试修复裸控制字符后重试。"""
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        if "control character" in str(e) or "Invalid" in str(e):
            return json.loads(_fix_control_chars(s))
        raise


def _extract_json(text: str) -> dict:
    """
    从 LLM 输出中提取 JSON 对象。
    支持：裸 JSON、```json ... ``` 包裹。
    """
    # 优先匹配 markdown 代码块
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if md_match:
        return _safe_loads(md_match.group(1))

    # 尝试直接解析整个文本
    stripped = text.strip()
    if stripped.startswith("{"):
        return _safe_loads(stripped)

    # 找第一个 { ... } 块
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return _safe_loads(brace_match.group(0))

    raise ValueError(f"No JSON object found in LLM output: {text[:200]!r}")


def _first_material_quote(content: str, max_chars: int = 900) -> str:
    for block in re.split(r"\n\s*\n", content or ""):
        quote = block.strip()
        if len(quote) >= 40 and not quote.startswith("#"):
            return quote[:max_chars]
    return (content or "").strip()[:max_chars]


def _normalise_bloom_open_fields(data: dict, level: str, chunk: Optional[KnowledgeChunk] = None) -> None:
    """Repair common generator omissions for Bloom open QA before validation."""
    bloom_level = data.get("bloom_level") or level
    if bloom_level == "L1" or bloom_level not in _BLOOM_LEVELS:
        return

    answer = str(data.get("reference_answer") or data.get("answer") or "").strip()
    if not answer:
        explanation = str(data.get("explanation") or "").strip()
        if explanation:
            data["reference_answer"] = explanation
            data["answer"] = explanation

    rubrics = data.get("rubrics") or data.get("rubric_items") or []
    raw_rubrics = list(rubrics) if isinstance(rubrics, list) else []
    if not isinstance(rubrics, list) or len([r for r in rubrics if str(r).strip()]) < 2:
        default_rubrics = _DEFAULT_BLOOM_OPEN_RUBRICS.get(bloom_level) or _DEFAULT_BLOOM_OPEN_RUBRICS["L3"]
        data["rubrics"] = default_rubrics
        data["rubric_items"] = default_rubrics
    else:
        sanitized = sanitize_rubrics(rubrics)
        if sanitized != [str(r).strip() for r in raw_rubrics if str(r).strip()]:
            data["raw_rubrics_before_source_neutralization"] = raw_rubrics
            data["rubric_policy_fix_applied"] = True
        if len(sanitized) >= 2:
            data["rubrics"] = sanitized
            data["rubric_items"] = sanitized

    source_quotes = data.get("source_quotes") or data.get("source_quote") or []
    if isinstance(source_quotes, str):
        source_quotes = [source_quotes]
    if not isinstance(source_quotes, list) or not any(str(q).strip() for q in source_quotes):
        fallback_quotes: list[str] = []
        for key in ("priority_basis", "arbitration_basis"):
            value = str(data.get(key) or "").strip()
            if value:
                fallback_quotes.append(value)
        for key in ("rule_a", "rule_b"):
            value = data.get(key)
            if isinstance(value, dict):
                description = str(value.get("description") or "").strip()
                if description:
                    fallback_quotes.append(description)
        if chunk is not None:
            material_quote = _first_material_quote(chunk.content)
            if material_quote:
                fallback_quotes.append(material_quote)
        if fallback_quotes:
            data["source_quotes"] = fallback_quotes[:3]


def _normalise_clean_difficulty_metadata(data: dict, slot: Slot) -> None:
    """Backfill clean-difficulty metadata from the slot blueprint when omitted."""
    bloom_level = data.get("bloom_level") or getattr(slot, "bloom_level", "") or slot.level
    if bloom_level == "L1" or bloom_level not in _BLOOM_LEVELS:
        return

    blueprint = getattr(slot, "blueprint", {}) or {}
    for key in (
        "difficulty_mechanism",
        "difficulty_mechanism_description",
        "difficulty_requirements",
        "required_evidence_count",
    ):
        if key not in data and key in blueprint:
            data[key] = blueprint[key]

    frame = blueprint.get("scenario_frame") if isinstance(blueprint.get("scenario_frame"), dict) else {}
    if "business_task" not in data and frame.get("business_task"):
        data["business_task"] = frame["business_task"]
    if "business_role" not in data and frame.get("actor_role"):
        data["business_role"] = frame["actor_role"]
    if "decision_form" not in data and frame.get("decision_form"):
        data["decision_form"] = frame["decision_form"]

    if "required_evidence" not in data:
        source_quotes = data.get("source_quotes") or data.get("source_quote") or []
        if isinstance(source_quotes, str):
            source_quotes = [source_quotes]
        evidence_items = []
        for idx, quote in enumerate(source_quotes, 1):
            quote_text = str(quote).strip()
            if not quote_text:
                continue
            evidence_items.append({
                "claim": f"必要证据{idx}",
                "source_quote": quote_text,
            })
        if evidence_items:
            data["required_evidence"] = evidence_items


def _validate_bloom_fields(data: dict, level: str) -> None:
    bloom_level = data.get("bloom_level") or level
    if bloom_level not in _BLOOM_LEVELS:
        raise ValueError(f"Invalid bloom_level: {bloom_level!r}")

    body = str(data.get("body", "")).strip()
    if not body:
        raise ValueError("Bloom field 'body' is empty")

    if bloom_level == "L1":
        choices = data.get("choices", {})
        if not isinstance(choices, dict) or set(choices.keys()) != {"A", "B", "C", "D"}:
            raise ValueError("Bloom L1 requires choices with A/B/C/D")
        answer = str(data.get("answer", "")).strip().upper()
        if answer not in {"A", "B", "C", "D"}:
            raise ValueError("Bloom L1 answer must be one of A/B/C/D")
    else:
        answer = str(data.get("reference_answer") or data.get("answer") or "").strip()
        if not answer:
            raise ValueError("Bloom open QA requires reference_answer or answer")
        rubrics = data.get("rubrics") or data.get("rubric_items") or []
        if not isinstance(rubrics, list) or len(rubrics) < 2:
            raise ValueError("Bloom open QA requires at least 2 rubrics")

    source_quotes = data.get("source_quotes") or data.get("source_quote") or []
    if isinstance(source_quotes, str):
        source_quotes = [source_quotes]
    if not isinstance(source_quotes, list) or not any(str(q).strip() for q in source_quotes):
        raise ValueError("Bloom question requires non-empty source_quotes")


def _validate_fields(
    data: dict,
    level: str,
    config: Optional[ExperimentConfig] = None,
    bloom_level: str = "",
) -> None:
    """校验必需字段，hint / rubrics 对 L2B/L3/L4 为必填。"""
    if bloom_level or data.get("bloom_level"):
        _validate_bloom_fields(data, bloom_level or data.get("bloom_level") or level)
        return

    missing = _REQUIRED_FIELDS - data.keys()
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    for f in _REQUIRED_FIELDS:
        if not str(data[f]).strip():
            raise ValueError(f"Field '{f}' is empty")

    if level in _HINT_REQUIRED_LEVELS:
        hint = data.get("hint", "").strip()
        if not hint:
            raise ValueError(f"Level {level} requires non-empty 'hint' field")
        max_hint_length = getattr(config.hint_policy, "max_hint_length", 200) if config else 200
        if len(hint) > max_hint_length:
            raise ValueError(f"'hint' length {len(hint)} exceeds {max_hint_length} chars")

        # rubrics: L234 软 validate（空则 warning，不 reject）
        rubrics = data.get("rubrics", [])
        if not isinstance(rubrics, list) or len(rubrics) == 0:
            logger.warning(f"Level {level} rubrics missing or empty for slot, will be []")


# ─── 单题生成 ─────────────────────────────────────────────────────────────────

async def generate_question(
    slot: Slot,
    chunk: KnowledgeChunk,
    config: ExperimentConfig,
    llm: LLMClient,
    iter_num: int,
    output_dir: Path,
    iter_lessons: Optional[list[str]] = None,
) -> tuple[Question, Optional[str], LLMUsage]:
    """
    生成单道题目。

    Returns:
        (Question, thinking_text_or_None, LLMUsage)
    Raises:
        ValueError: JSON 解析失败或字段校验失败
        RuntimeError: LLM API 失败
    """
    messages = build_gen_prompt(slot, chunk, iter_lessons=iter_lessons)

    # ── 落盘 prompt 供事后观测（step3_prompts.jsonl）────────────────────────
    prompts_path = output_dir / "step3_prompts.jsonl"
    try:
        prompt_record = {
            "slot_id": slot.slot_id,
            "level": slot.level,
            "bloom_level": getattr(slot, "bloom_level", ""),
            "blueprint": getattr(slot, "blueprint", {}) or {},
            "has_iter_lessons": bool(iter_lessons),
            "messages": messages,
        }
        with open(prompts_path, "a", encoding="utf-8") as _pf:
            _pf.write(json.dumps(prompt_record, ensure_ascii=False) + "\n")
    except Exception as _e:
        logger.warning(f"[iter{iter_num}] Failed to dump prompt for {slot.slot_id}: {_e}")

    content, thinking, usage = await llm.chat(
        role="generator",
        messages=messages,
        extract_thinking=True,
    )

    data = _extract_json(content)
    _normalise_bloom_open_fields(data, getattr(slot, "bloom_level", "") or slot.level, chunk)
    _normalise_clean_difficulty_metadata(data, slot)
    _validate_fields(data, slot.level, config, bloom_level=getattr(slot, "bloom_level", ""))

    qid = f"q_{slot.slot_id}_{uuid.uuid4().hex[:6]}"
    bloom_level = getattr(slot, "bloom_level", "") or data.get("bloom_level", "")
    choices = data.get("choices", {}) if isinstance(data.get("choices", {}), dict) else {}
    body = data["body"]
    if bloom_level == "L1" and choices and not all(f"{opt}." in body or f"{opt}、" in body or f"{opt})" in body for opt in ("A", "B", "C", "D")):
        body = body.rstrip() + "\n" + "\n".join(f"{opt}. {choices[opt]}" for opt in ("A", "B", "C", "D"))

    answer = str(data.get("answer") or data.get("reference_answer") or "").strip()
    explanation = str(data.get("explanation") or data.get("reference_answer") or answer).strip()
    source_quotes = data.get("source_quotes") or data.get("source_quote") or []
    if isinstance(source_quotes, str):
        source_quotes = [source_quotes]
    default_source_chunk_ids = (chunk.metadata or {}).get("materialized_from_chunk_ids") or [chunk.chunk_id]
    source_chunk_ids = data.get("source_chunk_ids") or default_source_chunk_ids
    if isinstance(source_chunk_ids, str):
        source_chunk_ids = [source_chunk_ids]
    rubrics = data.get("rubrics") or data.get("rubric_items") or []
    if not isinstance(rubrics, list):
        rubrics = []

    question = Question(
        qid=qid,
        slot_id=slot.slot_id,
        level=slot.level,
        question_type=slot.question_type,
        body=body,
        answer=answer,
        explanation=explanation,
        hint=data.get("hint", ""),
        rubrics=rubrics,
        kb_line_refs=data.get("kb_line_refs", []),
        attack_patterns_used=data.get("attack_patterns_used", []),
        thinking=thinking,
        choices=choices,
        source_chunk_ids=source_chunk_ids,
        source_quotes=[str(q).strip() for q in source_quotes if str(q).strip()],
        reference_answer=str(data.get("reference_answer") or answer).strip(),
        rubric_items=rubrics,
        bloom_level=bloom_level,
        bloom_standard_level=getattr(slot, "bloom_standard_level", "") or data.get("bloom_standard_level", ""),
        attack_family=data.get("attack_family"),
        attack_variant=data.get("attack_variant"),
        attack_level=data.get("attack_level"),
        noise_context=data.get("noise_context"),
        attack_notes=data.get("attack_notes"),
        metadata={k: v for k, v in data.items() if k not in {
            "body", "choices", "answer", "answer_text", "reference_answer", "explanation",
            "hint", "rubrics", "rubric_items", "kb_line_refs", "attack_patterns_used",
            "source_chunk_ids", "source_quotes", "source_quote", "bloom_level",
            "bloom_standard_level", "attack_family", "attack_variant", "attack_level",
            "noise_context", "attack_notes",
        }},
    )
    blueprint = getattr(slot, "blueprint", {}) or {}
    if blueprint:
        question.metadata["blueprint"] = blueprint

    return question, thinking, usage


# ─── 批量生成（带 resume）────────────────────────────────────────────────────

async def run_generator(
    slots: list[Slot],
    chunks_by_id: dict[str, KnowledgeChunk],
    config: ExperimentConfig,
    llm: LLMClient,
    iter_num: int,
    output_dir: Path,
    iter_lessons: Optional[list[str]] = None,
    include_existing: bool = False,
) -> tuple[list[tuple[Question, Optional[str], LLMUsage]], list[tuple[Slot, str]]]:
    """
    批量生成题目，支持 resume（跳过已在 step3_generated.jsonl 中的 slot_id）。

    Args:
        slots: 本轮待生成的 Slot 列表
        chunks_by_id: chunk_id → KnowledgeChunk 映射
        config: 实验配置
        llm: LLM client
        iter_num: 当前迭代轮次（用于日志）
        output_dir: iter{N} 输出目录
        iter_lessons: 上轮分析的经验列表

    Returns:
        (successes, failures)
        - successes: list of (Question, thinking, LLMUsage)
        - failures: list of (Slot, error_message)
    """
    jsonl_path = output_dir / "step3_generated.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Resume：加载已存在 slot_id ─────────────────────────────────────────
    requested_slot_ids = {s.slot_id for s in slots}
    completed_slot_ids: set[str] = set()
    existing_successes: list[tuple[Question, Optional[str], LLMUsage]] = []
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "slot_id" in rec:
                        completed_slot_ids.add(rec["slot_id"])
                    if "qid" in rec and rec.get("slot_id") in requested_slot_ids:
                        q = _question_from_generated_record(rec)
                        existing_successes.append((q, rec.get("thinking"), _usage_from_generated_record(rec)))
                except json.JSONDecodeError:
                    pass
        if completed_slot_ids:
            logger.info(f"[iter{iter_num}] Resuming: {len(completed_slot_ids)} slot(s) already generated, skipping.")

    pending_slots = [s for s in slots if s.slot_id not in completed_slot_ids]
    logger.info(f"[iter{iter_num}] Generating {len(pending_slots)} / {len(slots)} slots")

    successes: list[tuple[Question, Optional[str], LLMUsage]] = list(existing_successes) if include_existing else []
    failures: list[tuple[Slot, str]] = []

    # ── 并发生成 ────────────────────────────────────────────────────────────
    async def _gen_one(slot: Slot) -> None:
        chunk = chunks_by_id.get(slot.chunk_id)
        if chunk is None:
            failures.append((slot, f"chunk_id not found: {slot.chunk_id}"))
            return
        chunk = materialize_evidence_pack(slot, chunks_by_id) or chunk
        last_error = ""
        for attempt in range(_GENERATION_ATTEMPTS):
            try:
                q, thinking, usage = await generate_question(
                    slot, chunk, config, llm, iter_num, output_dir, iter_lessons
                )
                successes.append((q, thinking, usage))
                # 立即 append 写入 jsonl（resume 保障）
                record = {
                    "slot_id": slot.slot_id,
                    "qid": q.qid,
                    "level": q.level,
                    "question_type": q.question_type,
                    "body": q.body,
                    "answer": q.answer,
                    "explanation": q.explanation,
                    "hint": q.hint,
                    "choices": q.choices,
                    "source_chunk_ids": q.source_chunk_ids,
                    "source_quotes": q.source_quotes,
                    "reference_answer": q.reference_answer,
                    "rubric_items": q.rubric_items,
                    "bloom_level": q.bloom_level,
                    "bloom_standard_level": q.bloom_standard_level,
                    "blueprint": getattr(slot, "blueprint", {}) or {},
                    "kb_line_refs": q.kb_line_refs,
                    "attack_patterns_used": q.attack_patterns_used,
                    "attack_family": q.attack_family,
                    "attack_variant": q.attack_variant,
                    "attack_level": q.attack_level,
                    "noise_context": q.noise_context,
                    "attack_notes": q.attack_notes,
                    "metadata": q.metadata,
                    "thinking": thinking,
                    "usage": {
                        "model": usage.model,
                        "role": usage.role,
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "thinking_tokens": usage.thinking_tokens,
                        "cost_usd": usage.cost_usd,
                    },
                }
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                return
            except Exception as e:
                last_error = str(e)
                if attempt + 1 < _GENERATION_ATTEMPTS:
                    logger.warning(
                        f"[iter{iter_num}] Retrying slot {slot.slot_id} after generation error "
                        f"(attempt {attempt + 1}/{_GENERATION_ATTEMPTS}): {e}"
                    )
                else:
                    logger.error(f"[iter{iter_num}] Failed to generate slot {slot.slot_id}: {e}")
        failures.append((slot, last_error))

    await asyncio.gather(*[_gen_one(s) for s in pending_slots])

    logger.info(
        f"[iter{iter_num}] Generation done: "
        f"{len(successes)} success, {len(failures)} failed"
    )
    return successes, failures
