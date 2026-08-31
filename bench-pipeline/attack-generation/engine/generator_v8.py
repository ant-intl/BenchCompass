"""
engine/generator_v8.py — Step 3: 基于攻击 Slot 生成强化题目

每个 Slot 对应一道基础题 + 攻击模式组合 → 调用 generator 角色生成更难的变体。
支持 resume（已处理的 slot_id 跳过）。
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Optional

from .llm_client_v8 import LLMClientV8
from .models_v8 import AttackSlot, BaseQuestion, HardenedQuestion
from .prompt_builder_v8 import build_gen_prompt

logger = logging.getLogger(__name__)

_REQUIRED_FIELDS = {"body", "answer", "explanation", "rubrics", "source_quotes"}

_BLOOM_STANDARD = {
    "L1": "Remember",
    "L2": "Understand",
    "L3": "Apply",
    "L4": "Analyze",
    "L5": "Evaluate",
}


# ─── JSON 提取（与 V7 一致）──────────────────────────────────────────────────

def _fix_control_chars(s: str) -> str:
    out: list[str] = []
    in_str = False
    i = 0
    while i < len(s):
        ch = s[i]
        if in_str:
            if ch == "\\" and i + 1 < len(s):
                out.append(ch)
                out.append(s[i + 1])
                i += 2
                continue
            elif ch == '"':
                in_str = False
            elif ord(ch) < 0x20:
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
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        if "control character" in str(e) or "Invalid" in str(e):
            return json.loads(_fix_control_chars(s))
        raise


def _first_balanced_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError(f"No JSON object found in output: {text[:200]!r}")

    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    raise ValueError(f"No complete JSON object found in output: {text[:200]!r}")


def _extract_json(text: str) -> dict:
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if md_match:
        return _safe_loads(md_match.group(1))
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            return _safe_loads(stripped)
        except json.JSONDecodeError:
            return _safe_loads(_first_balanced_json_object(stripped))
    return _safe_loads(_first_balanced_json_object(text))


# ─── 字段归一化 ───────────────────────────────────────────────────────────────

def _normalize_generated(data: dict, slot: AttackSlot, base: BaseQuestion) -> dict:
    """修复常见字段缺失"""
    # answer fallback
    if not data.get("answer"):
        data["answer"] = data.get("reference_answer", "")
    if not data.get("reference_answer"):
        data["reference_answer"] = data.get("answer", "")

    # rubrics 必须是列表
    rubrics = data.get("rubrics") or []
    if isinstance(rubrics, str):
        rubrics = [rubrics]
    if len(rubrics) < 2:
        data["rubrics"] = _default_rubrics(slot.bloom_level)

    # source_quotes fallback
    sq = data.get("source_quotes") or []
    if isinstance(sq, str):
        sq = [sq]
    if not sq:
        sq = base.source_quotes[:2]
    data["source_quotes"] = sq

    # bloom fields
    data.setdefault("bloom_level", slot.bloom_level)
    data.setdefault("bloom_standard_level", _BLOOM_STANDARD.get(slot.bloom_level, ""))
    data.setdefault("question_type", "open_qa")

    return data


def _default_rubrics(bloom_level: str) -> list[str]:
    defaults = {
        "L2": ["正确解释核心规则或概念", "说明该规则的业务含义或适用限制"],
        "L3": ["正确识别适用规则", "将规则应用到场景得出正确结论"],
        "L4": ["识别至少两条相关规则", "解释规则间关系并得出结论"],
        "L5": ["识别两条需要仲裁的规则", "给出材料中的仲裁依据", "得出正确最终结论"],
    }
    return defaults.get(bloom_level, ["核心要点1", "核心要点2"])


# ─── 主生成逻辑 ───────────────────────────────────────────────────────────────

async def _generate_one(
    slot: AttackSlot,
    base: BaseQuestion,
    llm: LLMClientV8,
    iter_num: int,
) -> Optional[HardenedQuestion]:
    """生成单道强化题目"""
    messages = build_gen_prompt(slot, base)
    try:
        content, thinking, usage = await llm.chat(
            role="generator",
            messages=messages,
            extract_thinking=True,
        )
    except Exception as e:
        logger.error(f"[Generator] {slot.slot_id} LLM error: {e}")
        return None

    data = None
    for parse_attempt in range(2):
        try:
            data = _extract_json(content)
            break
        except Exception as e:
            if parse_attempt == 1:
                logger.warning(f"[Generator] {slot.slot_id} JSON parse failed: {e}\nRaw: {content[:300]}")
                return None
            logger.warning(f"[Generator] {slot.slot_id} JSON parse failed, retrying strict JSON once: {e}")
            retry_messages = messages + [{
                "role": "user",
                "content": (
                    "上一轮输出不是可被 json.loads 解析的严格 JSON。请基于同一个任务重新生成。"
                    "只输出一个完整 JSON object，不要 Markdown，不要解释文字，不要额外字段。"
                    "必须包含字段：body, answer, reference_answer, explanation, rubrics, source_quotes。\n\n"
                    f"上一轮原始输出如下：\n{content[:4000]}"
                ),
            }]
            try:
                content, retry_thinking, _ = await llm.chat(
                    role="generator",
                    messages=retry_messages,
                    extract_thinking=True,
                )
                if retry_thinking:
                    thinking = (thinking or "") + "\n\n[json_retry]\n" + retry_thinking
            except Exception as retry_error:
                logger.warning(f"[Generator] {slot.slot_id} JSON retry LLM error: {retry_error}")
                return None

    if data is None:
        return None

    # 验证必需字段
    body = str(data.get("body", "")).strip()
    if not body or len(body) < 20:
        logger.warning(f"[Generator] {slot.slot_id} body too short or empty")
        return None

    data = _normalize_generated(data, slot, base)

    qid = f"v8_iter{iter_num}_{slot.bloom_level}_{uuid.uuid4().hex[:8]}"
    return HardenedQuestion(
        qid=qid,
        base_qid=slot.base_qid,
        slot_id=slot.slot_id,
        bloom_level=slot.bloom_level,
        bloom_standard_level=_BLOOM_STANDARD.get(slot.bloom_level, ""),
        question_type=data.get("question_type", "open_qa"),
        attack_codes=slot.attack_codes,
        body=data.get("body", ""),
        answer=data.get("answer", ""),
        reference_answer=data.get("reference_answer", ""),
        explanation=data.get("explanation", ""),
        rubrics=data.get("rubrics", []),
        source_quotes=data.get("source_quotes", []),
        source_chunk_ids=base.source_chunk_ids,
        context=base.context,
        gen_thinking=thinking,
        iter_num=iter_num,
    )


async def run_generator(
    slots: list[AttackSlot],
    base_by_qid: dict[str, BaseQuestion],
    llm: LLMClientV8,
    iter_num: int,
    output_path: Path,
) -> list[HardenedQuestion]:
    """
    并发生成所有强化题目，append-only 写入 step3_generated.jsonl，
    支持 resume（跳过已有 slot_id）。
    """
    # 加载已完成的 slot_id
    done_slot_ids: set[str] = set()
    existing: list[HardenedQuestion] = []
    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line.strip())
                    done_slot_ids.add(d["slot_id"])
                    existing.append(_dict_to_hardened(d))
                except Exception:
                    pass
        logger.info(f"[Generator] Resume: {len(done_slot_ids)} slots already done")

    pending = [s for s in slots if s.slot_id not in done_slot_ids]
    if not pending:
        logger.info("[Generator] All slots already done, returning existing results")
        return existing

    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def _process(slot: AttackSlot) -> Optional[HardenedQuestion]:
        base = base_by_qid.get(slot.base_qid)
        if not base:
            logger.warning(f"[Generator] base_qid {slot.base_qid!r} not found")
            return None
        return await _generate_one(slot, base, llm, iter_num)

    new_items: list[HardenedQuestion] = []

    async def _process_with_slot(slot: AttackSlot) -> tuple[AttackSlot, Optional[HardenedQuestion], Optional[BaseException]]:
        try:
            return slot, await _process(slot), None
        except BaseException as e:
            return slot, None, e

    tasks = [asyncio.create_task(_process_with_slot(s)) for s in pending]
    with open(output_path, "a", encoding="utf-8") as f:
        for task in asyncio.as_completed(tasks):
            slot, result, error = await task
            if error is not None:
                logger.error(f"[Generator] {slot.slot_id} exception: {error}")
                continue
            if result is None:
                continue
            new_items.append(result)
            f.write(json.dumps(_hardened_to_dict(result), ensure_ascii=False) + "\n")
            f.flush()

    logger.info(f"[Generator] Generated {len(new_items)} new questions (total={len(existing)+len(new_items)})")
    return existing + new_items


def _hardened_to_dict(h: HardenedQuestion) -> dict:
    return {
        "qid": h.qid,
        "base_qid": h.base_qid,
        "slot_id": h.slot_id,
        "bloom_level": h.bloom_level,
        "bloom_standard_level": h.bloom_standard_level,
        "question_type": h.question_type,
        "attack_codes": h.attack_codes,
        "body": h.body,
        "answer": h.answer,
        "reference_answer": h.reference_answer,
        "explanation": h.explanation,
        "rubrics": h.rubrics,
        "source_quotes": h.source_quotes,
        "source_chunk_ids": h.source_chunk_ids,
        "context": h.context,
        "gen_thinking": h.gen_thinking,
        "iter_num": h.iter_num,
    }


def _dict_to_hardened(d: dict) -> HardenedQuestion:
    return HardenedQuestion(
        qid=d["qid"],
        base_qid=d["base_qid"],
        slot_id=d["slot_id"],
        bloom_level=d["bloom_level"],
        bloom_standard_level=d.get("bloom_standard_level", ""),
        question_type=d.get("question_type", "open_qa"),
        attack_codes=d.get("attack_codes", []),
        body=d["body"],
        answer=d["answer"],
        reference_answer=d.get("reference_answer", ""),
        explanation=d.get("explanation", ""),
        rubrics=d.get("rubrics", []),
        source_quotes=d.get("source_quotes", []),
        source_chunk_ids=d.get("source_chunk_ids", []),
        context=d.get("context", ""),
        gen_thinking=d.get("gen_thinking"),
        iter_num=d.get("iter_num", 0),
    )
