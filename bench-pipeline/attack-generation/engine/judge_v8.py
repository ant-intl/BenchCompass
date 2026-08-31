"""
engine/judge_v8.py — Step 5: Judge 评估

对每道强化题目进行综合评估：
1. 题目质量（question_score 0/1/2）：题目是否有效、清晰、有材料支撑
2. 开卷作答评估（context_score 0/1/2）：有材料时答题模型是否答对

三分类（V8 简化）：
- HARD_CASE:    题目有效 + 开卷失败（攻击有效！）
- TOO_EASY:     题目有效 + 开卷通过（攻击无效）
- BAD_QUESTION: 题目质量不合格
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Optional

from .llm_client_v8 import LLMClientV8
from .models_v8 import AnswerResult, HardenedQuestion, JudgeResult, BaseQuestion
from .prompt_builder_v8 import build_judge_prompt

logger = logging.getLogger(__name__)

_PASS_THRESHOLD = 1  # judge 分数 >= 1 视为通过


def _parse_judge_response(text: str) -> dict:
    """从 judge LLM 输出中解析 JSON 结果"""
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean, re.DOTALL)
    raw = md_match.group(1) if md_match else clean.strip()
    try:
        data = json.loads(raw if raw.startswith("{") else re.search(r"\{.*\}", raw, re.DOTALL).group(0))
        return data
    except Exception:
        return {}


def _categorize(
    question_score: int,
    context_score: int,
) -> tuple[bool, str]:
    """
    V8 三分类：
    - BAD_QUESTION:  question_score < 1
    - TOO_EASY:      题目有效 + 开卷通过
    - HARD_CASE:     题目有效 + 开卷失败（攻击有效！）
    返回 (attack_effective, v8_category)
    """
    if question_score < _PASS_THRESHOLD:
        return False, "BAD_QUESTION"
    context_correct = context_score >= _PASS_THRESHOLD
    if context_correct:
        return False, "TOO_EASY"
    return True, "HARD_CASE"


async def _judge_one(
    hardened: HardenedQuestion,
    context_result: AnswerResult,
    base_question: BaseQuestion,
    llm: LLMClientV8,
) -> JudgeResult:
    """对单道题进行 judge 评估（仅开卷）"""
    messages = build_judge_prompt(hardened, context_result, base_question)
    try:
        content, _, usage = await llm.chat(role="judge", messages=messages)
    except Exception as e:
        logger.error(f"[Judge] {hardened.qid} LLM error: {e}")
        raise

    data = _parse_judge_response(content)
    if not data:
        raise ValueError(f"Judge returned unparsable/empty JSON for {hardened.qid}")

    question_score = int(data.get("question_score", 0))
    question_reason = str(data.get("question_reason", ""))
    context_score = int(data.get("answer_score", 0))
    context_reason = str(data.get("answer_reason", ""))

    attack_effective, v8_category = _categorize(question_score, context_score)

    return JudgeResult(
        qid=hardened.qid,
        base_qid=hardened.base_qid,
        attack_codes=hardened.attack_codes,
        bloom_level=hardened.bloom_level,
        question_score=question_score,
        question_reason=question_reason,
        question_valid=question_score >= _PASS_THRESHOLD,
        context_score=context_score,
        context_reason=context_reason,
        context_correct=context_score >= _PASS_THRESHOLD,
        attack_effective=attack_effective,
        v8_category=v8_category,
    )


async def run_judge(
    hardened_list: list[HardenedQuestion],
    answer_results: list[AnswerResult],
    base_by_qid: dict,
    llm: LLMClientV8,
    output_path: Path,
) -> list[JudgeResult]:
    """并发评估所有强化题目（仅开卷），支持 resume"""
    done_qids: set[str] = set()
    existing: list[JudgeResult] = []

    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line.strip())
                    done_qids.add(d["qid"])
                    existing.append(_dict_to_judge(d))
                except Exception:
                    pass
        logger.info(f"[Judge] Resume: {len(done_qids)} already judged")

    # 构建查找索引（仅开卷）
    context_by_qid: dict[str, AnswerResult] = {ar.qid: ar for ar in answer_results if ar.mode == "context"}

    pending = [h for h in hardened_list if h.qid not in done_qids]
    if not pending:
        logger.info("[Judge] All questions already judged")
        return existing

    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def _process(h: HardenedQuestion) -> Optional[JudgeResult]:
        ctx = context_by_qid.get(h.qid)
        if not ctx:
            logger.warning(f"[Judge] No context answer for {h.qid}, skipping")
            return None
        base = base_by_qid.get(h.base_qid)
        if not base:
            logger.warning(f"[Judge] No base question for {h.base_qid}")
            return None
        return await _judge_one(h, ctx, base, llm)

    raw_results = await asyncio.gather(
        *[_process(h) for h in pending],
        return_exceptions=True,
    )

    new_items: list[JudgeResult] = []
    with open(output_path, "a", encoding="utf-8") as f:
        for h, result in zip(pending, raw_results):
            if isinstance(result, Exception):
                logger.error(f"[Judge] {h.qid} exception: {result}")
                continue
            if result is None:
                continue
            new_items.append(result)
            f.write(json.dumps(_judge_to_dict(result), ensure_ascii=False) + "\n")

    n_hard = sum(1 for r in new_items if r.v8_category == "HARD_CASE")
    logger.info(
        f"[Judge] Judged {len(new_items)} (new); "
        f"HARD_CASE={n_hard}, total={len(existing)+len(new_items)}"
    )
    return existing + new_items


def _judge_to_dict(jr: JudgeResult) -> dict:
    return {
        "qid": jr.qid,
        "base_qid": jr.base_qid,
        "attack_codes": jr.attack_codes,
        "bloom_level": jr.bloom_level,
        "question_score": jr.question_score,
        "question_reason": jr.question_reason,
        "question_valid": jr.question_valid,
        "context_score": jr.context_score,
        "context_reason": jr.context_reason,
        "context_correct": jr.context_correct,
        "attack_effective": jr.attack_effective,
        "v8_category": jr.v8_category,
    }


def _dict_to_judge(d: dict) -> JudgeResult:
    return JudgeResult(
        qid=d["qid"],
        base_qid=d["base_qid"],
        attack_codes=d.get("attack_codes", []),
        bloom_level=d.get("bloom_level", ""),
        question_score=d.get("question_score", 0),
        question_reason=d.get("question_reason", ""),
        question_valid=d.get("question_valid", False),
        context_score=d.get("context_score", 0),
        context_reason=d.get("context_reason", ""),
        context_correct=d.get("context_correct", False),
        attack_effective=d.get("attack_effective", False),
        v8_category=d.get("v8_category", ""),
    )
