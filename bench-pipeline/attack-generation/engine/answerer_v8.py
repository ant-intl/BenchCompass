"""
engine/answerer_v8.py — Step 4: 答题模型作答

对每道强化题目进行开卷作答（提供 context）：
- V8 不测闭卷能力（因为起源 context 就是模型不熟悉的知识）
- 下常开卷验证题目在有材料时是否可答，攻击有效 = 开卷也错
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Optional

from .llm_client_v8 import LLMClientV8
from .models_v8 import AnswerResult, HardenedQuestion
from .prompt_builder_v8 import build_answer_prompt

logger = logging.getLogger(__name__)


async def _answer_one(
    hardened: HardenedQuestion,
    llm: LLMClientV8,
    mode: str,
) -> AnswerResult:
    """单道题作答（closed 或 context 模式）"""
    messages = build_answer_prompt(hardened, mode=mode)
    try:
        content, thinking, usage = await llm.chat(
            role="answerer",
            messages=messages,
            extract_thinking=False,
        )
    except Exception as e:
        logger.error(f"[Answerer] {hardened.qid} ({mode}) LLM error: {e}")
        raise

    return AnswerResult(
        qid=hardened.qid,
        base_qid=hardened.base_qid,
        mode=mode,
        model_answer=content.strip(),
        thinking=thinking,
    )


async def run_answerer(
    hardened_list: list[HardenedQuestion],
    llm: LLMClientV8,
    output_path: Path,
) -> list[AnswerResult]:
    """
    并发开卷作答所有强化题目，支持 resume。
    V8 仅做开卷（context 模式），写入 step4_answers.jsonl。
    """
    done_qids: set[str] = set()
    existing: list[AnswerResult] = []

    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line.strip())
                    existing.append(AnswerResult(**d))
                    done_qids.add(d["qid"])
                except Exception:
                    pass
        logger.info(f"[Answerer] Resume: {len(done_qids)} questions already answered")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    pending = [h for h in hardened_list if h.qid not in done_qids]
    if not pending:
        logger.info("[Answerer] All questions already answered")
        return existing

    raw_results = await asyncio.gather(
        *[_answer_one(h, llm, "context") for h in pending],
        return_exceptions=True,
    )

    new_items: list[AnswerResult] = []
    with open(output_path, "a", encoding="utf-8") as f:
        for h, result in zip(pending, raw_results):
            if isinstance(result, Exception):
                logger.error(f"[Answerer] {h.qid} exception: {result}")
                continue
            if not result.model_answer.strip():
                logger.error(f"[Answerer] {h.qid} empty model answer; skipping checkpoint row")
                continue
            new_items.append(result)
            f.write(json.dumps({
                "qid": result.qid,
                "base_qid": result.base_qid,
                "mode": result.mode,
                "model_answer": result.model_answer,
            }, ensure_ascii=False) + "\n")

    logger.info(f"[Answerer] Answered {len(pending)} (new), total={len(existing)+len(new_items)}")
    return existing + new_items
