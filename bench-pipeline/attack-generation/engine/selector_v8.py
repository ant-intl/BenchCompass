"""
engine/selector_v8.py — 语义攻击模式选择器（attacks_select_mode=semantic）

通过调用 LLM 分析知识点内容、基础题目和历史经验，
为当前知识点选择最可能构造出有效攻击（HARD_CASE）的攻击模式组合。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

from .attack_patterns import ATTACK_PATTERNS, get_attacks_for_level, describe_attack
from .llm_client_v8 import LLMClientV8
from .models_v8 import AttackPool, BaseQuestion

logger = logging.getLogger(__name__)


def _parse_selector_response(text: str) -> list[str]:
    """从 selector LLM 输出中解析攻击模式代码列表"""
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean, re.DOTALL)
    raw = md_match.group(1) if md_match else clean.strip()
    try:
        data = json.loads(raw if raw.startswith("{") else re.search(r"\{.*\}", raw, re.DOTALL).group(0))
        codes = data.get("attack_codes", [])
        if isinstance(codes, list) and all(isinstance(c, str) for c in codes):
            return [c for c in codes if c in ATTACK_PATTERNS]
    except Exception:
        pass
    return []


async def select_attacks_semantic(
    base: BaseQuestion,
    attack_pool: AttackPool,
    llm: LLMClientV8,
    max_codes: int = 2,
) -> list[str]:
    """
    使用 LLM 语义判断，为当前知识点选择最适合的攻击模式组合。

    Args:
        base: 基础题目（含 context、body、answer、bloom_level）
        attack_pool: 当前攻击池（含命中率统计和历史经验）
        llm: LLM 客户端（使用 selector 角色，若未配置则 fallback 到 generator）
        max_codes: 最多选择的攻击模式数量（1-2）

    Returns:
        选出的攻击模式代码列表
    """
    from .prompt_builder_v8 import build_selector_prompt

    available = get_attacks_for_level(base.bloom_level)
    if not available:
        return []

    context_id = base.source_chunk_ids[0] if base.source_chunk_ids else base.qid
    prev_lessons = attack_pool.lessons_by_context.get(context_id, [])
    pool_stats = attack_pool.pool.get(base.bloom_level, {})

    messages = build_selector_prompt(
        base=base,
        available_attacks=available,
        pool_stats=pool_stats,
        prev_lessons=prev_lessons,
    )

    # 尝试 selector 角色，fallback 到 generator
    role = "selector" if "selector" in llm.config.apis else "generator"
    try:
        content, _, _ = await llm.chat(role=role, messages=messages)
        codes = _parse_selector_response(content)
        if codes:
            # 限制数量，确保在可用列表中
            codes = [c for c in codes if c in available][:max_codes]
            if codes:
                logger.debug(f"[Selector] {base.qid} ({base.bloom_level}): selected {codes}")
                return codes
    except Exception as e:
        logger.warning(f"[Selector] {base.qid} LLM error: {e}; falling back to random")

    # Fallback：随机选一个
    import random
    return [random.choice(available)]
