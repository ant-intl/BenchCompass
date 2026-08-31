"""
engine/slot_planner.py — Step 2: 从基础题目规划攻击 Slot

支持两种攻击模式选取策略：
- random：按命中率加权随机抽样（默认，无额外 LLM 调用）
- semantic：调用 LLM 分析知识点内容选择最适攻击组合
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from pathlib import Path
from typing import Optional

from .attack_patterns import BLOOM_LEVEL_ATTACKS, ATTACK_PATTERNS, get_attacks_for_level
from .models_v8 import AttackPool, AttackPoolEntry, AttackSlot, BaseQuestion

logger = logging.getLogger(__name__)


def plan_attack_slots(
    base_items: list[BaseQuestion],
    attack_pool: AttackPool,
    iter_num: int,
    attacks_per_item: int = 1,
    skip_qids: Optional[set[str]] = None,
) -> list[AttackSlot]:
    """
    为每道基础题规划攻击 Slot（随机加权模式）。
    attacks_per_item: 每道题每轮生成几个不同攻击变体
    """
    skip_qids = skip_qids or set()
    slots: list[AttackSlot] = []

    for item in base_items:
        if item.qid in skip_qids:
            continue

        bloom_level = item.bloom_level
        available_attacks = get_attacks_for_level(bloom_level)
        context_id = item.source_chunk_ids[0] if item.source_chunk_ids else item.qid
        prev_lessons = attack_pool.lessons_by_context.get(context_id, [])
        weights = _compute_weights(bloom_level, available_attacks, attack_pool)

        for _ in range(attacks_per_item):
            n_attacks = random.choice([1, 2]) if len(available_attacks) >= 2 else 1
            chosen_codes = _weighted_sample(available_attacks, weights, k=n_attacks)

            slot_id = f"iter{iter_num}_{item.bloom_level}_{uuid.uuid4().hex[:8]}"
            slots.append(AttackSlot(
                slot_id=slot_id,
                base_qid=item.qid,
                bloom_level=bloom_level,
                attack_codes=chosen_codes,
                iter_num=iter_num,
                prev_lessons=prev_lessons[-3:],
                status="pending",
            ))

    logger.info(f"[SlotPlanner] Planned {len(slots)} slots for iter {iter_num} (mode=random)")
    return slots


async def plan_attack_slots_semantic(
    base_items: list[BaseQuestion],
    attack_pool: AttackPool,
    iter_num: int,
    llm,
    skip_qids: Optional[set[str]] = None,
) -> list[AttackSlot]:
    """
    为每道基础题规划攻击 Slot（语义 LLM 选择模式）。
    每道题调用一次 selector LLM 选出最适合的攻击模式（1~2个）。
    """
    from .selector_v8 import select_attacks_semantic

    skip_qids = skip_qids or set()
    slots: list[AttackSlot] = []

    async def _plan_one(item: BaseQuestion) -> Optional[AttackSlot]:
        if item.qid in skip_qids:
            return None
        context_id = item.source_chunk_ids[0] if item.source_chunk_ids else item.qid
        prev_lessons = attack_pool.lessons_by_context.get(context_id, [])

        chosen_codes = await select_attacks_semantic(
            base=item,
            attack_pool=attack_pool,
            llm=llm,
            max_codes=2,
        )
        if not chosen_codes:
            return None

        slot_id = f"iter{iter_num}_{item.bloom_level}_{uuid.uuid4().hex[:8]}"
        return AttackSlot(
            slot_id=slot_id,
            base_qid=item.qid,
            bloom_level=item.bloom_level,
            attack_codes=chosen_codes,
            iter_num=iter_num,
            prev_lessons=prev_lessons[-3:],
            status="pending",
        )

    results = await asyncio.gather(*[_plan_one(item) for item in base_items], return_exceptions=True)
    for result in results:
        if isinstance(result, Exception):
            logger.error(f"[SlotPlanner] semantic select error: {result}")
        elif result is not None:
            slots.append(result)

    logger.info(f"[SlotPlanner] Planned {len(slots)} slots for iter {iter_num} (mode=semantic)")
    return slots


def save_slots(slots: list[AttackSlot], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for slot in slots:
            f.write(json.dumps({
                "slot_id": slot.slot_id,
                "base_qid": slot.base_qid,
                "bloom_level": slot.bloom_level,
                "attack_codes": slot.attack_codes,
                "iter_num": slot.iter_num,
                "prev_lessons": slot.prev_lessons,
                "status": slot.status,
            }, ensure_ascii=False) + "\n")
    logger.info(f"[SlotPlanner] Saved {len(slots)} slots to {output_path}")


def _compute_weights(
    bloom_level: str,
    attack_codes: list[str],
    pool: AttackPool,
) -> list[float]:
    """
    根据攻击池统计计算各模式的采样权重。
    尚未尝试过的模式权重为 0.5（鼓励探索）；
    已尝试过的模式权重 = max(0.1, rate)（保底 0.1，避免完全放弃）。
    """
    level_pool = pool.pool.get(bloom_level, {})
    weights: list[float] = []
    for code in attack_codes:
        entry = level_pool.get(code)
        if entry is None or entry.attempts == 0:
            weights.append(0.5)  # 探索未尝试的模式
        else:
            weights.append(max(0.1, entry.rate))
    return weights


def _weighted_sample(codes: list[str], weights: list[float], k: int) -> list[str]:
    """加权无放回抽样，最多取 k 个"""
    if k >= len(codes):
        return list(codes)
    chosen: list[str] = []
    remaining_codes = list(codes)
    remaining_weights = list(weights)
    for _ in range(k):
        if not remaining_codes:
            break
        total = sum(remaining_weights)
        if total == 0:
            idx = random.randrange(len(remaining_codes))
        else:
            r = random.uniform(0, total)
            cumulative = 0.0
            idx = 0
            for i, w in enumerate(remaining_weights):
                cumulative += w
                if r <= cumulative:
                    idx = i
                    break
        chosen.append(remaining_codes.pop(idx))
        remaining_weights.pop(idx)
    return chosen
