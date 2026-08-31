"""
engine/analyzer.py — Step 7: Pattern 分析 + 经验传递

职责：
1. compute_pattern_stats：分析各 (level, domain, recipe) 组合的 hard_rate/easy_rate
2. generate_iter_lessons：调用 LLM（analyst 角色）生成下轮指导经验（≤300 字）
3. update_slot_recommendations：生成下轮建议（配方调整、域权重调整）
4. save_iter_summary：将 step7_summary.json 写入 iter{N}/
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader

from .models import (
    IterSummary,
    LLMUsage,
    PatternStat,
    V7Category,
)
from .validator import ValidationResult

logger = logging.getLogger(__name__)

# Jinja2 env（共用 config/prompts/）
_PROMPTS_DIR = Path(__file__).parent.parent / "config" / "prompts"
_jinja_env = Environment(
    loader=FileSystemLoader(str(_PROMPTS_DIR)),
    trim_blocks=True,
    lstrip_blocks=True,
)


# ─── 1. 统计 Pattern ─────────────────────────────────────────────────────────

def compute_pattern_stats(
    validation_results: list[ValidationResult],
    level_by_qid: dict[str, str],
    domain_by_qid: dict[str, str],
    recipe_by_qid: dict[str, str],
) -> dict[tuple[str, str, str], PatternStat]:
    """
    按 (level, domain, recipe) 聚合统计 hard_rate / easy_rate。

    Args:
        validation_results: Step 5 输出
        level_by_qid: qid → 题目 level（来自 Question.level）
        domain_by_qid: qid → chunk 所在 domain（来自 KnowledgeChunk.domain）
        recipe_by_qid: qid → attack_recipe（来自 Slot.attack_recipe）

    Returns:
        dict keyed by (level, domain, recipe) → PatternStat
    """
    stats: dict[tuple[str, str, str], PatternStat] = {}

    for vr in validation_results:
        level = level_by_qid.get(vr.qid, "unknown")
        domain = domain_by_qid.get(vr.qid, "unknown")
        recipe = recipe_by_qid.get(vr.qid, "")

        key = (level, domain, recipe)
        if key not in stats:
            stats[key] = PatternStat(level=level, domain=domain, recipe=recipe)

        stat = stats[key]
        stat.count += 1

        # C类 HARD_L234 + D类 HARD_EXTREME 均计入 hard_count
        if vr.v7_category in (V7Category.HARD_L234, V7Category.HARD_EXTREME):
            stat.hard_count += 1
        # L0_EASY / MEDIUM_L234 = easy
        elif vr.v7_category in (V7Category.L0_EASY, V7Category.MEDIUM_L234):
            stat.easy_count += 1

    return stats


# ─── 2. LLM 生成经验总结 ──────────────────────────────────────────────────────

async def generate_iter_lessons(
    pattern_stats: dict[tuple[str, str, str], PatternStat],
    prev_lessons: str,
    llm_client,          # LLMClient 实例（analyst 角色）
) -> tuple[str, LLMUsage]:
    """
    调用 analyst LLM，基于本轮 pattern_stats 和上轮经验生成新的经验总结。

    Returns:
        (lessons_str, usage) — lessons_str ≤ 300 字
    """
    # 准备模板变量
    stats_table = []
    for (level, domain, recipe), stat in sorted(pattern_stats.items()):
        stats_table.append({
            "level": level,
            "domain": domain,
            "recipe": recipe,
            "count": stat.count,
            "hard_count": stat.hard_count,
            "easy_count": stat.easy_count,
            "hard_rate": f"{stat.hard_rate:.1%}",
        })

    template = _jinja_env.get_template("lesson_summary.jinja2")
    user_content = template.render(
        stats_table=stats_table,
        prev_lessons=prev_lessons,
    )

    messages = [
        {"role": "system",
         "content": "你是一位专业的大模型评估设计专家，请根据实验数据总结经验，指导下一轮出题。"},
        {"role": "user", "content": user_content},
    ]

    content, usage = await llm_client.chat(role="analyst", messages=messages)

    # 截断到 300 字
    if len(content) > 300:
        content = content[:297] + "..."
        logger.warning("[Analyzer] iter_lessons truncated to 300 chars")

    return content, usage


# ─── 3. 生成 Slot 建议 ────────────────────────────────────────────────────────

def update_slot_recommendations(
    pattern_stats: dict[tuple[str, str, str], PatternStat],
    target_hard_rate: float = 0.4,
) -> list[dict]:
    """
    基于 pattern_stats 生成下轮出题建议。

    规则：
    - hard_rate < target_hard_rate 且 count >= 3 → 建议加强攻击（调整 recipe）
    - hard_rate >= target_hard_rate → 当前配方有效，维持
    - count < 3 → 样本不足，暂不调整

    Returns:
        list[dict] 含 level/domain/recipe/action/reason
    """
    recommendations = []

    for (level, domain, recipe), stat in pattern_stats.items():
        if stat.count < 3:
            continue  # 样本不足，不给建议

        if stat.hard_rate < target_hard_rate:
            recommendations.append({
                "level": level,
                "domain": domain,
                "recipe": recipe,
                "action": "strengthen_attack",
                "reason": (
                    f"hard_rate={stat.hard_rate:.1%} 低于目标 {target_hard_rate:.1%}，"
                    f"建议在 {domain}/{level} 组合中切换更强攻击配方"
                ),
            })
        else:
            recommendations.append({
                "level": level,
                "domain": domain,
                "recipe": recipe,
                "action": "maintain",
                "reason": f"hard_rate={stat.hard_rate:.1%} 达标，维持当前配方",
            })

    return recommendations


# ─── 4. 保存 step7_summary.json ──────────────────────────────────────────────

def save_iter_summary(
    iter_summary: IterSummary,
    output_dir: Path,
) -> None:
    """
    保存 iter{N}/step7_summary.json。

    Args:
        iter_summary: IterSummary 实例（含 iter_lessons + pattern_stats + next_recs）
        output_dir: 实验根目录
    """
    iter_dir = output_dir / f"iter{iter_summary.iter_num}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    path = iter_dir / "step7_summary.json"

    pattern_list = []
    for stat in iter_summary.pattern_stats:
        pattern_list.append({
            "level": stat.level,
            "domain": stat.domain,
            "recipe": stat.recipe,
            "count": stat.count,
            "hard_count": stat.hard_count,
            "easy_count": stat.easy_count,
            "hard_rate": stat.hard_rate,
        })

    data = {
        "iter_num": iter_summary.iter_num,
        "iter_lessons": iter_summary.iter_lessons,
        "pattern_stats": pattern_list,
        "next_iter_recommendations": iter_summary.next_iter_recommendations,
        "bank_snapshot": iter_summary.bank_snapshot,
        "cost_usd": iter_summary.cost_usd,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"[iter{iter_summary.iter_num}][Analyzer] step7_summary.json saved")


def load_iter_summary(output_dir: Path, iter_num: int) -> Optional[IterSummary]:
    """加载指定 iter 的 step7_summary.json，不存在时返回 None。"""
    path = output_dir / f"iter{iter_num}" / "step7_summary.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    pattern_stats = [
        PatternStat(
            level=ps["level"],
            domain=ps["domain"],
            recipe=ps["recipe"],
            count=ps["count"],
            hard_count=ps["hard_count"],
            easy_count=ps["easy_count"],
        )
        for ps in data.get("pattern_stats", [])
    ]
    return IterSummary(
        iter_num=data["iter_num"],
        pattern_stats=pattern_stats,
        iter_lessons=data.get("iter_lessons", ""),
        next_iter_recommendations=data.get("next_iter_recommendations", []),
        bank_snapshot=data.get("bank_snapshot", {}),
        cost_usd=data.get("cost_usd", 0.0),
    )
