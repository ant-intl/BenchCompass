"""
engine/cost_tracker.py — 成本追踪与汇总

职责：
1. compute_cost(usage, prices_config) → 为每个 LLMUsage 计算 cost_usd
2. build_cost_summary(qid, usages_by_step) → 汇总 CostSummary
3. save_cost_report(cost_summaries, output_dir, iter_num) → 写 iter{N}/cost_report.json
4. load_cost_report(output_dir, iter_num) → 读取已有 cost_report.json
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .models import CostSummary, LLMUsage

logger = logging.getLogger(__name__)


def compute_cost(usage: LLMUsage, api_prices: dict) -> float:
    """
    根据 api_prices 配置计算单次 LLM 调用成本（USD）。

    Args:
        usage: LLMUsage 实例（含 role + token counts）
        api_prices: config.api_prices dict，keyed by role name

    Returns:
        cost_usd: float
    """
    role_prices = api_prices.get(usage.role, {})
    if not role_prices:
        return 0.0

    input_price = role_prices.get("input_price_per_1m", 0.0)
    output_price = role_prices.get("output_price_per_1m", 0.0)
    thinking_price = role_prices.get("thinking_price_per_1m", output_price)

    cost = (
        usage.prompt_tokens * input_price / 1_000_000
        + usage.completion_tokens * output_price / 1_000_000
        + usage.thinking_tokens * thinking_price / 1_000_000
    )
    return round(cost, 8)


def build_cost_summary(
    qid: str,
    step3_usage: Optional[LLMUsage] = None,
    step4_usage: Optional[LLMUsage] = None,
    step5_usages: Optional[list[LLMUsage]] = None,
) -> CostSummary:
    """
    汇总单道题的成本。
    调用前应先对各 usage 调用 compute_cost() 设置 cost_usd。
    """
    summary = CostSummary(
        qid=qid,
        step3_usage=step3_usage,
        step4_usage=step4_usage,
        step5_usages=step5_usages or [],
    )
    summary.compute_total()
    return summary


def aggregate_iter_costs(
    cost_summaries: list[CostSummary],
) -> dict:
    """
    聚合一轮中所有题目的成本，输出 cost_report dict。

    Returns:
        {
          "total_cost_usd": float,
          "total_chars": int,
          "by_role": {"generator": {"cost_usd": ..., "tokens": ..., "chars": ...}, ...},
          "per_question_avg": float,
          "question_count": int,
        }
    """
    total_usd = 0.0
    total_chars = 0
    by_role: dict[str, dict] = {}

    for cs in cost_summaries:
        total_usd += cs.total_cost_usd
        total_chars += cs.total_chars

        all_usages: list[LLMUsage] = []
        if cs.step3_usage:
            all_usages.append(cs.step3_usage)
        if cs.step4_usage:
            all_usages.append(cs.step4_usage)
        all_usages.extend(cs.step5_usages)

        for u in all_usages:
            if u.role not in by_role:
                by_role[u.role] = {"cost_usd": 0.0, "tokens": 0, "chars": 0}
            by_role[u.role]["cost_usd"] += u.cost_usd
            by_role[u.role]["tokens"] += u.prompt_tokens + u.completion_tokens + u.thinking_tokens
            by_role[u.role]["chars"] += u.prompt_chars + u.completion_chars

    n = len(cost_summaries)
    return {
        "total_cost_usd": round(total_usd, 6),
        "total_chars": total_chars,
        "by_role": {k: {
            "cost_usd": round(v["cost_usd"], 6),
            "tokens": v["tokens"],
            "chars": v["chars"],
        } for k, v in by_role.items()},
        "per_question_avg": round(total_usd / n, 8) if n > 0 else 0.0,
        "question_count": n,
    }


def save_cost_report(
    cost_summaries: list[CostSummary],
    output_dir: Path,
    iter_num: int,
) -> dict:
    """
    保存 iter{N}/cost_report.json，并返回聚合报告 dict。
    """
    iter_dir = output_dir / f"iter{iter_num}"
    iter_dir.mkdir(parents=True, exist_ok=True)

    report = aggregate_iter_costs(cost_summaries)
    path = iter_dir / "cost_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info(
        f"[iter{iter_num}][Cost] Total: ${report['total_cost_usd']:.4f} "
        f"({report['question_count']} questions, avg=${report['per_question_avg']:.6f}/q)"
    )
    return report


def load_cost_report(output_dir: Path, iter_num: int) -> Optional[dict]:
    """加载已有 cost_report.json，不存在时返回 None。"""
    path = output_dir / f"iter{iter_num}" / "cost_report.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def enrich_usage_with_cost(usage: LLMUsage, api_prices: dict) -> LLMUsage:
    """原地设置 usage.cost_usd，返回 usage 本身（便于链式调用）。"""
    usage.cost_usd = compute_cost(usage, api_prices)
    return usage
