"""
tools/export.py — 训练数据导出

职责：
1. export_sft: bank → SFT jsonl（MEDIUM_L1 + L0_EASY + HARD_L234，含 thinking）
2. export_dpo: bank → DPO pairs（HARD_L234/HARD_RESISTANT，closed_result 作 rejects）
3. verify_cot: 用 evaluator LLM 验证 CoT 逻辑是否支撑答案
4. fill_cot_if_missing: 对 thinking=null 的条目调用 analyst LLM 补写 CoT

SFT 格式：
{
  "messages": [
    {"role": "user", "content": "{question_body}"},
    {"role": "assistant", "content": "<think>\n{thinking}\n</think>\n\n{answer_text}"}
  ],
  "metadata": {"qid": "...", "level": "...", "v7_category": "...", "thinking_source": "model|filled"}
}

DPO 格式：
{
  "prompt": "{question_body}",
  "chosen": "{correct_answer} + {explanation}",
  "rejected": "{model_wrong_answer}",
  "metadata": {"qid": "...", "level": "...", "v7_category": "..."}
}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from engine.models import BankEntry, V7Category

logger = logging.getLogger(__name__)

# 默认 SFT 导出类别
DEFAULT_SFT_CATEGORIES = {"L0_EASY", "MEDIUM_L1", "MEDIUM_L234", "HARD_L234"}

# DPO 导出类别（需要 closed_result 作为 rejected）
DPO_CATEGORIES = {"HARD_L234", "HARD_EXTREME", "HARD_RESISTANT"}


def _strip_reasoning_noise(text: Optional[str]) -> str:
    if not text:
        return ""
    cleaned = text.replace("<think>", "").replace("</think>", "")
    noisy_prefixes = (
        "system:",
        "assistant:",
        "user:",
        "你是一位",
        "请按照",
        "输出格式",
        "结论：",
        "结论:",
        "依据：",
        "依据:",
        "缺陷定位：",
        "缺陷定位:",
        "评分误判：",
        "评分误判:",
    )
    lines = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line:
            continue
        if any(line.lower().startswith(prefix.lower()) for prefix in noisy_prefixes):
            continue
        if line.startswith("```"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _pick_reasoning(entry: BankEntry) -> tuple[str, str]:
    if entry.v7_category == V7Category.HARD_L234:
        primary = [
            ("hint_result.thinking", entry.hint_result.thinking if entry.hint_result else None),
            ("context_result.thinking", entry.context_result.thinking if entry.context_result else None),
        ]
    elif entry.v7_category == V7Category.MEDIUM_L234:
        primary = [
            ("context_result.thinking", entry.context_result.thinking if entry.context_result else None),
            ("hint_result.thinking", entry.hint_result.thinking if entry.hint_result else None),
        ]
    else:
        primary = []

    candidates = primary + [
        ("open_result.thinking", entry.open_result.thinking if entry.open_result else None),
        ("closed_result.thinking", entry.closed_result.thinking if entry.closed_result else None),
        ("hint_result.thinking", entry.hint_result.thinking if entry.hint_result else None),
        ("context_result.thinking", entry.context_result.thinking if entry.context_result else None),
        ("hint_result.judge_reason", entry.hint_result.judge_reason if entry.hint_result else None),
        ("context_result.judge_reason", entry.context_result.judge_reason if entry.context_result else None),
        ("open_result.judge_reason", entry.open_result.judge_reason if entry.open_result else None),
        ("closed_result.judge_reason", entry.closed_result.judge_reason if entry.closed_result else None),
        ("gen_thinking", entry.gen_thinking),
    ]
    for source, text in candidates:
        cleaned = _strip_reasoning_noise(text)
        if cleaned:
            return cleaned, source
    return "", "none"


def _reasoning_fields(entry: BankEntry) -> dict[str, str]:
    def _clean_or_unknown(text: Optional[str]) -> str:
        cleaned = _strip_reasoning_noise(text)
        return cleaned if cleaned else "unk"

    return {
        "hint_reasoning": _clean_or_unknown(entry.hint_result.thinking if entry.hint_result else None),
        "open_reasoning": _clean_or_unknown(entry.open_result.thinking if entry.open_result else None),
        "closed_reasoning": _clean_or_unknown(entry.closed_result.thinking if entry.closed_result else None),
        "context_reasoning": _clean_or_unknown(entry.context_result.thinking if entry.context_result else None),
        "hint_judge_reason": _clean_or_unknown(entry.hint_result.judge_reason if entry.hint_result else None),
        "open_judge_reason": _clean_or_unknown(entry.open_result.judge_reason if entry.open_result else None),
        "closed_judge_reason": _clean_or_unknown(entry.closed_result.judge_reason if entry.closed_result else None),
        "context_judge_reason": _clean_or_unknown(entry.context_result.judge_reason if entry.context_result else None),
        "gen_thinking": _clean_or_unknown(entry.gen_thinking),
    }


# ─── SFT 导出 ─────────────────────────────────────────────────────────────────

def _build_assistant_content(entry: BankEntry) -> tuple[str, str]:
    """
    构建 SFT assistant content 和 thinking_source 标记。

    Returns:
        (assistant_content, thinking_source)
    """
    q = entry.question
    answer_text = f"{q.answer}\n\n{q.explanation}" if q.explanation else q.answer

    thinking, source = _pick_reasoning(entry)
    if thinking:
        content = f"<think>\n{thinking.strip()}\n</think>\n\n{answer_text}"
    else:
        # 无 thinking：直接输出 answer（如需补写 CoT，调用 fill_cot_if_missing）
        content = answer_text
        source = "none"

    return content, source


def export_sft(
    bank_entries: list[BankEntry],
    output_path: Path,
    include_categories: Optional[set[str]] = None,
) -> int:
    """
    导出 SFT jsonl 训练数据。

    Args:
        bank_entries: BankEntry 列表（来自 load_bank）
        output_path: 输出路径
        include_categories: 导出的 V7Category 名称集合（默认 DEFAULT_SFT_CATEGORIES）

    Returns:
        导出条数
    """
    cats = include_categories or DEFAULT_SFT_CATEGORIES
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in bank_entries:
            if entry.v7_category.value not in cats:
                continue
            if entry.status != "done":
                continue

            q = entry.question
            assistant_content, thinking_source = _build_assistant_content(entry)

            record = {
                "messages": [
                    {"role": "user", "content": q.body},
                    {"role": "assistant", "content": assistant_content},
                ],
                "metadata": {
                    "qid": entry.qid,
                    "level": q.level,
                    "v7_category": entry.v7_category.value,
                    "question_type": q.question_type,
                    "thinking_source": thinking_source,
                    "primary_reasoning_source": thinking_source,
                    "reasoning_fields": _reasoning_fields(entry),
                    "gen_thinking_present": bool(entry.gen_thinking),
                    "iter_created": entry.iter_created,
                    "rubrics": q.rubrics,
                },
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    logger.info(f"[Export SFT] Written {count} records → {output_path}")
    return count


# ─── DPO 导出 ─────────────────────────────────────────────────────────────────

def export_dpo(
    bank_entries: list[BankEntry],
    output_path: Path,
    include_categories: Optional[set[str]] = None,
) -> int:
    """
    导出 DPO pairs。

    chosen: 正确答案 + 解释
    rejected: closed_result 中模型的错误回答（闭卷评测时作答，通常是错的）

    只导出有 closed_result.model_answer 且该答案与正确答案不同的条目。

    Args:
        bank_entries: BankEntry 列表
        output_path: 输出路径
        include_categories: 导出的类别集合（默认 DPO_CATEGORIES）

    Returns:
        导出条数
    """
    cats = include_categories or DPO_CATEGORIES
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    skipped = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in bank_entries:
            if entry.v7_category.value not in cats:
                continue
            if entry.status != "done":
                continue
            if not entry.closed_result or not entry.closed_result.model_answer:
                skipped += 1
                continue

            q = entry.question
            chosen = f"{q.answer}\n\n{q.explanation}" if q.explanation else q.answer
            rejected = entry.closed_result.model_answer

            # 如果 rejected == chosen（模型偶然答对），跳过
            if rejected.strip() == chosen.strip():
                skipped += 1
                continue

            record = {
                "prompt": q.body,
                "chosen": chosen,
                "rejected": rejected,
                "metadata": {
                    "qid": entry.qid,
                    "level": q.level,
                    "v7_category": entry.v7_category.value,
                    "question_type": q.question_type,
                    "closed_score": entry.closed_result.score,
                    "iter_created": entry.iter_created,
                },
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    logger.info(f"[Export DPO] Written {count} records, skipped {skipped} → {output_path}")
    return count


# ─── CoT 补写（无 thinking 时调用）─────────────────────────────────────────────

async def fill_cot_if_missing(
    bank_entries: list[BankEntry],
    llm_client,          # LLMClient 实例（analyst 角色）
    limit: Optional[int] = None,
) -> list[BankEntry]:
    """
    对 gen_thinking 为空的 done 条目，调用 LLM 补写 CoT。
    just in place 修改 entry.gen_thinking，返回已更新的条目列表。

    Args:
        bank_entries: 所有 BankEntry
        llm_client: LLMClient（使用 analyst 角色）
        limit: 最多补写多少条（None = 全部）

    Returns:
        已补写 CoT 的 BankEntry 列表
    """
    filled = []
    for entry in bank_entries:
        if entry.status != "done" or entry.gen_thinking:
            continue
        if limit is not None and len(filled) >= limit:
            break

        q = entry.question
        prompt = (
            f"以下是一道金融专业题目，请为给出的正确答案撰写逐步推理过程（CoT），"
            f"要求：严格推导，忠实于答案，不超过300字。\n\n"
            f"题目：{q.body}\n\n"
            f"正确答案：{q.answer}\n\n"
            f"解析：{q.explanation}\n\n"
            f"请直接输出推理过程（不需要重复答案）："
        )
        messages = [
            {"role": "system", "content": "你是一位金融专业专家，擅长逐步推理。"},
            {"role": "user", "content": prompt},
        ]
        try:
            cot, _ = await llm_client.chat(role="analyst", messages=messages)
            entry.gen_thinking = cot.strip()
            filled.append(entry)
            logger.debug(f"[Export] CoT filled for {entry.qid}")
        except Exception as e:
            logger.warning(f"[Export] CoT fill failed for {entry.qid}: {e}")

    logger.info(f"[Export] Filled CoT for {len(filled)} entries")
    return filled


# ─── 统计摘要 ─────────────────────────────────────────────────────────────────

def export_summary(
    bank_entries: list[BankEntry],
    output_path: Path,
) -> dict:
    """
    导出 export_summary.json：各类别数量、thinking 覆盖率等统计。
    """
    from collections import Counter

    cat_counts: Counter = Counter()
    thinking_count = 0

    for entry in bank_entries:
        if entry.status == "done":
            cat_counts[entry.v7_category.value] += 1
            if entry.gen_thinking:
                thinking_count += 1

    total_done = sum(cat_counts.values())
    summary = {
        "total_done": total_done,
        "by_category": dict(cat_counts),
        "thinking_coverage": round(thinking_count / total_done, 4) if total_done > 0 else 0.0,
        "thinking_count": thinking_count,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ─── CLI 入口 ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path as P
    from engine.bank import load_bank

    parser = argparse.ArgumentParser(description="Export bank to SFT/DPO jsonl")
    parser.add_argument("--output-dir", required=True, help="Experiment output directory (contains bank.jsonl)")
    parser.add_argument("--sft", action="store_true", help="Export SFT training data")
    parser.add_argument("--dpo", action="store_true", help="Export DPO pairs")
    parser.add_argument("--categories", nargs="*", help="V7Category names to include")
    parser.add_argument("--summary", action="store_true", help="Print export summary")
    args = parser.parse_args()

    exp_dir = P(args.output_dir)
    if not (exp_dir / "bank.jsonl").exists():
        print(f"[Error] bank.jsonl not found in {exp_dir}", file=sys.stderr)
        sys.exit(1)

    entries = load_bank(exp_dir)
    cats = set(args.categories) if args.categories else None

    if args.sft:
        n = export_sft(entries, exp_dir / "export_sft.jsonl", include_categories=cats)
        print(f"SFT: {n} records → {exp_dir}/export_sft.jsonl")

    if args.dpo:
        n = export_dpo(entries, exp_dir / "export_dpo.jsonl", include_categories=cats)
        print(f"DPO: {n} records → {exp_dir}/export_dpo.jsonl")

    if args.summary:
        s = export_summary(entries, exp_dir / "export_summary.json")
        print(f"Summary: {s}")
