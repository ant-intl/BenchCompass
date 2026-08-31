"""
engine/bank_reader.py — Step 1: 读取 V7 bank.jsonl，提取 CONTEXT_RESCUED 条目

CONTEXT_RESCUED 定义：v7_category == "CONTEXT_RESCUED"
这些题目已满足：闭卷失败 + 开卷（有 context）通过，是理想的攻击迭代起点。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .models_v8 import BaseQuestion

logger = logging.getLogger(__name__)


def load_context_rescued_items(bank_path: Path) -> list[BaseQuestion]:
    """
    从 V7 bank.jsonl 读取所有 v7_category == CONTEXT_RESCUED 的条目，
    解析为 BaseQuestion 列表。
    """
    if not bank_path.exists():
        raise FileNotFoundError(f"bank.jsonl not found: {bank_path}")

    items: list[BaseQuestion] = []
    skipped = 0

    with open(bank_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"[BankReader] Line {line_no}: JSON parse error: {e}")
                skipped += 1
                continue

            if data.get("v7_category") != "CONTEXT_RESCUED":
                continue

            bloom_level = data.get("bloom_level", "")
            # 只处理 L2-L5（跳过 L1）
            if bloom_level not in ("L2", "L3", "L4", "L5"):
                continue

            context = data.get("context", "")
            if not context:
                logger.debug(f"[BankReader] {data.get('qid','?')} skipped: empty context")
                skipped += 1
                continue

            body = data.get("body", "").strip()
            if not body:
                logger.debug(f"[BankReader] {data.get('qid','?')} skipped: empty body")
                skipped += 1
                continue

            # 解析 rubrics（可能在 rubrics 或 rubric_items 字段）
            rubrics = data.get("rubrics") or data.get("rubric_items") or []
            if isinstance(rubrics, str):
                rubrics = [rubrics]

            # 解析 source_quotes
            source_quotes = data.get("source_quotes") or []
            if isinstance(source_quotes, str):
                source_quotes = [source_quotes]

            source_chunk_ids = data.get("source_chunk_ids") or []
            if isinstance(source_chunk_ids, str):
                source_chunk_ids = [source_chunk_ids]

            items.append(BaseQuestion(
                qid=data.get("qid", f"unknown_{line_no}"),
                bloom_level=bloom_level,
                bloom_standard_level=data.get("bloom_standard_level", _bloom_standard(bloom_level)),
                question_type=data.get("question_type", "open_qa"),
                body=body,
                answer=data.get("answer", "") or data.get("reference_answer", ""),
                reference_answer=data.get("reference_answer", "") or data.get("answer", ""),
                explanation=data.get("explanation", ""),
                rubrics=rubrics,
                source_quotes=source_quotes,
                source_chunk_ids=source_chunk_ids,
                context=context,
                choices=data.get("choices") or {},
                hint=data.get("hint", "") or "",
                metadata=data.get("metadata") or {},
                orig_v7_category="CONTEXT_RESCUED",
            ))

    logger.info(
        f"[BankReader] Loaded {len(items)} CONTEXT_RESCUED items "
        f"(L2-L5) from {bank_path.name}; skipped={skipped}"
    )
    return items


def save_context_rescued(items: list[BaseQuestion], output_path: Path) -> None:
    """将提取的 BaseQuestion 保存为 JSONL 中间文件"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in items:
            record = {
                "qid": item.qid,
                "bloom_level": item.bloom_level,
                "bloom_standard_level": item.bloom_standard_level,
                "question_type": item.question_type,
                "body": item.body,
                "answer": item.answer,
                "reference_answer": item.reference_answer,
                "explanation": item.explanation,
                "rubrics": item.rubrics,
                "source_quotes": item.source_quotes,
                "source_chunk_ids": item.source_chunk_ids,
                "context": item.context,
                "hint": item.hint,
                "orig_v7_category": item.orig_v7_category,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"[BankReader] Saved {len(items)} items to {output_path}")


def _bloom_standard(bloom_level: str) -> str:
    return {
        "L1": "Remember",
        "L2": "Understand",
        "L3": "Apply",
        "L4": "Analyze",
        "L5": "Evaluate",
    }.get(bloom_level, "")
