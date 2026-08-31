"""
engine/evolver_v8.py — Step 6: 进化模型 + 攻击池更新

职责：
1. 按 context_id（来自 source_chunk_ids[0]）分组，对本轮结果生成经验总结
2. 将经验写入 attack_pool.lessons_by_context[context_id]
3. 更新 attack_pool.pool 中各模式的命中率统计
4. HARD_CASE 分组：挖掘可泛化的新攻击模式（EmergenceEntry），存储到 emerged_attack_patterns.json
5. TOO_EASY/BAD_QUESTION 分组：分析攻击失败原因（FailureAnalysis），存储到 failure_analyses.jsonl
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from .attack_patterns import ATTACK_PATTERNS
from .llm_client_v8 import LLMClientV8
from .models_v8 import (
    AttackPool,
    AttackPoolEntry,
    EmergenceEntry,
    FailureAnalysis,
    HardenedQuestion,
    JudgeResult,
    LessonEntry,
)
from .prompt_builder_v8 import build_evolver_prompt

logger = logging.getLogger(__name__)


def _parse_evolver_json(text: str) -> dict:
    """从 evolver LLM 输出中解析 JSON 结构"""
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean, re.DOTALL)
    raw = md_match.group(1) if md_match else clean.strip()
    try:
        return json.loads(raw if raw.startswith("{") else re.search(r"\{.*\}", raw, re.DOTALL).group(0))
    except Exception:
        return {}


async def run_evolver(
    hardened_list: list[HardenedQuestion],
    judge_results: list[JudgeResult],
    attack_pool: AttackPool,
    llm: LLMClientV8,
    output_path: Path,
    pool_path: Path,
    emerged_path: Optional[Path] = None,
    failure_path: Optional[Path] = None,
) -> list[LessonEntry]:
    """
    运行进化模型：
    1. 按 context_id (source_chunk_ids[0]) 分组，为每个 context 生成结构化经验
    2. 分别处理 HARD_CASE（挖掘新攻击模式）和失败 case（分析失败原因）
    3. 更新攻击池统计并保存
    """
    hardened_by_qid = {h.qid: h for h in hardened_list}
    judge_by_qid = {jr.qid: jr for jr in judge_results}

    # 更新攻击池命中率统计
    _update_attack_pool_stats(judge_results, attack_pool)

    # 按 context_id 分组（使用 source_chunk_ids[0] 作为稳定 key）
    context_groups: dict[str, list[JudgeResult]] = {}
    for jr in judge_results:
        h = hardened_by_qid.get(jr.qid)
        if not h:
            continue
        cid = h.source_chunk_ids[0] if h.source_chunk_ids else h.base_qid
        context_groups.setdefault(cid, []).append(jr)

    lessons: list[LessonEntry] = []
    all_emergences: list[EmergenceEntry] = []
    all_failures: list[FailureAnalysis] = []

    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def _process_context(context_id: str, jrs: list[JudgeResult]) -> tuple[list[LessonEntry], list[EmergenceEntry], list[FailureAnalysis]]:
        hqs = [hardened_by_qid[jr.qid] for jr in jrs if jr.qid in hardened_by_qid]
        if not hqs:
            return [], [], []

        bloom_level = hqs[0].bloom_level
        prev_lessons = attack_pool.lessons_by_context.get(context_id, [])

        # 调用 evolver LLM（统一输出 JSON）
        messages = build_evolver_prompt(
            judge_results=jrs,
            hardened_questions=hqs,
            context_id=context_id,
            bloom_level=bloom_level,
            prev_lessons=prev_lessons,
        )
        try:
            content, _, _ = await llm.chat(role="evolver", messages=messages)
            data = _parse_evolver_json(content)
        except Exception as e:
            logger.error(f"[Evolver] context {context_id} LLM error: {e}")
            data = {}

        lesson_text = data.get("lesson", "").strip()

        # 更新 lessons_by_context
        if lesson_text:
            pool_lessons = attack_pool.lessons_by_context.setdefault(context_id, [])
            if lesson_text not in pool_lessons:
                pool_lessons.append(lesson_text)
                attack_pool.lessons_by_context[context_id] = pool_lessons[-5:]

        # 处理涌现的新攻击模式（来自 HARD_CASE）
        ctx_emergences: list[EmergenceEntry] = []
        hard_cases = [jr for jr in jrs if jr.v8_category == "HARD_CASE"]
        if hard_cases and data.get("emerged_pattern"):
            ep = data["emerged_pattern"]
            if ep.get("name") and ep.get("mechanism"):
                iter_num = hqs[0].iter_num
                seq = uuid.uuid4().hex[:6]
                emerge_id = f"EMERGED_{iter_num}_{seq}"
                ctx_emergences.append(EmergenceEntry(
                    emerge_id=emerge_id,
                    name=ep.get("name", ""),
                    name_zh=ep.get("name_zh", ep.get("name", "")),
                    mechanism=ep.get("mechanism", ""),
                    construction=ep.get("construction", ""),
                    bloom_levels=ep.get("bloom_levels", [bloom_level]),
                    source_qid=hard_cases[0].qid,
                    source_context_id=context_id,
                    iter_discovered=iter_num,
                    bloom_level_discovered=bloom_level,
                    confidence=ep.get("confidence", "medium"),
                ))
                logger.info(f"[Evolver] Emerged new pattern: {emerge_id} ({ep.get('name_zh', '')})")

        # 处理失败分析（TOO_EASY / BAD_QUESTION）
        ctx_failures: list[FailureAnalysis] = []
        fail_analyses = data.get("failure_analyses", [])
        fa_by_qid = {fa.get("qid"): fa for fa in fail_analyses if isinstance(fa, dict) and fa.get("qid")}
        for jr in jrs:
            if jr.v8_category in ("TOO_EASY", "BAD_QUESTION"):
                fa = fa_by_qid.get(jr.qid, {})
                ctx_failures.append(FailureAnalysis(
                    qid=jr.qid,
                    attack_codes=jr.attack_codes,
                    v8_category=jr.v8_category,
                    failure_reason=fa.get("failure_reason", ""),
                    attack_defect=fa.get("attack_defect", ""),
                    improvement=fa.get("improvement", ""),
                ))

        # 更新 failure_analyses_by_context
        if ctx_failures:
            existing_fa = attack_pool.failure_analyses_by_context.setdefault(context_id, [])
            for fa in ctx_failures:
                existing_fa.append({
                    "qid": fa.qid,
                    "attack_codes": fa.attack_codes,
                    "v8_category": fa.v8_category,
                    "failure_reason": fa.failure_reason,
                    "attack_defect": fa.attack_defect,
                    "improvement": fa.improvement,
                })
            # 滚动保留最近 20 条
            attack_pool.failure_analyses_by_context[context_id] = existing_fa[-20:]

        # 构建 LessonEntry
        ctx_lessons: list[LessonEntry] = []
        for jr in jrs:
            h = hardened_by_qid.get(jr.qid)
            if not h:
                continue
            ctx_lessons.append(LessonEntry(
                context_id=context_id,
                iter_num=h.iter_num,
                attack_codes=jr.attack_codes,
                effective=jr.attack_effective,
                qid=jr.qid,
                lesson_text=lesson_text,
            ))
        return ctx_lessons, ctx_emergences, ctx_failures

    tasks = [_process_context(cid, jrs) for cid, jrs in context_groups.items()]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for result in raw_results:
            if isinstance(result, Exception):
                logger.error(f"[Evolver] context group error: {result}")
                continue
            ctx_lessons, ctx_emergences, ctx_failures = result
            for le in ctx_lessons:
                lessons.append(le)
                f.write(json.dumps({
                    "context_id": le.context_id,
                    "iter_num": le.iter_num,
                    "attack_codes": le.attack_codes,
                    "effective": le.effective,
                    "qid": le.qid,
                    "lesson_text": le.lesson_text,
                }, ensure_ascii=False) + "\n")
            all_emergences.extend(ctx_emergences)
            all_failures.extend(ctx_failures)

    # 保存涌现的新攻击模式
    if all_emergences:
        _save_emergences(all_emergences, emerged_path or pool_path.parent / "emerged_attack_patterns.json")

    # 保存失败分析
    if all_failures:
        _save_failures(all_failures, failure_path or pool_path.parent / "failure_analyses.jsonl")

    # 保存更新后的攻击池
    save_attack_pool(attack_pool, pool_path)

    n_effective = sum(1 for le in lessons if le.effective)
    logger.info(
        f"[Evolver] Generated {len(lessons)} lesson entries; "
        f"effective={n_effective}; emerged={len(all_emergences)}; failures={len(all_failures)}; "
        f"pool saved to {pool_path}"
    )
    return lessons


def _save_emergences(emergences: list[EmergenceEntry], path: Path) -> None:
    """追加写入涌现的新攻击模式（JSON array 格式）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = []
    for em in emergences:
        existing.append({
            "emerge_id": em.emerge_id,
            "name": em.name,
            "name_zh": em.name_zh,
            "mechanism": em.mechanism,
            "construction": em.construction,
            "bloom_levels": em.bloom_levels,
            "source_qid": em.source_qid,
            "source_context_id": em.source_context_id,
            "iter_discovered": em.iter_discovered,
            "bloom_level_discovered": em.bloom_level_discovered,
            "confidence": em.confidence,
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    logger.info(f"[Evolver] Saved {len(emergences)} emerged patterns to {path}")


def _save_failures(failures: list[FailureAnalysis], path: Path) -> None:
    """追加写入失败分析（JSONL 格式）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for fa in failures:
            f.write(json.dumps({
                "qid": fa.qid,
                "attack_codes": fa.attack_codes,
                "v8_category": fa.v8_category,
                "failure_reason": fa.failure_reason,
                "attack_defect": fa.attack_defect,
                "improvement": fa.improvement,
            }, ensure_ascii=False) + "\n")


def _update_attack_pool_stats(
    judge_results: list[JudgeResult],
    pool: AttackPool,
) -> None:
    """更新攻击池中各模式的 attempts/hits 统计"""
    for jr in judge_results:
        if not jr.question_valid:
            continue  # 题目无效，不计入攻击统计
        bloom = jr.bloom_level
        if bloom not in pool.pool:
            pool.pool[bloom] = {}
        for code in jr.attack_codes:
            if code not in pool.pool[bloom]:
                pool.pool[bloom][code] = AttackPoolEntry()
            pool.pool[bloom][code].update(jr.attack_effective)


def load_attack_pool(pool_path: Path, config_pool: dict[str, list[str]]) -> AttackPool:
    """
    从文件加载攻击池；若文件不存在则从 config 初始化。
    config_pool: {bloom_level: [attack_codes]} 来自 experiment YAML
    """
    if pool_path.exists():
        with open(pool_path, encoding="utf-8") as f:
            data = json.load(f)
        pool = AttackPool.from_dict(data)
        logger.info(f"[AttackPool] Loaded from {pool_path}")
    else:
        pool = AttackPool()
        logger.info("[AttackPool] Initialized fresh (no existing pool file)")

    # 确保 config 中列出的模式都存在于 pool 中
    for bloom_level, codes in config_pool.items():
        if bloom_level not in pool.pool:
            pool.pool[bloom_level] = {}
        for code in codes:
            if code not in pool.pool[bloom_level]:
                pool.pool[bloom_level][code] = AttackPoolEntry()

    return pool


def save_attack_pool(pool: AttackPool, pool_path: Path) -> None:
    """将攻击池持久化到 JSON 文件"""
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pool_path, "w", encoding="utf-8") as f:
        json.dump(pool.to_dict(), f, ensure_ascii=False, indent=2)
