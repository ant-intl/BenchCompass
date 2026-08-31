#!/usr/bin/env python3
"""
run_v8.py — CBP Bench v8 主入口

V8 以 V7 bank.jsonl 中的 CONTEXT_RESCUED 条目为起点，
通过攻击手段迭代生成更难的题目，直至产出答题模型无法作答的 HARD_CASE。

Usage:
    python run_v8.py --config config/experiment_v8_pilot.yaml
    python run_v8.py --config config/experiment_v8_pilot.yaml --resume
    python run_v8.py --config config/experiment_v8_pilot.yaml --iter 1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from engine.config_v8 import load_config
from engine.models_v8 import AttackPool, BaseQuestion, HardenedQuestion, JudgeResult, V8BankEntry
from engine.bank_reader import load_context_rescued_items, save_context_rescued
from engine.slot_planner import plan_attack_slots, plan_attack_slots_semantic, save_slots
from engine.generator_v8 import run_generator
from engine.answerer_v8 import run_answerer
from engine.judge_v8 import run_judge
from engine.evolver_v8 import run_evolver, load_attack_pool, save_attack_pool
from engine.llm_client_v8 import LLMClientV8

logger = logging.getLogger(__name__)


# ─── 日志初始化 ──────────────────────────────────────────────────────────────

def setup_logging(output_dir: Path, cfg) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / cfg.logging.log_file
    level = getattr(logging, cfg.logging.level.upper(), logging.INFO)
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"

    handlers: list[logging.Handler] = [logging.FileHandler(log_path, encoding="utf-8")]
    if cfg.logging.rich_console:
        try:
            from rich.logging import RichHandler
            handlers.append(RichHandler(rich_tracebacks=True, markup=False))
        except ImportError:
            handlers.append(logging.StreamHandler())
    else:
        handlers.append(logging.StreamHandler())

    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)
    logger.info(f"[Setup] Logging → {log_path}")


# ─── Bank 操作 ────────────────────────────────────────────────────────────────

def load_bank(bank_path: Path) -> list[dict]:
    if not bank_path.exists():
        return []
    items = []
    with open(bank_path, encoding="utf-8") as f:
        for line in f:
            try:
                items.append(json.loads(line.strip()))
            except Exception:
                pass
    return items


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def ensure_answer_results_complete(
    hardened_list: list[HardenedQuestion],
    answer_results: list,
    iter_num: int,
) -> None:
    expected_qids = {h.qid for h in hardened_list}
    answered_qids = {ar.qid for ar in answer_results if getattr(ar, "model_answer", "").strip()}
    missing = sorted(expected_qids - answered_qids)
    if missing:
        raise RuntimeError(
            f"[Iter {iter_num}] Step 4 provider failure suspected: "
            f"{len(missing)}/{len(expected_qids)} answers missing or empty. "
            f"First missing qids: {missing[:5]}"
        )


def ensure_judge_results_complete(
    hardened_list: list[HardenedQuestion],
    judge_results: list[JudgeResult],
    iter_num: int,
) -> None:
    expected_qids = {h.qid for h in hardened_list}
    judged_qids = {jr.qid for jr in judge_results}
    missing = sorted(expected_qids - judged_qids)
    if missing:
        raise RuntimeError(
            f"[Iter {iter_num}] Step 5 provider failure suspected: "
            f"{len(missing)}/{len(expected_qids)} judge results missing. "
            f"First missing qids: {missing[:5]}"
        )

    empty_bad = [
        jr for jr in judge_results
        if jr.v8_category == "BAD_QUESTION"
        and jr.question_score == 0
        and jr.context_score == 0
        and not jr.question_reason.strip()
        and not jr.context_reason.strip()
    ]
    if len(empty_bad) >= max(3, int(len(judge_results) * 0.1)):
        raise RuntimeError(
            f"[Iter {iter_num}] Step 5 provider failure suspected: "
            f"{len(empty_bad)}/{len(judge_results)} BAD_QUESTION rows have empty judge reasons. "
            f"First qids: {[jr.qid for jr in empty_bad[:5]]}"
        )


def append_to_bank(
    hardened_list: list[HardenedQuestion],
    judge_results: list[JudgeResult],
    bank_path: Path,
) -> int:
    """将本轮结果写入 bank.jsonl，返回新增条目数。

    Resume can re-enter a completed iteration. Keep bank append idempotent by
    qid so previously written items are not duplicated.
    """
    judge_by_qid = {jr.qid: jr for jr in judge_results}
    existing_qids: set[str] = set()
    if bank_path.exists():
        with open(bank_path, encoding="utf-8") as f:
            for line in f:
                try:
                    qid = json.loads(line.strip()).get("qid")
                    if qid:
                        existing_qids.add(qid)
                except Exception:
                    pass

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    n_added = 0
    with open(bank_path, "a", encoding="utf-8") as f:
        for h in hardened_list:
            if h.qid in existing_qids:
                continue
            jr = judge_by_qid.get(h.qid)
            if not jr:
                continue
            entry = V8BankEntry(
                qid=h.qid,
                base_qid=h.base_qid,
                v8_category=jr.v8_category,
                bloom_level=h.bloom_level,
                bloom_standard_level=h.bloom_standard_level,
                question_type=h.question_type,
                attack_codes=h.attack_codes,
                body=h.body,
                answer=h.answer,
                reference_answer=h.reference_answer,
                explanation=h.explanation,
                rubrics=h.rubrics,
                source_quotes=h.source_quotes,
                source_chunk_ids=h.source_chunk_ids,
                context=h.context,
                iter_created=h.iter_num,
                question_score=jr.question_score,
                context_score=jr.context_score,
                context_correct=jr.context_correct,
                attack_effective=jr.attack_effective,
                gen_thinking=h.gen_thinking,
            )
            f.write(json.dumps(_entry_to_dict(entry), ensure_ascii=False) + "\n")
            existing_qids.add(h.qid)
            n_added += 1

    return n_added


def _entry_to_dict(e: V8BankEntry) -> dict:
    return {
        "qid": e.qid,
        "base_qid": e.base_qid,
        "v8_category": e.v8_category,
        "bloom_level": e.bloom_level,
        "bloom_standard_level": e.bloom_standard_level,
        "question_type": e.question_type,
        "attack_codes": e.attack_codes,
        "body": e.body,
        "answer": e.answer,
        "reference_answer": e.reference_answer,
        "explanation": e.explanation,
        "rubrics": e.rubrics,
        "source_quotes": e.source_quotes,
        "source_chunk_ids": e.source_chunk_ids,
        "context": e.context,
        "iter_created": e.iter_created,
        "question_score": e.question_score,
        "context_score": e.context_score,
        "context_correct": e.context_correct,
        "attack_effective": e.attack_effective,
        "gen_thinking": e.gen_thinking,
    }


# ─── 迭代摘要 ─────────────────────────────────────────────────────────────────

def save_iter_summary(
    iter_num: int,
    judge_results: list[JudgeResult],
    output_path: Path,
) -> None:
    counter = Counter(jr.v8_category for jr in judge_results)
    n_hard = counter.get("HARD_CASE", 0)
    n_easy = counter.get("TOO_EASY", 0)
    n_bad = counter.get("BAD_QUESTION", 0)
    n_total = len(judge_results)

    summary = {
        "iter": iter_num,
        "total": n_total,
        "hard_case": n_hard,
        "too_easy": n_easy,
        "bad_question": n_bad,
        "hard_rate": round(n_hard / n_total, 3) if n_total else 0,
        "by_bloom": {},
        "by_attack": {},
    }

    # 按 bloom 分组统计
    bloom_data: dict[str, Counter] = {}
    for jr in judge_results:
        bl = jr.bloom_level
        if bl not in bloom_data:
            bloom_data[bl] = Counter()
        bloom_data[bl][jr.v8_category] += 1
    for bl, cnt in bloom_data.items():
        tot = sum(cnt.values())
        summary["by_bloom"][bl] = {
            "total": tot,
            "hard_case": cnt.get("HARD_CASE", 0),
            "hard_rate": round(cnt.get("HARD_CASE", 0) / tot, 3) if tot else 0,
        }

    # 按攻击模式统计
    attack_data: dict[str, Counter] = {}
    for jr in judge_results:
        for code in jr.attack_codes:
            if code not in attack_data:
                attack_data[code] = Counter()
            attack_data[code][jr.v8_category] += 1
    for code, cnt in attack_data.items():
        tot = sum(cnt.values())
        summary["by_attack"][code] = {
            "total": tot,
            "hard_case": cnt.get("HARD_CASE", 0),
            "hard_rate": round(cnt.get("HARD_CASE", 0) / tot, 3) if tot else 0,
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(
        f"[Iter {iter_num}] Summary: total={n_total} "
        f"HARD={n_hard} EASY={n_easy} BAD={n_bad} "
        f"hard_rate={summary['hard_rate']:.1%}"
    )


# ─── 总结报告 ─────────────────────────────────────────────────────────────────

def generate_final_report(output_dir: Path, max_iters: int) -> None:
    """生成跨迭代的汇总报告"""
    all_summaries = []
    for i in range(1, max_iters + 1):
        summary_path = output_dir / f"iter{i}" / "iter_summary.json"
        if summary_path.exists():
            with open(summary_path, encoding="utf-8") as f:
                all_summaries.append(json.load(f))

    if not all_summaries:
        return

    bank_path = output_dir / "bank.jsonl"
    bank_items = load_bank(bank_path)
    hard_cases = [it for it in bank_items if it.get("v8_category") == "HARD_CASE"]

    report = {
        "total_iters": len(all_summaries),
        "total_generated": sum(s.get("total", 0) for s in all_summaries),
        "total_hard_cases": len(hard_cases),
        "hard_case_bloom_dist": Counter(it.get("bloom_level", "") for it in hard_cases),
        "hard_case_attack_dist": {},
        "iter_summaries": all_summaries,
    }

    # 攻击模式统计
    attack_hits: dict[str, int] = {}
    for it in hard_cases:
        for code in it.get("attack_codes", []):
            attack_hits[code] = attack_hits.get(code, 0) + 1
    report["hard_case_attack_dist"] = attack_hits

    report_path = output_dir / "final_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    logger.info(
        f"[Report] Final report saved: {report_path} "
        f"({len(hard_cases)} HARD_CASE across {len(all_summaries)} iters)"
    )

    # Markdown 摘要
    md_lines = [
        f"# V8 实验报告",
        f"",
        f"- **总迭代轮次**：{len(all_summaries)}",
        f"- **总生成题数**：{sum(s.get('total', 0) for s in all_summaries)}",
        f"- **HARD_CASE 产出**：{len(hard_cases)}",
        f"",
        f"## 各轮迭代结果",
        f"",
        f"| 轮次 | 总题数 | HARD | EASY | BAD | HARD率 |",
        f"|------|--------|------|------|-----|--------|",
    ]
    for s in all_summaries:
        md_lines.append(
            f"| {s['iter']} | {s['total']} | {s['hard_case']} | "
            f"{s['too_easy']} | {s['bad_question']} | "
            f"{s.get('hard_rate', 0):.1%} |"
        )

    md_lines += [
        f"",
        f"## HARD_CASE Bloom 分布",
        f"",
    ]
    bloom_dist = Counter(it.get("bloom_level", "") for it in hard_cases)
    for bl in ["L2", "L3", "L4", "L5"]:
        md_lines.append(f"- {bl}: {bloom_dist.get(bl, 0)}")

    md_lines += [
        f"",
        f"## 攻击模式命中统计",
        f"",
    ]
    for code, cnt in sorted(attack_hits.items(), key=lambda x: -x[1]):
        md_lines.append(f"- 模式 {code}: {cnt} 次 HARD_CASE")

    md_path = output_dir / "final_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info(f"[Report] Markdown report → {md_path}")


# ─── 主流程 ──────────────────────────────────────────────────────────────────

async def main(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir, config)

    logger.info(f"[V8] Starting experiment: {config.exp_id}")
    logger.info(f"[V8] Output dir: {output_dir}")

    # ─── Step 1: 加载基础题目 ─────────────────────────────────────────────────
    base_items_path = output_dir / "step1_context_rescued.jsonl"
    if base_items_path.exists() and args.resume:
        logger.info("[Step 1] Loading cached CONTEXT_RESCUED items...")
        from engine.bank_reader import load_context_rescued_items as _load
        # Re-parse from saved intermediate (same format)
        base_items: list[BaseQuestion] = []
        with open(base_items_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line.strip())
                    base_items.append(BaseQuestion(
                        qid=d["qid"],
                        bloom_level=d["bloom_level"],
                        bloom_standard_level=d.get("bloom_standard_level", ""),
                        question_type=d.get("question_type", "open_qa"),
                        body=d["body"],
                        answer=d["answer"],
                        reference_answer=d.get("reference_answer", ""),
                        explanation=d.get("explanation", ""),
                        rubrics=d.get("rubrics", []),
                        source_quotes=d.get("source_quotes", []),
                        source_chunk_ids=d.get("source_chunk_ids", []),
                        context=d["context"],
                        hint=d.get("hint", ""),
                        orig_v7_category="CONTEXT_RESCUED",
                    ))
                except Exception as e:
                    logger.warning(f"[Step 1] Parse error: {e}")
    else:
        logger.info("[Step 1] Extracting CONTEXT_RESCUED items from V7 bank...")
        base_items = load_context_rescued_items(config.bank_path)
        save_context_rescued(base_items, base_items_path)

    if not base_items:
        logger.error("[Step 1] No CONTEXT_RESCUED items found. Check bank_path in config.")
        return

    logger.info(f"[Step 1] {len(base_items)} base items ready")
    base_by_qid = {item.qid: item for item in base_items}

    # ─── 初始化 LLM 客户端 ────────────────────────────────────────────────────
    llm = LLMClientV8(config)

    # ─── 加载/初始化攻击池 ────────────────────────────────────────────────────
    pool_path = output_dir / "attack_pool.json"
    attack_pool = load_attack_pool(pool_path, config.attack_pool)

    # ─── 加载已产出 HARD_CASE 的 base_qid（stop_on_hard_case 模式）────────────
    hard_case_base_qids: set[str] = set()
    bank_path = output_dir / "bank.jsonl"
    if config.iterations.stop_on_hard_case:
        for item in load_bank(bank_path):
            if item.get("v8_category") == "HARD_CASE":
                hard_case_base_qids.add(item.get("base_qid", ""))
        if hard_case_base_qids:
            logger.info(
                f"[V8] stop_on_hard_case: {len(hard_case_base_qids)} base_qids already have HARD_CASE"
            )

    # ─── 迭代主循环 ──────────────────────────────────────────────────────────
    start_iter = 1
    if args.iter:
        start_iter = args.iter

    for iter_num in range(start_iter, config.iterations.max_iters + 1):
        iter_dir = output_dir / f"iter{iter_num}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"\n{'='*60}")
        logger.info(f"[V8] === ITER {iter_num} / {config.iterations.max_iters} ===")
        logger.info(f"{'='*60}")

        # 检查是否还有未产出 HARD_CASE 的基础题
        remaining = [it for it in base_items if it.qid not in hard_case_base_qids]
        if not remaining and config.iterations.stop_on_hard_case:
            logger.info(f"[V8] All base items have HARD_CASE. Stopping at iter {iter_num}.")
            break

        # ─── Step 2: Slot 规划 ──────────────────────────────────────────────
        slots_path = iter_dir / "step2_slots.jsonl"
        if slots_path.exists() and args.resume:
            logger.info(f"[Step 2] Loading existing slots from {slots_path}")
            from engine.slot_planner import AttackSlot as _AS
            slots = []
            with open(slots_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line.strip())
                        slots.append(_AS(
                            slot_id=d["slot_id"],
                            base_qid=d["base_qid"],
                            bloom_level=d["bloom_level"],
                            attack_codes=d["attack_codes"],
                            iter_num=d["iter_num"],
                            prev_lessons=d.get("prev_lessons", []),
                            status=d.get("status", "pending"),
                        ))
                    except Exception:
                        pass
        else:
            if config.iterations.attacks_select_mode == "semantic":
                slots = await plan_attack_slots_semantic(
                    base_items=remaining if config.iterations.stop_on_hard_case else base_items,
                    attack_pool=attack_pool,
                    iter_num=iter_num,
                    llm=llm,
                    skip_qids=hard_case_base_qids if config.iterations.stop_on_hard_case else None,
                )
            else:
                slots = plan_attack_slots(
                    base_items=remaining if config.iterations.stop_on_hard_case else base_items,
                    attack_pool=attack_pool,
                    iter_num=iter_num,
                    attacks_per_item=config.iterations.attacks_per_item,
                    skip_qids=hard_case_base_qids if config.iterations.stop_on_hard_case else None,
                )
            save_slots(slots, slots_path)
        logger.info(f"[Step 2] {len(slots)} slots planned")

        if not slots:
            logger.info("[V8] No slots to process. Stopping.")
            break

        # ─── Step 3: 生成强化题目 ─────────────────────────────────────────────
        hardened_list = await run_generator(
            slots=slots,
            base_by_qid=base_by_qid,
            llm=llm,
            iter_num=iter_num,
            output_path=iter_dir / "step3_generated.jsonl",
        )
        if not hardened_list:
            logger.warning(f"[Step 3] No questions generated in iter {iter_num}")
            continue

        # ─── Step 4: 答题模型作答（仅开卷） ──────────────────────────────────
        answer_results = await run_answerer(
            hardened_list=hardened_list,
            llm=llm,
            output_path=iter_dir / "step4_answers.jsonl",
        )
        ensure_answer_results_complete(hardened_list, answer_results, iter_num)

        # ─── Step 5: Judge 评估 ───────────────────────────────────────────────
        judge_results = await run_judge(
            hardened_list=hardened_list,
            answer_results=answer_results,
            base_by_qid=base_by_qid,
            llm=llm,
            output_path=iter_dir / "step5_judge_results.jsonl",
        )
        ensure_judge_results_complete(hardened_list, judge_results, iter_num)

        # ─── Step 6: 进化经验 + 攻击池更新 ────────────────────────────────────
        lessons_path = iter_dir / "step6_lessons.jsonl"
        if args.resume and count_jsonl_rows(lessons_path) >= len(judge_results):
            logger.info(f"[Evolver] Resume: lessons already complete at {lessons_path}")
        else:
            await run_evolver(
                hardened_list=hardened_list,
                judge_results=judge_results,
                attack_pool=attack_pool,
                llm=llm,
                output_path=lessons_path,
                pool_path=pool_path,
                emerged_path=output_dir / "emerged_attack_patterns.json",
                failure_path=output_dir / "failure_analyses.jsonl",
            )

        # ─── 写入 bank + 迭代摘要 ─────────────────────────────────────────────
        n_added = append_to_bank(hardened_list, judge_results, bank_path)
        save_iter_summary(iter_num, judge_results, iter_dir / "iter_summary.json")

        # 更新已产出 HARD_CASE 的 base_qid 集合
        for jr in judge_results:
            if jr.v8_category == "HARD_CASE":
                hard_case_base_qids.add(jr.base_qid)

        logger.info(
            f"[V8] Iter {iter_num} complete: {n_added} entries → bank.jsonl; "
            f"hard_case_total={len(hard_case_base_qids)}"
        )

    # ─── 生成最终报告 ─────────────────────────────────────────────────────────
    generate_final_report(output_dir, config.iterations.max_iters)

    await llm.close()
    logger.info("[V8] Experiment complete.")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CBP Bench v8 — Attack Hardening Experiment")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--iter", type=int, default=None, help="Start from this iteration (1-based)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args))
