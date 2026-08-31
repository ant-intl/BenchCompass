"""
engine/prompt_builder_v8.py — V8 Prompt 构建器

负责从 Jinja2 模板构建各阶段的 LLM 消息列表：
- build_gen_prompt: 攻击生成 prompt（Step 3）
- build_answer_prompt: 答题 prompt（Step 4）
- build_judge_prompt: Judge 评估 prompt（Step 5）
- build_evolver_prompt: 进化经验总结 prompt（Step 6）
"""
from __future__ import annotations

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .attack_patterns import ATTACK_PATTERNS, describe_attack
from .models_v8 import AttackSlot, BaseQuestion, HardenedQuestion, AnswerResult, JudgeResult, AttackPoolEntry

_TEMPLATE_DIR = Path(__file__).parent.parent / "config" / "prompts"

_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    undefined=StrictUndefined,
    autoescape=False,
)
_jinja_env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)

_BLOOM_TO_GEN_TEMPLATE = {
    "L2": "gen_attack_L2.jinja2",
    "L3": "gen_attack_L3.jinja2",
    "L4": "gen_attack_L4.jinja2",
    "L5": "gen_attack_L5.jinja2",
}

_GEN_SYSTEM = (
    "你是一名专业的金融领域 AI 评测数据集构建专家，精通支付、反洗钱、贸易融资等专业知识。"
    "你的任务是基于提供的知识材料和攻击模式，生成更具挑战性的题目。"
    "输出必须是合法的 JSON 对象，不包含 markdown 代码块标记。"
)

_ANSWER_SYSTEM = "你是金融专业考试答题者，请仗居提供的知识材料进行作答。"

_JUDGE_SYSTEM = "你是严格的金融专业考试评卷专家，请客观评估题目质量和作答情况。"

_EVOLVER_SYSTEM = "你是专业的大模型评测设计专家，擅长分析攻击模式效果并提炼可操作的出题经验，能够从有效攻击中发现新的攻击模式。输出必须为合法 JSON。"

_SELECTOR_SYSTEM = "你是专业的金融评测攻击策略分析专家，擅长分析知识点内容选择最可能构造出有效攻击题目的攻击模式组合。输出必须为合法 JSON。"


def build_gen_prompt(
    slot: AttackSlot,
    base_question: BaseQuestion,
) -> list[dict]:
    """构建攻击生成 prompt（Step 3）"""
    bloom_level = slot.bloom_level
    template_name = _BLOOM_TO_GEN_TEMPLATE.get(bloom_level)
    if not template_name:
        raise ValueError(f"Unsupported bloom_level for generation: {bloom_level!r}")

    template = _jinja_env.get_template(template_name)

    # 构建攻击描述
    attack_descriptions = []
    for code in slot.attack_codes:
        attack_descriptions.append(describe_attack(code))

    bloom_standard = {
        "L2": "Understand（理解）",
        "L3": "Apply（应用）",
        "L4": "Analyze（分析）",
        "L5": "Evaluate（评估）",
    }.get(bloom_level, bloom_level)

    user_content = template.render(
        bloom_level=bloom_level,
        bloom_standard=bloom_standard,
        context=base_question.context,
        base_body=base_question.body,
        base_answer=base_question.reference_answer or base_question.answer,
        base_rubrics=base_question.rubrics,
        base_source_quotes=base_question.source_quotes,
        attack_codes=slot.attack_codes,
        attack_descriptions=attack_descriptions,
        prev_lessons=slot.prev_lessons,
        slot_id=slot.slot_id,
    )
    return [
        {"role": "system", "content": _GEN_SYSTEM},
        {"role": "user",   "content": user_content},
    ]


def build_answer_prompt(
    hardened: HardenedQuestion,
    mode: str = "closed",
) -> list[dict]:
    """
    构建答题 prompt（Step 4）。
    mode="closed"：不提供 context，测试模型闭卷能力。
    mode="context"：提供 context，验证题目在有材料时可答。
    """
    template = _jinja_env.get_template("answer_v8.jinja2")
    user_content = template.render(
        body=hardened.body,
        question_type=hardened.question_type,
        context=hardened.context if mode == "context" else "",
        mode=mode,
    )
    return [
        {"role": "system", "content": _ANSWER_SYSTEM},
        {"role": "user",   "content": user_content},
    ]


def build_judge_prompt(
    hardened: HardenedQuestion,
    answer_result: AnswerResult,
    base_question: BaseQuestion,
) -> list[dict]:
    """
    构建 Judge prompt（Step 5）—仅开卷（有材料）评估。
    同时评估：
    1. 题目质量（是否有效、清晰、有材料可答）
    2. 作答情况（答题模型在开卷情况下是否答对）
    """
    template = _jinja_env.get_template("judge_v8.jinja2")
    user_content = template.render(
        bloom_level=hardened.bloom_level,
        bloom_standard=hardened.bloom_standard_level,
        question_type=hardened.question_type,
        body=hardened.body,
        answer=hardened.answer,
        explanation=hardened.explanation,
        rubrics=hardened.rubrics,
        source_quotes=hardened.source_quotes,
        context=hardened.context,
        base_body=base_question.body,
        attack_codes=hardened.attack_codes,
        model_answer=answer_result.model_answer,
    )
    return [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user",   "content": user_content},
    ]


def build_evolver_prompt(
    judge_results: list[JudgeResult],
    hardened_questions: list[HardenedQuestion],
    context_id: str,
    bloom_level: str,
    prev_lessons: list[str],
) -> list[dict]:
    """
    构建进化经验总结 prompt（Step 6）。
    输出结构化 JSON：
    {
      "lesson": "经验文本",
      "emerged_pattern": null | {name, name_zh, mechanism, construction, bloom_levels, confidence},
      "failure_analyses": [{qid, failure_reason, attack_defect, improvement}, ...]
    }
    """
    template = _jinja_env.get_template("evolver_v8.jinja2")

    hard_cases = [jr for jr in judge_results if jr.v8_category == "HARD_CASE"]
    failures = [jr for jr in judge_results if jr.v8_category in ("TOO_EASY", "BAD_QUESTION")]

    # 汇总本轮结果
    items_summary = []
    for jr in judge_results:
        hq = next((h for h in hardened_questions if h.qid == jr.qid), None)
        items_summary.append({
            "qid": jr.qid,
            "attack_codes": jr.attack_codes,
            "body_preview": (hq.body[:150] + "...") if hq and len(hq.body) > 150 else (hq.body if hq else ""),
            "question_valid": jr.question_valid,
            "question_reason": jr.question_reason,
            "context_correct": jr.context_correct,
            "context_reason": jr.context_reason,
            "attack_effective": jr.attack_effective,
            "v8_category": jr.v8_category,
        })

    user_content = template.render(
        bloom_level=bloom_level,
        context_id=context_id,
        items=items_summary,
        prev_lessons=prev_lessons,
        has_hard_cases=len(hard_cases) > 0,
        n_hard=len(hard_cases),
        n_fail=len(failures),
    )
    return [
        {"role": "system", "content": _EVOLVER_SYSTEM},
        {"role": "user",   "content": user_content},
    ]


def build_selector_prompt(
    base: BaseQuestion,
    available_attacks: list[str],
    pool_stats: dict[str, AttackPoolEntry],
    prev_lessons: list[str],
) -> list[dict]:
    """
    构建语义攻击选择 prompt（attacks_select_mode=semantic）。
    """
    template = _jinja_env.get_template("selector_v8.jinja2")

    # 构建攻击模式描述列表
    attack_descs = {code: describe_attack(code) for code in available_attacks}

    # 和简化的命中率统计
    stats_summary = {
        code: {
            "attempts": e.attempts,
            "hits": e.hits,
            "rate": round(e.rate, 3),
        }
        for code, e in pool_stats.items()
        if code in available_attacks
    }

    user_content = template.render(
        bloom_level=base.bloom_level,
        context=base.context,
        base_body=base.body,
        base_answer=base.reference_answer or base.answer,
        available_attacks=available_attacks,
        attack_descs=attack_descs,
        pool_stats=stats_summary,
        prev_lessons=prev_lessons[-3:],
    )
    return [
        {"role": "system", "content": _SELECTOR_SYSTEM},
        {"role": "user",   "content": user_content},
    ]
