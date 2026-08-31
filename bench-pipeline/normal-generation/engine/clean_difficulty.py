"""
Clean Bloom difficulty controls.

These helpers keep difficulty in the normal business-task space: evidence
binding, exception boundaries, role splits, process order, thresholds, and
business decisions. They deliberately do not introduce attacks or noisy context.
"""
from __future__ import annotations

import random
from typing import Any


CLEAN_DIFFICULTY_MECHANISMS: dict[str, str] = {
    "multi_evidence_binding": "必须同时使用多条材料证据，不能只摘取单句规则。",
    "exception_boundary": "必须判断主规则、例外条件或适用边界是否触发。",
    "role_responsibility_split": "必须区分不同主体的责任、权限或处理义务。",
    "process_order": "必须按流程顺序、状态转换或时间窗口判断。",
    "threshold_decision": "必须应用材料中的额度、时间、比例、字段或条件阈值。",
    "business_action_decision": "必须落到真实业务处理决定，而不是复述规则。",
}


LEVEL_MECHANISM_POOL: dict[str, list[str]] = {
    "L2": ["exception_boundary", "process_order"],
    "L3": ["threshold_decision", "process_order", "business_action_decision", "exception_boundary"],
    "L4": ["multi_evidence_binding", "exception_boundary", "role_responsibility_split", "process_order"],
    "L5": ["exception_boundary", "multi_evidence_binding", "role_responsibility_split"],
}


def choose_clean_difficulty_mechanism(
    level: str,
    rng: random.Random,
    blueprint: dict[str, Any] | None = None,
) -> str:
    """Choose one clean difficulty mechanism for a Bloom L2-L5 slot."""
    if blueprint:
        raw = blueprint.get("difficulty_mechanism")
        if isinstance(raw, str) and raw in CLEAN_DIFFICULTY_MECHANISMS:
            return raw
        if isinstance(raw, list):
            for item in raw:
                if str(item) in CLEAN_DIFFICULTY_MECHANISMS:
                    return str(item)

    pool = LEVEL_MECHANISM_POOL.get(level, ["business_action_decision"])
    return rng.choice(pool)


def mechanism_requirements(mechanism: str, level: str) -> list[str]:
    """Return prompt-facing constraints for a clean difficulty mechanism."""
    common = [
        "题干只能给业务事实、主体、状态、金额/时间/渠道等条件；不要泄露 source_quote 的规则原句。",
        "标准答案和 rubrics 只能要求题干明确问到、且 source_quotes 支撑的必要判断点。",
        "若材料只用“如/例如/such as”等例示范围，不得反推出未列明项目一定不适用；应改成条件分析或选择材料明确定义的边界。",
        "若材料只支持合规义务或风险原则，不得扩展成拒绝、冻结、拦截、处罚等具体动作，除非 source_quote 明示该动作或触发条件。",
        "若材料只写 minimise/control/manage/monitor risk 或“风险管理/风险控制”，不得扩展成用户资金不能立即可用、必须延迟入账、拒绝交易等动作结论。",
    ]
    specific = {
        "multi_evidence_binding": [
            "至少使用两条实质 source_quotes，答案必须解释证据之间的关系。",
            "rubrics 至少包含两个独立必要判断点和一个关系/结论判断点。",
        ],
        "exception_boundary": [
            "题干必须给出可能触发或不触发例外的事实条件。",
            "答案必须先说明一般规则，再说明例外/边界是否适用。",
        ],
        "role_responsibility_split": [
            "题干必须包含至少两个业务主体或角色。",
            "答案必须区分各主体责任、权限、义务或处理边界。",
        ],
        "process_order": [
            "题干必须包含流程状态、时间点、先后步骤或处理阶段。",
            "答案必须说明顺序或状态如何影响最终处理。",
        ],
        "threshold_decision": [
            "题干必须包含可判断的金额、时间、比例、字段状态或限额触发条件。",
            "答案必须应用材料阈值或条件，而不是凭行业常识估计。",
        ],
        "business_action_decision": [
            "题干必须是业务人员会处理的具体任务。",
            "答案必须给出下一步处理、可执行性、补件/复核/限制或责任判断。",
        ],
    }.get(mechanism, [])

    if level == "L2":
        return common + [
            "L2 只做边界解释或误解纠偏，不要变成完整操作裁决题。",
        ] + specific
    if level == "L5":
        return common + [
            "L5 必须有材料内明确的优先、例外、版本效力或冲突裁断依据。",
        ] + specific
    return common + specific


def required_evidence_count(level: str, mechanism: str) -> int:
    if level in {"L4", "L5"} or mechanism == "multi_evidence_binding":
        return 2
    if mechanism in {"exception_boundary", "role_responsibility_split", "process_order"} and level in {"L3"}:
        return 2
    return 1


def attach_clean_difficulty(
    blueprint: dict[str, Any] | None,
    level: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Return a blueprint with clean difficulty fields populated."""
    if level == "L1":
        return dict(blueprint or {})

    enriched = dict(blueprint or {})
    mechanism = choose_clean_difficulty_mechanism(level, rng, enriched)
    enriched["difficulty_mechanism"] = mechanism
    enriched["difficulty_mechanism_description"] = CLEAN_DIFFICULTY_MECHANISMS[mechanism]
    enriched["difficulty_requirements"] = mechanism_requirements(mechanism, level)
    enriched["required_evidence_count"] = required_evidence_count(level, mechanism)
    return enriched
