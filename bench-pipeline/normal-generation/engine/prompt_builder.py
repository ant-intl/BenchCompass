"""
engine/prompt_builder.py — 根据 Slot + KnowledgeChunk 构建生成 Prompt 消息列表
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .models import Slot, KnowledgeChunk


_TEMPLATE_DIR = Path(__file__).parent.parent / "config" / "prompts"

_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    undefined=StrictUndefined,
    autoescape=False,
)

# Jinja2 自定义过滤器：tojson（列表 → JSON 字符串）
import json as _json
_jinja_env.filters["tojson"] = lambda v: _json.dumps(v, ensure_ascii=False)

_LEVEL_TO_TEMPLATE = {
    "L0": "gen_L0.jinja2",
    "L1": "gen_L1.jinja2",
    "L2B": "gen_L2.jinja2",
    "L3": "gen_L3.jinja2",
    "L4": "gen_L4.jinja2",
}

_BLOOM_LEVEL_TO_TEMPLATE = {
    "L1": "gen_bloom_L1_remember.jinja2",
    "L2": "gen_bloom_L2_understand.jinja2",
    "L3": "gen_bloom_L3_apply.jinja2",
    "L4": "gen_bloom_L4_analyze.jinja2",
    "L5": "gen_bloom_L5_evaluate.jinja2",
}

# ─── 公共系统提示 ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "你是一名专业的金融领域 AI 评测数据集构建专家，精通支付、反洗钱、贸易融资等专业知识。"
    "你的任务是基于提供的知识材料，严格按照格式要求输出题目 JSON。"
    "输出必须是合法的 JSON 对象，不包含 markdown 代码块标记。"
)


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _format_question_blueprint(blueprint: dict[str, Any]) -> str:
    """Render a slot-level blueprint into a compact, auditable generator constraint."""
    if not blueprint:
        return ""
    lines = [
        "## 出题蓝图",
        "请严格围绕以下 blueprint 构题，不要自行更换考点；如果 blueprint 与材料不一致，以材料逐字证据为准。",
    ]
    field_labels = [
        ("bloom_level", "目标 Bloom 层级"),
        ("difficulty_mechanism", "干净难度机制"),
        ("difficulty_mechanism_description", "难度机制说明"),
        ("required_evidence_count", "最少必要证据数"),
        ("question_family", "题目类型"),
        ("domain_skill_target", "诊断能力"),
        ("business_scenario", "业务场景类型"),
        ("target", "具体考点"),
        ("scenario_brief", "场景 brief"),
        ("diagnostic_value", "诊断价值"),
        ("why", "选择原因"),
    ]
    for key, label in field_labels:
        value = str(blueprint.get(key, "")).strip()
        if value:
            lines.append(f"- {label}：{value}")
    for key, label in [
        ("scenario_knobs", "场景要素"),
        ("evidence_roles", "证据角色"),
        ("required_quotes", "必须覆盖的原文证据"),
        ("difficulty_requirements", "难度约束"),
        ("avoid", "必须避免"),
    ]:
        values = _as_list(blueprint.get(key))
        if values:
            lines.append(f"- {label}：" + "；".join(values))
    pack = blueprint.get("evidence_pack") if isinstance(blueprint.get("evidence_pack"), dict) else {}
    pack_items = pack.get("context_chunks") if isinstance(pack.get("context_chunks"), list) else []
    if pack_items:
        lines.append("- Evidence Pack：")
        for item in pack_items[:4]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip()
            section = str(item.get("section_path") or "").strip()
            relations = _as_list(item.get("relations"))
            relation_text = f"；关系：{'; '.join(relations[:4])}" if relations else ""
            lines.append(f"  - {role}：{section}{relation_text}")

    frame = blueprint.get("scenario_frame") if isinstance(blueprint.get("scenario_frame"), dict) else {}
    if frame:
        lines.extend([
            "",
            "## 场景框架",
            "必须把这个框架转化为自然题干，但不要在题干中暴露“场景框架/blueprint/Evidence Pack”等构造痕迹；标准答案仍必须只由 source_quotes 支撑。",
        ])
        for key, label in [
            ("data_category_label", "论文数据分类"),
            ("scenario_id", "场景ID"),
            ("business_scenario", "业务场景类型"),
            ("actor_role", "业务角色"),
            ("business_task", "真实任务"),
            ("decision_form", "决策形态"),
            ("good_question_shape", "好题形态"),
        ]:
            value = str(frame.get(key, "")).strip()
            if value:
                lines.append(f"- {label}：{value}")
        for key, label in [
            ("required_knobs", "必须实例化的场景变量"),
            ("domain_objects", "领域对象"),
            ("evidence_hooks", "证据组合要求"),
            ("depth_checks", "专业深度检查"),
            ("anti_patterns", "必须避免的套壳模式"),
        ]:
            values = _as_list(frame.get(key))
            if values:
                lines.append(f"- {label}：" + "；".join(values))
    return "\n".join(lines)


def build_gen_prompt(
    slot: Slot,
    chunk: KnowledgeChunk,
    iter_lessons: Optional[list[str]] = None,
) -> list[dict]:
    """
    构建发送给 LLM generator 角色的 messages 列表。

    Returns:
        list[dict]: [{"role": "system", ...}, {"role": "user", ...}]
    """
    level = slot.level
    bloom_level = getattr(slot, "bloom_level", "") or ""
    if bloom_level and not getattr(slot, "attack_enabled", True):
        template_name = _BLOOM_LEVEL_TO_TEMPLATE.get(bloom_level)
    else:
        template_name = _LEVEL_TO_TEMPLATE.get(level)
    if template_name is None:
        supported = list(_LEVEL_TO_TEMPLATE) + [f"bloom:{k}" for k in _BLOOM_LEVEL_TO_TEMPLATE]
        raise ValueError(f"Unsupported level: {level!r}. Expected one of {supported}")

    template = _jinja_env.get_template(template_name)

    context_vars: dict = {
        "question_type": slot.question_type,
        "content": chunk.content,
        "section_path": chunk.section_path,
        "iter_lessons": iter_lessons or [],
        "attack_patterns": slot.attack_patterns,
        "recipe": slot.attack_recipe,
        "last_fail_reason": slot.last_fail_reason or "",
        "l3_subtype": "",   # 仅 L3 使用，由 slot 扩展字段注入（如有）
        "chunk_id": chunk.chunk_id,
        "bloom_level": bloom_level,
        "bloom_standard_level": getattr(slot, "bloom_standard_level", "") or "",
        "subtype": getattr(slot, "subtype", "") or "",
        "question_blueprint": getattr(slot, "blueprint", {}) or {},
    }

    # L3：注入 l3_subtype（从 chunk 元数据中取，若无则置空）
    if level == "L3":
        context_vars["l3_subtype"] = getattr(chunk, "l3_subtype", "") or "条件冲突"

    user_content = template.render(**context_vars)
    blueprint_block = _format_question_blueprint(context_vars["question_blueprint"])
    if blueprint_block:
        marker = "## 知识材料"
        if marker in user_content:
            user_content = user_content.replace(marker, f"{blueprint_block}\n\n{marker}", 1)
        else:
            user_content = f"{blueprint_block}\n\n{user_content}"

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
