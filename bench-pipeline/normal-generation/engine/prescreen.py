"""
engine/prescreen.py — Step 1: Context Profiling + Pre-screen
对每个 KnowledgeChunk 调用 LLM 评分，输出 context_profiles.json + HTML dashboard
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from jinja2 import Environment, FileSystemLoader

from .config_loader import ExperimentConfig
from .llm_client import LLMClient
from .models import KnowledgeChunk, LLMUsage

logger = logging.getLogger(__name__)

_BLOOM_FLAG_KEYS = (
    "detectable_facts",
    "has_explanation",
    "has_conditional_rule",
    "has_multiple_rules",
    "has_conflict_or_exception",
)

_BLOOM_LEVEL_TO_INT = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5}
_DOMAIN_ROLE_VALUES = {
    "definition",
    "eligibility",
    "obligation",
    "process_step",
    "settlement_flow",
    "exception_or_priority",
    "field_spec",
    "risk_control",
    "governance",
    "operational_metric",
    "background",
    "document_metadata",
}
_BUSINESS_SCENARIO_VALUES = {
    "settlement_operations",
    "participant_onboarding",
    "liquidity_management",
    "message_migration",
    "compliance_review",
    "customer_dispute",
    "product_design",
    "reconciliation",
    "treasury_operations",
    "policy_interpretation",
}
_DOMAIN_SKILL_VALUES = {
    "definition_recall",
    "rule_interpretation",
    "rule_application",
    "responsibility_boundary",
    "eligibility_judgment",
    "exception_priority",
    "multi_evidence_synthesis",
    "format_field_mapping",
    "operational_flow_reasoning",
    "risk_control_assessment",
    "cross_system_comparison",
}
_EVIDENCE_COMPLEXITY_VALUES = {
    "single_fact",
    "single_rule",
    "multi_rule_same_section",
    "multi_section",
    "cross_document",
}

_WEAK_SOURCE_RE = re.compile(
    r"learning outcomes?|学习成果|指示性内容|indicative content|syllabus|"
    r"\bUNIT\s+\d+\b|\bLO\d+\b|general information only|general information notice|"
    r"amendment summary|免责声明|目录|table of contents|foreword|foolish assumptions|"
    r"reader assumptions|learning licence|discussion forum|technical tutor|student support|"
    r"study guide|topics and readings|reading\s+\d+\s+presents|technical annex|examplebank",
    re.IGNORECASE,
)
_OBJECTIVE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?"
    r"(?:explain|describe|calculate|compute|construct|apply|interpret|define|identify|"
    r"compare|distinguish|list|understand|estimate|evaluate|assess|demonstrate|discuss|formulate)\b",
    re.IGNORECASE | re.MULTILINE,
)
_SOFT_ESTIMATE_RE = re.compile(
    r"\b(?:estimate[sd]?|estimated|approximately|approx\.?|about|around|some|roughly|"
    r"most|many|likely|may|might|could|tends?\s+to|expected\s+to)\b|"
    r"估计|约(?!定|束|款)|大约|大致|大概|一些|多数|大多数|可能|通常|倾向",
    re.IGNORECASE,
)
_OPERATIONAL_RULE_RE = re.compile(
    r"\b(?:shall|must|required|requires?|need(?:s)?\s+to|only\s+if|subject\s+to|"
    r"may\s+not|cannot|is\s+deemed|valid\s+only|eligible|cut-?off|limit|threshold|"
    r"within\s+\d+\s+(?:day|days|hour|hours))\b|"
    r"规定|必须|应当|不得|须|需要|要求|条件|适用|不适用|仅当|除非|限额|阈值|截止|生效|字段|责任",
    re.IGNORECASE,
)
_PRECEDENCE_RE = re.compile(
    r"\b(?:notwithstanding|prevails?|overrides?|takes precedence|give priority to|"
    r"in case of conflict|where there is a conflict)\b|"
    r"(?:抵触|冲突|不一致)[^。；\n]{0,100}以[^。；\n]{0,60}为准|"
    r"以[^。；\n]{1,80}为准|尽管[^。；\n]{0,100}另有[^。；\n]{0,30}规定|优先",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")


# ─── 核心逻辑 ─────────────────────────────────────────────────────────────────

async def prescreen_chunk(
    chunk: KnowledgeChunk,
    config: ExperimentConfig,
    llm: LLMClient,
    prompt_env: Environment,
) -> tuple[KnowledgeChunk, Optional[LLMUsage]]:
    """对单个 chunk 进行预筛，更新 chunk 字段，返回 (chunk, usage)"""
    template = prompt_env.get_template("prescreen.jinja2")
    prompt = template.render(
        content=chunk.content[:2000],   # 截取前 2000 字，避免 token 超限
        word_count=chunk.word_count,
        section_path=chunk.section_path,
        source_metadata=chunk.metadata or {},
    )
    messages = [{"role": "user", "content": prompt}]

    try:
        content, usage = await llm.chat("analyst", messages, temperature=0.1)
    except Exception as e:
        logger.warning(f"Prescreen LLM error for {chunk.chunk_id}: {e}")
        chunk.prescreen_status = "reject"
        chunk.prescreen_reason = f"LLM error: {e}"
        return chunk, None

    # 解析 JSON
    try:
        # 提取 ```json ... ``` 块或直接解析
        m = re.search(r"```(?:json)?\s*([\s\S]+?)```", content)
        raw_json = m.group(1).strip() if m else content.strip()
        result = json.loads(raw_json)
    except json.JSONDecodeError:
        # Fallback：JSON 被截断时，用正则逐字段提取已有值
        result = _extract_partial_json(content)
        if result is None:
            logger.warning(f"Prescreen JSON parse failed for {chunk.chunk_id}: {repr(content[:300])}")
            chunk.prescreen_status = "reject"
            chunk.prescreen_reason = "JSON parse error"
            return chunk, None
        logger.debug(f"Prescreen JSON truncated for {chunk.chunk_id}, recovered via regex")

    answerability = float(result.get("answerability", 0.0))
    richness = float(result.get("richness", 0.0))
    chunk.prior_score = round((answerability + richness) / 2, 3)
    chunk.l3_capable = bool(result.get("l3_capable", False))
    max_bloom_level = result.get("max_bloom_level")
    try:
        chunk.max_bloom_level = max(1, min(5, int(max_bloom_level))) if max_bloom_level is not None else None
    except (TypeError, ValueError):
        chunk.max_bloom_level = None
    bloom_flags = result.get("bloom_flags", {})
    chunk.bloom_flags = {k: bool(v) for k, v in bloom_flags.items()} if isinstance(bloom_flags, dict) else {}
    chunk.question_blueprints = _normalise_question_blueprints(
        result.get("question_blueprints", []),
        chunk,
        chunk.max_bloom_level,
    )
    chunk.metadata["semantic_profile"] = _normalise_semantic_profile(
        result.get("semantic_profile", {}),
        chunk,
    )
    chunk.prescreen_status = "accept" if result.get("decision", "REJECT").upper() == "ACCEPT" else "reject"
    chunk.prescreen_reason = result.get("reason", "")
    _apply_deterministic_prescreen_guards(chunk)

    return chunk, usage


async def run_prescreen(
    chunks: list[KnowledgeChunk],
    config: ExperimentConfig,
    llm: LLMClient,
) -> tuple[list[KnowledgeChunk], list[KnowledgeChunk]]:
    """
    并发预筛所有 chunk，写入 context_profiles.json 和 HTML dashboard。
    返回 (accepted_chunks, all_chunks)
    """
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载 prompt 模板，并把 prompt hash 写入缓存。这样修改筛选标准后，
    # 旧的 context_profiles.json 不会被误当成新标准下的结果继续复用。
    prompts_dir = config.base_dir / "prompts"
    prompt_path = prompts_dir / "prescreen.jinja2"
    prescreen_prompt_hash = hashlib.sha256(prompt_path.read_bytes()).hexdigest()[:16]
    env = Environment(loader=FileSystemLoader(str(prompts_dir)))

    # 检查已有结果（resume）
    profiles_file = output_dir / "context_profiles.json"
    cached: dict[str, dict] = {}
    stale_cached = 0
    if profiles_file.exists():
        with open(profiles_file, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    if d.get("prescreen_prompt_hash") == prescreen_prompt_hash:
                        cached[d["chunk_id"]] = d
                    else:
                        stale_cached += 1
                except Exception:
                    pass
        logger.info(f"[prescreen] Resume: {len(cached)} cached profiles found")
        if stale_cached:
            logger.info(
                f"[prescreen] Ignoring {stale_cached} stale cached profiles "
                f"(prompt hash changed or missing)"
            )

    # Pre-profiled JSON chunk handoff: when a source already carries accepted
    # prescreen metadata from a previous run, reuse it instead of spending LLM
    # calls again. This is used by level-targeted supplement runs.
    injected_profiles: list[dict[str, Any]] = []
    for chunk in chunks:
        if chunk.chunk_id in cached:
            continue
        if chunk.prescreen_status not in {"accept", "reject"}:
            continue
        if not (
            chunk.prior_score
            or chunk.max_bloom_level is not None
            or chunk.bloom_flags
            or chunk.question_blueprints
            or (chunk.metadata or {}).get("semantic_profile")
        ):
            continue
        record = {
            "chunk_id": chunk.chunk_id,
            "source_id": chunk.source_id,
            "section_path": chunk.section_path,
            "word_count": chunk.word_count,
            "prior_score": chunk.prior_score,
            "l3_capable": chunk.l3_capable,
            "max_bloom_level": chunk.max_bloom_level,
            "bloom_flags": chunk.bloom_flags,
            "question_blueprints": chunk.question_blueprints,
            "semantic_profile": (chunk.metadata or {}).get("semantic_profile", {}),
            "prescreen_status": chunk.prescreen_status,
            "prescreen_reason": chunk.prescreen_reason,
            "prescreen_prompt_hash": prescreen_prompt_hash,
            "domain": chunk.domain,
        }
        cached[chunk.chunk_id] = record
        injected_profiles.append(record)
    if injected_profiles:
        with open(profiles_file, "a", encoding="utf-8") as f:
            for record in injected_profiles:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(
            "[prescreen] Reused %d pre-profiled chunk records from input source",
            len(injected_profiles),
        )

    # 找出未筛选的 chunk
    pending = [c for c in chunks if c.chunk_id not in cached]
    logger.info(f"[prescreen] {len(chunks)} chunks total, {len(pending)} need screening")

    # 加载已筛选的缓存结果回 chunk 对象
    chunk_map = {c.chunk_id: c for c in chunks}
    for cid, cached_data in cached.items():
        if cid in chunk_map:
            c = chunk_map[cid]
            c.prior_score = cached_data.get("prior_score", 0.0)
            c.l3_capable = cached_data.get("l3_capable", False)
            c.max_bloom_level = cached_data.get("max_bloom_level")
            c.bloom_flags = cached_data.get("bloom_flags", {}) or {}
            c.question_blueprints = cached_data.get("question_blueprints", []) or []
            if cached_data.get("semantic_profile"):
                c.metadata["semantic_profile"] = cached_data.get("semantic_profile")
            c.prescreen_status = cached_data.get("prescreen_status", "reject")
            c.prescreen_reason = cached_data.get("prescreen_reason", "")

    # 并发执行
    tasks = [prescreen_chunk(chunk, config, llm, env) for chunk in pending]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # 写入 profiles（append）
    with open(profiles_file, "a", encoding="utf-8") as f:
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Prescreen task error: {result}")
                continue
            chunk, usage = result
            f.write(json.dumps({
                "chunk_id": chunk.chunk_id,
                "source_id": chunk.source_id,
                "section_path": chunk.section_path,
                "word_count": chunk.word_count,
                "prior_score": chunk.prior_score,
                "l3_capable": chunk.l3_capable,
                "max_bloom_level": chunk.max_bloom_level,
                "bloom_flags": chunk.bloom_flags,
                "question_blueprints": chunk.question_blueprints,
                "semantic_profile": (chunk.metadata or {}).get("semantic_profile", {}),
                "prescreen_status": chunk.prescreen_status,
                "prescreen_reason": chunk.prescreen_reason,
                "prescreen_prompt_hash": prescreen_prompt_hash,
                "domain": chunk.domain,
            }, ensure_ascii=False) + "\n")

    accepted = [c for c in chunks if c.prescreen_status == "accept"]
    rejected = [c for c in chunks if c.prescreen_status == "reject"]
    logger.info(f"[prescreen] Accept: {len(accepted)}, Reject: {len(rejected)}")

    # context_quality_dashboard.html 已废弃，由 gen_final_report 统一输出
    # _render_context_dashboard(chunks, output_dir)

    return accepted, chunks


# ─── HTML Dashboard ───────────────────────────────────────────────────────────

def _normalise_text(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip().lower()


def _quote_supported_by_content(quote: str, content: str) -> bool:
    quote_norm = _normalise_text(quote)
    if not quote_norm:
        return False
    return quote_norm in _normalise_text(content)


def _normalise_bloom_level(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if text in _BLOOM_LEVEL_TO_INT:
        return text
    if text in {"1", "2", "3", "4", "5"}:
        return f"L{text}"
    return None


def _list_of_short_strings(raw: Any, max_items: int = 6, max_len: int = 320) -> list[str]:
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, list):
        values = raw
    else:
        values = []
    cleaned: list[str] = []
    for value in values:
        text = str(value).strip()
        if text:
            cleaned.append(text[:max_len])
        if len(cleaned) >= max_items:
            break
    return cleaned


def _normalise_question_blueprints(
    raw: Any,
    chunk: KnowledgeChunk,
    max_bloom_level: Optional[int],
) -> list[dict[str, Any]]:
    """Return bounded, evidence-grounded blueprint records from prescreen output."""
    if not isinstance(raw, list):
        return []

    try:
        max_level = max(1, min(5, int(max_bloom_level))) if max_bloom_level else 5
    except (TypeError, ValueError):
        max_level = 5
    blueprints: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        level = _normalise_bloom_level(item.get("bloom_level") or item.get("level"))
        if not level or _BLOOM_LEVEL_TO_INT[level] > max_level:
            continue

        target = str(item.get("target") or item.get("target_rule") or item.get("focus") or "").strip()
        family = str(item.get("question_family") or item.get("family") or "").strip()
        required_quotes = _list_of_short_strings(
            item.get("required_quotes") or item.get("source_quotes") or item.get("quotes"),
            max_items=4,
        )
        supported_quotes = [q for q in required_quotes if _quote_supported_by_content(q, chunk.content)]

        # A blueprint without any source-anchored quote is too slippery to bind generation.
        if not target or not supported_quotes:
            continue
        if level in {"L3", "L4", "L5"} and _is_soft_estimate_blueprint(target, supported_quotes):
            continue

        key = (level, _normalise_text(target)[:120])
        if key in seen:
            continue
        seen.add(key)

        blueprint = {
            "bloom_level": level,
            "question_family": family[:80],
            "target": target[:240],
            "domain_skill_target": str(item.get("domain_skill_target") or "").strip()[:120],
            "business_scenario": str(item.get("business_scenario") or "").strip()[:120],
            "scenario_brief": str(item.get("scenario_brief") or "").strip()[:240],
            "diagnostic_value": str(item.get("diagnostic_value") or "").strip()[:240],
            "scenario_knobs": _list_of_short_strings(item.get("scenario_knobs"), max_items=6, max_len=120),
            "evidence_roles": _list_of_short_strings(item.get("evidence_roles"), max_items=6, max_len=160),
            "required_quotes": supported_quotes,
            "avoid": _list_of_short_strings(item.get("avoid") or item.get("anti_patterns"), max_items=6, max_len=160),
            "why": str(item.get("why") or item.get("rationale") or "").strip()[:240],
        }
        blueprints.append({k: v for k, v in blueprint.items() if v not in ("", [], None)})
        if len(blueprints) >= 8:
            break
    return blueprints


def _score(raw: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        return default


def _enum_list(raw: Any, allowed: set[str], max_items: int = 6) -> list[str]:
    values = raw if isinstance(raw, list) else [raw] if isinstance(raw, str) else []
    cleaned: list[str] = []
    for value in values:
        text = str(value).strip()
        if text in allowed and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= max_items:
            break
    return cleaned


def _derive_domain_roles(chunk: KnowledgeChunk) -> list[str]:
    text = "\n".join([chunk.section_path or "", chunk.content or ""]).lower()
    roles: list[str] = []
    if re.search(r"\bmeans\b|has the meaning|定义|是指", text):
        roles.append("definition")
    if re.search(r"eligible|membership|participant|application|criteria|资格|会员|参与者|參與者", text):
        roles.append("eligibility")
    if _OPERATIONAL_RULE_RE.search(text):
        roles.append("obligation")
    if re.search(r"settlement|clearing|fps ledger|chats ledger|结算|清算", text):
        roles.append("settlement_flow")
    if re.search(r"process|procedure|instruction|workflow|步骤|流程|指令", text):
        roles.append("process_step")
    if re.search(r"field|mandatory|optional|conditional|format|message|字段|格式|报文", text):
        roles.append("field_spec")
    if re.search(r"risk|aml|cft|sanction|fraud|compliance|风险|反洗钱|制裁|欺诈|合规", text):
        roles.append("risk_control")
    if re.search(r"governance|oversight|authority|board|监管|治理|监督", text):
        roles.append("governance")
    if _PRECEDENCE_RE.search(text):
        roles.append("exception_or_priority")
    if not roles:
        roles.append("background")
    return roles[:6]


def _derive_business_scenarios(chunk: KnowledgeChunk) -> list[str]:
    text = "\n".join([chunk.section_path or "", chunk.content or ""]).lower()
    scenarios: list[str] = []
    if re.search(r"settlement|clearing|fps ledger|chats ledger|结算|清算", text):
        scenarios.append("settlement_operations")
    if re.search(r"participant|membership|application|enrolment|eligib|参与者|會員|会员|申请", text):
        scenarios.append("participant_onboarding")
    if re.search(r"liquidity|sweeping|balance|repo|流动性|結餘|结余", text):
        scenarios.append("liquidity_management")
    if re.search(r"iso\s*20022|swift|message|schema|field|报文|字段", text):
        scenarios.append("message_migration")
    if re.search(r"aml|cft|sanction|fraud|compliance|risk|反洗钱|制裁|欺诈|合规|风险", text):
        scenarios.append("compliance_review")
    if re.search(r"reconciliation|beneficiary|invoice|对账|對賬|受益人", text):
        scenarios.append("reconciliation")
    if not scenarios:
        scenarios.append("policy_interpretation")
    return scenarios[:5]


def _derive_domain_skills(chunk: KnowledgeChunk) -> list[str]:
    flags = chunk.bloom_flags or {}
    roles = set(_derive_domain_roles(chunk))
    skills: list[str] = []
    if "definition" in roles:
        skills.append("definition_recall")
    if flags.get("has_explanation"):
        skills.append("rule_interpretation")
    if flags.get("has_conditional_rule") or chunk.l3_capable:
        skills.append("rule_application")
    if "eligibility" in roles:
        skills.append("eligibility_judgment")
    if "exception_or_priority" in roles or flags.get("has_conflict_or_exception"):
        skills.append("exception_priority")
    if flags.get("has_multiple_rules"):
        skills.append("multi_evidence_synthesis")
    if "field_spec" in roles:
        skills.append("format_field_mapping")
    if "settlement_flow" in roles or "process_step" in roles:
        skills.append("operational_flow_reasoning")
    if "risk_control" in roles:
        skills.append("risk_control_assessment")
    return skills[:6] or ["rule_interpretation"]


def _derive_evidence_complexity(chunk: KnowledgeChunk) -> str:
    flags = chunk.bloom_flags or {}
    if flags.get("has_conflict_or_exception"):
        return "multi_rule_same_section"
    if flags.get("has_multiple_rules"):
        return "multi_rule_same_section"
    if flags.get("has_conditional_rule"):
        return "single_rule"
    return "single_fact"


def _normalise_semantic_profile(raw: Any, chunk: KnowledgeChunk) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    domain_roles = _enum_list(data.get("domain_roles"), _DOMAIN_ROLE_VALUES) or _derive_domain_roles(chunk)
    business_scenarios = (
        _enum_list(data.get("business_scenarios"), _BUSINESS_SCENARIO_VALUES)
        or _derive_business_scenarios(chunk)
    )
    domain_skills = (
        _enum_list(data.get("domain_skill_targets"), _DOMAIN_SKILL_VALUES)
        or _derive_domain_skills(chunk)
    )
    evidence_complexity = str(data.get("evidence_complexity") or "").strip()
    if evidence_complexity not in _EVIDENCE_COMPLEXITY_VALUES:
        evidence_complexity = _derive_evidence_complexity(chunk)

    default_domain_score = 0.85 if chunk.domain or domain_roles != ["background"] else 0.55
    default_scenario_score = 0.75 if business_scenarios != ["policy_interpretation"] else 0.55
    profile = {
        "domain_roles": domain_roles,
        "business_scenarios": business_scenarios,
        "domain_skill_targets": domain_skills,
        "scenario_realism_score": _score(data.get("scenario_realism_score"), default_scenario_score),
        "domain_dependence_score": _score(data.get("domain_dependence_score"), default_domain_score),
        "evidence_complexity": evidence_complexity,
        "anti_shell_risks": _list_of_short_strings(data.get("anti_shell_risks"), max_items=6, max_len=160),
    }
    return profile


def _is_soft_estimate_blueprint(target: str, quotes: list[str]) -> bool:
    """True when a high-Bloom blueprint is anchored only in descriptive estimates."""
    text = "\n".join([target, *quotes])
    if not _SOFT_ESTIMATE_RE.search(text):
        return False
    return not _OPERATIONAL_RULE_RE.search(text)


def _weak_source_reason(chunk: KnowledgeChunk) -> str:
    text = "\n".join([chunk.section_path or "", chunk.content or ""])
    if (chunk.word_count or 0) < 100:
        return "word_count < 100"
    if _WEAK_SOURCE_RE.search(text):
        return "non-substantive document/source metadata"
    if len(_OBJECTIVE_LINE_RE.findall(chunk.content or "")) >= 2:
        return "learning-objective style content"
    return ""


def _apply_deterministic_prescreen_guards(chunk: KnowledgeChunk) -> None:
    """Make weak-source exclusions deterministic instead of relying only on the analyst LLM."""
    reason = _weak_source_reason(chunk)
    if not reason:
        return
    chunk.prescreen_status = "reject"
    previous_reason = chunk.prescreen_reason.strip()
    suffix = f"; LLM reason: {previous_reason}" if previous_reason else ""
    chunk.prescreen_reason = f"Deterministic weak-source guard: {reason}{suffix}"
    chunk.prior_score = min(float(chunk.prior_score or 0.0), 0.25)
    chunk.l3_capable = False
    chunk.max_bloom_level = min(chunk.max_bloom_level or 1, 1)
    chunk.bloom_flags = {key: False for key in _BLOOM_FLAG_KEYS}
    chunk.question_blueprints = []
    chunk.metadata["semantic_profile"] = {
        "domain_roles": ["document_metadata"],
        "business_scenarios": ["policy_interpretation"],
        "domain_skill_targets": ["definition_recall"],
        "scenario_realism_score": 0.0,
        "domain_dependence_score": 0.0,
        "evidence_complexity": "single_fact",
        "anti_shell_risks": ["weak or non-substantive source section"],
    }


def _extract_partial_json(text: str) -> dict | None:
    """
    尝试从截断的 JSON 文本中用正则提取已知字段。
    适用于 max_tokens 不足导致 JSON 被截断的情况。
    返回 dict（可能不含 decision/reason），或 None（无法提取任何字段）。
    """
    result: dict = {}
    # 数值字段
    for key in ("answerability", "richness"):
        m = re.search(rf'"{key}"\s*:\s*([0-9.]+)', text)
        if m:
            try:
                result[key] = float(m.group(1))
            except ValueError:
                pass
    # 布尔字段
    m = re.search(r'"l3_capable"\s*:\s*(true|false)', text, re.IGNORECASE)
    if m:
        result["l3_capable"] = m.group(1).lower() == "true"
    m = re.search(r'"max_bloom_level"\s*:\s*([1-5])', text)
    if m:
        result["max_bloom_level"] = int(m.group(1))
    flags_match = re.search(r'"bloom_flags"\s*:\s*(\{.*?\})', text, re.DOTALL)
    if flags_match:
        try:
            result["bloom_flags"] = json.loads(flags_match.group(1))
        except json.JSONDecodeError:
            pass
    # 字符串字段
    m = re.search(r'"decision"\s*:\s*"([^"]*)"', text)
    if m:
        result["decision"] = m.group(1)
    m = re.search(r'"reason"\s*:\s*"([^"]*)"', text)
    if m:
        result["reason"] = m.group(1)
    # 必须至少有一个数值字段才算有效恢复
    return result if ("answerability" in result or "richness" in result) else None


def _render_context_dashboard(chunks: list[KnowledgeChunk], output_dir: Path) -> None:
    """生成 context_quality_dashboard.html（纯 HTML + Chart.js）"""
    accepted = [c for c in chunks if c.prescreen_status == "accept"]
    rejected = [c for c in chunks if c.prescreen_status == "reject"]
    l3_yes = [c for c in accepted if c.l3_capable]

    # 分布数据
    score_buckets = [0] * 10
    for c in chunks:
        idx = min(int(c.prior_score * 10), 9)
        score_buckets[idx] += 1

    word_count_data = [c.word_count for c in accepted] or [0]
    wc_median = sorted(word_count_data)[len(word_count_data) // 2]

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Context Quality Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  body {{ font-family: sans-serif; margin: 20px; background: #f5f5f5; }}
  h1 {{ color: #333; }}
  .stats {{ display: flex; gap: 20px; margin: 20px 0; }}
  .stat-box {{ background: white; border-radius: 8px; padding: 16px; min-width: 120px; text-align:center; box-shadow: 0 1px 4px rgba(0,0,0,0.1); }}
  .stat-num {{ font-size: 2em; font-weight: bold; color: #2563eb; }}
  .stat-label {{ color: #666; font-size: 0.9em; }}
  .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .chart-box {{ background: white; border-radius: 8px; padding: 16px; box-shadow: 0 1px 4px rgba(0,0,0,0.1); }}
  canvas {{ max-height: 280px; }}
</style>
</head>
<body>
<h1>Context Quality Dashboard</h1>
<div class="stats">
  <div class="stat-box"><div class="stat-num">{len(chunks)}</div><div class="stat-label">总 Chunks</div></div>
  <div class="stat-box"><div class="stat-num" style="color:#16a34a">{len(accepted)}</div><div class="stat-label">Accept</div></div>
  <div class="stat-box"><div class="stat-num" style="color:#dc2626">{len(rejected)}</div><div class="stat-label">Reject</div></div>
  <div class="stat-box"><div class="stat-num" style="color:#9333ea">{len(l3_yes)}</div><div class="stat-label">L3 资质</div></div>
  <div class="stat-box"><div class="stat-num">{wc_median}</div><div class="stat-label">字数中位数</div></div>
</div>
<div class="charts">
  <div class="chart-box"><h3>质量分布（Prior Score）</h3><canvas id="scoreChart"></canvas></div>
  <div class="chart-box"><h3>准入 / 拒绝</h3><canvas id="statusChart"></canvas></div>
  <div class="chart-box"><h3>L3 资质</h3><canvas id="l3Chart"></canvas></div>
  <div class="chart-box"><h3>Accept Chunks 字数分布</h3><canvas id="wcChart"></canvas></div>
</div>
<script>
const scoreLabels = {list(map(lambda i: f'{i/10:.1f}-{(i+1)/10:.1f}', range(10)))};
new Chart(document.getElementById('scoreChart'), {{
  type: 'bar',
  data: {{ labels: scoreLabels, datasets: [{{ label: 'Chunks', data: {score_buckets}, backgroundColor: '#2563eb' }}] }},
  options: {{ plugins: {{ legend: {{ display: false }} }} }}
}});
new Chart(document.getElementById('statusChart'), {{
  type: 'doughnut',
  data: {{
    labels: ['Accept', 'Reject'],
    datasets: [{{ data: [{len(accepted)}, {len(rejected)}], backgroundColor: ['#16a34a','#dc2626'] }}]
  }}
}});
new Chart(document.getElementById('l3Chart'), {{
  type: 'doughnut',
  data: {{
    labels: ['L3 资质', '无 L3'],
    datasets: [{{ data: [{len(l3_yes)}, {len(accepted) - len(l3_yes)}], backgroundColor: ['#9333ea','#d1d5db'] }}]
  }}
}});
// 字数分布（简化为 5 个桶）
const wcData = {[c.word_count for c in accepted]};
const wcBuckets = [0,0,0,0,0];
wcData.forEach(w => {{
  if (w < 200) wcBuckets[0]++;
  else if (w < 500) wcBuckets[1]++;
  else if (w < 1000) wcBuckets[2]++;
  else if (w < 2000) wcBuckets[3]++;
  else wcBuckets[4]++;
}});
new Chart(document.getElementById('wcChart'), {{
  type: 'bar',
  data: {{ labels: ['<200','200-500','500-1000','1000-2000','>2000'], datasets: [{{ label: 'Chunks', data: wcBuckets, backgroundColor: '#0891b2' }}] }},
  options: {{ plugins: {{ legend: {{ display: false }} }} }}
}});
</script>
</body>
</html>"""

    out_path = output_dir / "context_quality_dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    logger.info(f"[prescreen] Dashboard → {out_path}")
