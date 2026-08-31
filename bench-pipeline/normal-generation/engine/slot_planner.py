"""
engine/slot_planner.py — Step 2: Slot Planning
按 level_distribution 分配 slot，读取 Step 7 推荐更新 attack_recipe
"""
from __future__ import annotations
import json
import logging
import random
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Optional

from .config_loader import ExperimentConfig
from .clean_difficulty import attach_clean_difficulty
from .evidence_pack import attach_evidence_pack
from .models import KnowledgeChunk, RECIPE_PATTERNS, Slot, SlotStatus
from .scenario_bank import attach_scenario_frame

logger = logging.getLogger(__name__)

# 默认攻击配方（与 experiment.yaml 配合）
DEFAULT_RECIPES = {
    "L0": "",
    "L1": "",
    "L2B": "配方D",
    "L3": "配方A",
    "L4": "配方B",
}

BLOOM_STANDARD_LEVELS = {
    "L1": "Remember",
    "L2": "Understand",
    "L3": "Apply",
    "L4": "Analyze",
    "L5": "Evaluate",
}

DEFAULT_BLOOM_QUOTA = {
    "L1": 20,
    "L2": 5,
    "L3": 8,
    "L4": 5,
    "L5": 2,
}

DEFAULT_BLOOM_QTYPES = {
    "L1": "MCQ",
    "L2": "open_qa",
    "L3": "open_qa",
    "L4": "open_qa",
    "L5": "open_qa",
}

_BLOOM_WEAK_SOURCE_RE = re.compile(
    r"learning outcomes?|学习成果|指示性内容|indicative content|syllabus|"
    r"\bUNIT\s+\d+\b|\bLO\d+\b",
    re.IGNORECASE,
)
_BLOOM_OBJECTIVE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?"
    r"(?:explain|describe|calculate|compute|construct|apply|interpret|define|identify|compare|distinguish|list|understand|estimate|evaluate|assess|demonstrate|discuss|formulate)\b",
    re.IGNORECASE | re.MULTILINE,
)
_BLOOM_LOW_VALUE_SOURCE_RE = re.compile(
    r"general information only|general information notice|amendment summary|免责声明|目录|table of contents|"
    r"foreword|foolish assumptions|reader assumptions|learning licence|discussion forum|"
    r"technical tutor|student support|award in international cash management|"
    r"study guide|topics and readings|reading\s+\d+\s+presents|technical annex|examplebank",
    re.IGNORECASE,
)
_BLOOM_L5_STRONG_MARKER_RE = re.compile(
    r"\b(?:notwithstanding[^.\n]{0,100}(?:provision|rule|rules)|prevails?|overrides?|"
    r"takes precedence|give priority to|priority to|in case of conflict|"
    r"where there is a conflict)\b|"
    r"(?:若|如|如果)[^。；\n]{0,100}(?:抵触|冲突|不一致)[^。；\n]{0,100}以[^。；\n]{0,60}为准|"
    r"以[^。；\n]{1,80}为准|尽管[^。；\n]{0,100}另有[^。；\n]{0,30}规定|优先",
    re.IGNORECASE,
)
_BLOOM_L5_DEFINITION_ONLY_RE = re.compile(
    r"\b(?:means|includes?|does not include|doesn't include|shall not include|"
    r"not include|excludes?|for the avoidance of doubt)\b|"
    r"定义|是指|包括|不包括|不包含|排除|为免(?:生)?疑义",
    re.IGNORECASE,
)
_BLOOM_L5_TRUE_PRECEDENCE_RE = re.compile(
    r"\b(?:notwithstanding|prevails?|overrides?|takes precedence|give priority to|"
    r"in case of conflict|where there is a conflict)\b|"
    r"(?:抵触|冲突|不一致)[^。；\n]{0,100}以[^。；\n]{0,60}为准|"
    r"以[^。；\n]{1,80}为准|尽管[^。；\n]{0,100}另有[^。；\n]{0,30}规定|优先",
    re.IGNORECASE,
)
_BLOOM_SOFT_ESTIMATE_RE = re.compile(
    r"\b(?:estimate[sd]?|estimated|approximately|approx\.?|about|around|some|roughly|"
    r"most|many|likely|may|might|could|tends?\s+to|expected\s+to)\b|"
    r"估计|约(?!定|束|款)|大约|大致|大概|一些|多数|大多数|可能|通常|倾向",
    re.IGNORECASE,
)
_BLOOM_OPERATIONAL_RULE_RE = re.compile(
    r"\b(?:shall|must|required|requires?|need(?:s)?\s+to|only\s+if|subject\s+to|"
    r"may\s+not|cannot|is\s+deemed|valid\s+only|eligible|cut-?off|limit|threshold|"
    r"within\s+\d+\s+(?:day|days|hour|hours))\b|"
    r"规定|必须|应当|不得|须|需要|要求|条件|适用|不适用|仅当|除非|限额|阈值|截止|生效|字段|责任",
    re.IGNORECASE,
)
_DEFAULT_BLOOM_MIN_PRIOR = {
    "L1": 0.70,
    "L2": 0.70,
    "L3": 0.75,
    "L4": 0.75,
    "L5": 0.80,
}


def _pick_question_type(level: str, config: ExperimentConfig, rng: random.Random) -> str:
    """根据 level 和 question_types 权重随机选择题型"""
    eligible = [
        qt for qt in config.question_types
        if level in qt.get("levels", [])
    ]
    if not eligible:
        return "MCQ"
    weights = [qt.get("weight", 1.0) for qt in eligible]
    total = sum(weights)
    r = rng.random() * total
    cumulative = 0.0
    for qt, w in zip(eligible, weights):
        cumulative += w
        if r < cumulative:
            return qt["type"]
    return eligible[-1]["type"]


def _pick_recipe(level: str, config: ExperimentConfig, recommendations: list[dict], rng: random.Random) -> str:
    """根据 Step 7 推荐和默认配方选择 attack_recipe"""
    # 优先使用推荐配方（如果有）
    level_recs = [r for r in recommendations if r.get("level") == level]
    if level_recs:
        recipes = level_recs[0].get("preferred_recipes", [])
        if recipes:
            return rng.choice(recipes)

    # 从 experiment.yaml attack_recipes 选择
    level_recipes = config.attack_recipes.get(level, {})
    defaults = level_recipes.get("default", [DEFAULT_RECIPES.get(level, "")])
    alternatives = level_recipes.get("alternatives", [])
    pool = defaults + alternatives
    return rng.choice(pool) if pool else DEFAULT_RECIPES.get(level, "")


def _coverage_aware_sample(
    pool: list[KnowledgeChunk],
    n: int,
    usage_counts: dict[str, int],
    rng: random.Random,
    prefer_score: bool = False,
    theme_usage_counts: Optional[dict[str, int]] = None,
    allow_replacement: bool = True,
    blueprint_level: str = "",
) -> list[KnowledgeChunk]:
    """
    覆盖优先采样：优先选取使用次数最少的 chunk，再在同频次内随机打散。
    这样每轮 fresh iter 会自动向未使用 / 低使用 chunk 倾斜。
    """
    # 逐个重排并更新临时计数；这样同一轮内也会主动分散来源。
    result = []
    available_pool = list(pool)
    sample_n = n if allow_replacement else min(n, len(available_pool))
    for _ in range(sample_n):
        if prefer_score:
            sorted_pool = sorted(
                available_pool,
                key=lambda c: (
                    usage_counts.get(c.chunk_id, 0),
                    (theme_usage_counts or {}).get(_chunk_theme_key(c), 0),
                    0 if blueprint_level and _blueprints_for_level(c, blueprint_level) else 1,
                    -float(c.prior_score or 0.0),
                    rng.random(),
                ),
            )
        else:
            sorted_pool = sorted(available_pool, key=lambda c: (usage_counts.get(c.chunk_id, 0), rng.random()))
        chosen = sorted_pool[0]
        result.append(chosen)
        if not allow_replacement:
            available_pool = [c for c in available_pool if c.chunk_id != chosen.chunk_id]
        # 每次取完后更新临时计数，使下次偏向其他 chunk / theme
        usage_counts[chosen.chunk_id] = usage_counts.get(chosen.chunk_id, 0) + 1
        if theme_usage_counts is not None:
            theme_key = _chunk_theme_key(chosen)
            theme_usage_counts[theme_key] = theme_usage_counts.get(theme_key, 0) + 1
    return result


def _bloom_enabled(config: ExperimentConfig) -> bool:
    bloom = getattr(config, "bloom_pilot", None)
    return bool(getattr(bloom, "enabled", False))


def _normalise_bloom_level_list(raw: list[str] | tuple[str, ...] | None, default: list[str]) -> list[str]:
    seen: set[str] = set()
    levels: list[str] = []
    for value in raw or default:
        level = str(value).strip().upper()
        if level in BLOOM_STANDARD_LEVELS and level not in seen:
            levels.append(level)
            seen.add(level)
    return levels or list(default)


def _bloom_full_coverage_enabled(config: ExperimentConfig) -> bool:
    bloom_cfg = getattr(config, "bloom_pilot", None)
    mode = str(getattr(bloom_cfg, "coverage_mode", "quota") or "quota").strip().lower()
    return mode in {"full", "full_coverage", "all_chunks"}


def _chunk_max_bloom_level(chunk: KnowledgeChunk) -> int:
    if chunk.max_bloom_level is not None:
        return max(1, min(5, int(chunk.max_bloom_level)))
    flags = chunk.bloom_flags or {}
    if flags.get("has_conflict_or_exception"):
        return 5
    if flags.get("has_multiple_rules"):
        return 4
    if flags.get("has_conditional_rule") or chunk.l3_capable:
        return 3
    if flags.get("has_explanation"):
        return 2
    if flags.get("detectable_facts") or chunk.prescreen_status == "accept":
        return 1
    return 1


def _bloom_min_prior_score(config: ExperimentConfig, level: str) -> float:
    bloom_cfg = getattr(config, "bloom_pilot", None)
    raw = getattr(bloom_cfg, "min_prior_score_by_bloom", {}) or {}
    try:
        return float(raw.get(level, _DEFAULT_BLOOM_MIN_PRIOR[level]))
    except (TypeError, ValueError, KeyError):
        return _DEFAULT_BLOOM_MIN_PRIOR.get(level, 0.70)


def _bloom_pool(
    chunks: list[KnowledgeChunk],
    level: str,
    config: ExperimentConfig,
    allow_fallback: bool = True,
) -> list[KnowledgeChunk]:
    if level == "L5":
        # L5 is qualitatively different: a prescreen label alone is not enough.
        # It needs an explicit material-level precedence/conflict marker, and we
        # must not fall back to ordinary definitions when such material is absent.
        pool = [c for c in chunks if _has_strong_l5_material(c)]
        substantive = [c for c in pool if not _is_weak_bloom_source(c)]
        return _prioritize_blueprint_pool(substantive or pool, level)

    target = int(level[1])
    eligible = [c for c in chunks if _chunk_max_bloom_level(c) >= target]
    flags_name = {
        "L1": "detectable_facts",
        "L2": "has_explanation",
        "L3": "has_conditional_rule",
        "L4": "has_multiple_rules",
        "L5": "has_conflict_or_exception",
    }[level]
    flagged = [c for c in eligible if (c.bloom_flags or {}).get(flags_name)]
    bloom_cfg = getattr(config, "bloom_pilot", None)
    if level == "L4" and bool(getattr(bloom_cfg, "expand_l4_with_evidence_packs", False)):
        # L4 questions can be grounded in a context pack, not only in a single
        # chunk that prescreen labeled as `has_multiple_rules`. This keeps the
        # default strict pool unchanged, while targeted supplement runs can use
        # high-quality conditional-rule chunks plus deterministic support chunks
        # to form real multi-evidence analysis tasks.
        expanded: list[KnowledgeChunk] = []
        seen_ids: set[str] = set()
        for chunk in [*flagged, *chunks]:
            if chunk.chunk_id in seen_ids:
                continue
            flags = chunk.bloom_flags or {}
            blueprint_levels = {
                str(bp.get("bloom_level") or bp.get("level") or "").strip().upper()
                for bp in (getattr(chunk, "question_blueprints", []) or [])
                if isinstance(bp, dict)
            }
            if not (
                flags.get("has_multiple_rules")
                or flags.get("has_conditional_rule")
                or chunk.l3_capable
                or "L3" in blueprint_levels
                or "L4" in blueprint_levels
            ):
                continue
            if _has_strong_l5_material(chunk):
                continue
            if _is_weak_bloom_source(chunk) or _is_soft_estimate_only_source(chunk):
                continue
            if not _semantic_quality_ok_for_bloom(chunk, "L4"):
                continue
            seen_ids.add(chunk.chunk_id)
            expanded.append(chunk)
        if expanded:
            pool = expanded
        elif flagged:
            pool = flagged
        elif eligible:
            pool = eligible
        elif allow_fallback:
            pool = chunks
        else:
            return []
    elif flagged:
        pool = flagged
    elif eligible:
        pool = eligible
    elif allow_fallback:
        pool = chunks
    else:
        return []
    non_l5_reserved = [c for c in pool if not _has_strong_l5_material(c)]
    if non_l5_reserved:
        pool = non_l5_reserved

    # Prefer substantive rules/facts over syllabus, learning objectives,
    # disclaimers, and amendment summaries. These sources produced many
    # formally valid but benchmark-poor questions in the pilot review.
    substantive = [c for c in pool if not _is_weak_bloom_source(c)]
    if level in {"L3", "L4"}:
        rule_like = [c for c in substantive if not _is_soft_estimate_only_source(c)]
        if rule_like:
            substantive = rule_like
    semantic_quality = [c for c in substantive if _semantic_quality_ok_for_bloom(c, level)]
    if semantic_quality:
        substantive = semantic_quality
    min_prior = _bloom_min_prior_score(config, level)
    high_quality = [c for c in substantive if float(c.prior_score or 0.0) >= min_prior]
    return _prioritize_blueprint_pool(high_quality or substantive or pool, level)


def _blueprints_for_level(chunk: KnowledgeChunk, level: str) -> list[dict]:
    blueprints = getattr(chunk, "question_blueprints", []) or []
    return [bp for bp in blueprints if isinstance(bp, dict) and bp.get("bloom_level") == level]


def _prioritize_blueprint_pool(pool: list[KnowledgeChunk], level: str) -> list[KnowledgeChunk]:
    """Keep all usable chunks, but rank prescreen blueprints first.

    Earlier versions returned only chunks with a matching blueprint whenever
    any existed. That made blueprints an unintended hard gate: in auto-capacity
    runs, 75 accepted chunks could collapse to 19 planned slots because only a
    few chunks had L1/L2/L3/L4 blueprints. Blueprints are a useful hint, not
    evidence that every other accepted chunk is unusable.
    """
    with_blueprint = [c for c in pool if _blueprints_for_level(c, level)]
    if not with_blueprint:
        return pool
    without_blueprint = [c for c in pool if not _blueprints_for_level(c, level)]
    return with_blueprint + without_blueprint


def _pick_blueprint_for_level(chunk: KnowledgeChunk, level: str, rng: random.Random) -> dict:
    candidates = _blueprints_for_level(chunk, level)
    return dict(rng.choice(candidates)) if candidates else {}


def _load_avoid_chunk_ids(config: ExperimentConfig) -> set[str]:
    """Load optional chunk ids that should not be used as primary sources."""
    bloom_cfg = getattr(config, "bloom_pilot", None)
    raw_path = str(getattr(bloom_cfg, "avoid_chunk_ids_path", "") or "").strip()
    if not raw_path:
        return set()

    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (config.base_dir / path).resolve()
    if not path.exists():
        logger.warning("[slot_planner][bloom] avoid_chunk_ids_path not found: %s", path)
        return set()

    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        values = payload.get("chunk_ids") or payload.get("avoid_chunk_ids") or [] if isinstance(payload, dict) else payload
    else:
        values = [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    if not isinstance(values, list):
        logger.warning("[slot_planner][bloom] invalid avoid chunk id payload: %s", path)
        return set()
    return {str(value).strip() for value in values if str(value).strip()}


def _resolve_bloom_quota(
    chunks: list[KnowledgeChunk],
    config: ExperimentConfig,
    raw_quota: dict[str, int],
) -> dict[str, int]:
    bloom_cfg = getattr(config, "bloom_pilot", None)
    strategy = str(getattr(bloom_cfg, "quota_strategy", "fixed") or "fixed").strip().lower()
    fixed = {level: int(raw_quota.get(level, 0) or 0) for level in BLOOM_STANDARD_LEVELS}
    if strategy not in {"coverage_capacity", "auto_capacity"}:
        if strategy not in {"capacity_balanced", "coverage_capacity_balanced"}:
            return fixed
    if strategy in {"capacity_balanced", "coverage_capacity_balanced"}:
        capacities = {
            level: len(_bloom_pool(chunks, level, config, allow_fallback=False))
            for level in BLOOM_STANDARD_LEVELS
        }
        quota = {level: min(fixed.get(level, 0), capacities[level]) for level in BLOOM_STANDARD_LEVELS}
        deficit = sum(max(0, fixed.get(level, 0) - quota[level]) for level in BLOOM_STANDARD_LEVELS)
        order = [
            level for level in (getattr(bloom_cfg, "quota_redistribution_order", None) or ["L3", "L2", "L4", "L1", "L5"])
            if level in BLOOM_STANDARD_LEVELS
        ]
        if not order:
            order = ["L3", "L2", "L4", "L1", "L5"]
        while deficit > 0:
            moved = False
            for level in order:
                if deficit <= 0:
                    break
                if quota[level] < capacities[level]:
                    quota[level] += 1
                    deficit -= 1
                    moved = True
            if not moved:
                break
        logger.info(
            "[slot_planner][bloom] capacity-balanced quota: requested=%s capacity=%s resolved=%s",
            {k: v for k, v in fixed.items() if v > 0},
            {k: v for k, v in capacities.items() if v > 0},
            {k: v for k, v in quota.items() if v > 0},
        )
        return quota
    if strategy not in {"coverage_capacity", "auto_capacity"}:
        return fixed

    quota: dict[str, int] = {}
    for level in BLOOM_STANDARD_LEVELS:
        capacity = len(_bloom_pool(chunks, level, config, allow_fallback=False))
        cap = fixed.get(level, 0)
        quota[level] = min(cap, capacity) if cap > 0 else capacity
    return quota


def _is_weak_bloom_source(chunk: KnowledgeChunk) -> bool:
    text = "\n".join([chunk.section_path or "", chunk.content or ""])
    if _BLOOM_WEAK_SOURCE_RE.search(text) or _BLOOM_LOW_VALUE_SOURCE_RE.search(text):
        return True
    return len(_BLOOM_OBJECTIVE_LINE_RE.findall(chunk.content or "")) >= 2


def _is_soft_estimate_only_source(chunk: KnowledgeChunk) -> bool:
    text = "\n".join([chunk.section_path or "", chunk.content or ""])
    if not _BLOOM_SOFT_ESTIMATE_RE.search(text):
        return False
    return not _BLOOM_OPERATIONAL_RULE_RE.search(text)


def _semantic_profile(chunk: KnowledgeChunk) -> dict:
    metadata = getattr(chunk, "metadata", {}) or {}
    profile = metadata.get("semantic_profile", {})
    return profile if isinstance(profile, dict) else {}


def _semantic_quality_ok_for_bloom(chunk: KnowledgeChunk, level: str) -> bool:
    """Use prescreen semantic profile as a soft quality filter when available."""
    profile = _semantic_profile(chunk)
    if not profile:
        return True
    roles = set(profile.get("domain_roles", []) or [])
    if "document_metadata" in roles:
        return False
    try:
        domain_score = float(profile.get("domain_dependence_score", 0.0) or 0.0)
    except (TypeError, ValueError):
        domain_score = 0.0
    try:
        scenario_score = float(profile.get("scenario_realism_score", 0.0) or 0.0)
    except (TypeError, ValueError):
        scenario_score = 0.0
    skill_targets = set(profile.get("domain_skill_targets", []) or [])

    if level == "L1":
        return domain_score >= 0.80 and scenario_score >= 0.65
    if level == "L2":
        if domain_score < 0.80 or scenario_score < 0.70:
            return False
        return bool(
            skill_targets.intersection(
                {
                    "rule_interpretation",
                    "rule_application",
                    "responsibility_boundary",
                    "operational_flow_reasoning",
                }
            )
        )
    return domain_score >= 0.75 and scenario_score >= 0.65


def _has_strong_l5_material(chunk: KnowledgeChunk) -> bool:
    """Return whether a chunk can support a real Bloom L5 arbitration item."""
    text = "\n".join([chunk.section_path or "", chunk.content or ""])
    if _is_weak_bloom_source(chunk):
        return False
    if not _BLOOM_L5_STRONG_MARKER_RE.search(text):
        return False
    if _BLOOM_L5_DEFINITION_ONLY_RE.search(text) and not _BLOOM_L5_TRUE_PRECEDENCE_RE.search(text):
        return False
    return True


def _chunk_theme_key(chunk: KnowledgeChunk) -> str:
    """Coarse source-section key used only to diversify Bloom slot planning."""
    path = re.sub(r"\s+-\s+Part\s+\d+/\d+\s*$", "", chunk.section_path or "").strip()
    parts = [p.strip() for p in path.split(">") if p.strip()]
    if len(parts) >= 3:
        return " > ".join(parts[:3])
    if path:
        return path
    return (chunk.content or chunk.chunk_id)[:160]


def _make_bloom_slot_with_pack(
    chunk: KnowledgeChunk,
    chunks: list[KnowledgeChunk],
    level: str,
    rng: random.Random,
    iter_num: int,
    qtype: str,
    support_usage_counts: dict[str, int],
    scenario_usage_counts: dict[str, int],
) -> Slot:
    slot_id = f"iter{iter_num}_bloom_{level}_{uuid.uuid4().hex[:8]}"
    blueprint = attach_evidence_pack(
        _pick_blueprint_for_level(chunk, level, rng),
        primary=chunk,
        chunks=chunks,
        level=level,
        support_usage_counts=support_usage_counts,
    )
    blueprint = attach_scenario_frame(
        blueprint,
        chunk=chunk,
        level=level,
        rng=rng,
        scenario_usage_counts=scenario_usage_counts,
    )
    blueprint = attach_clean_difficulty(blueprint, level=level, rng=rng)
    return Slot(
        slot_id=slot_id,
        chunk_id=chunk.chunk_id,
        level=level,
        question_type=qtype,
        attack_recipe="",
        attack_patterns=[],
        bloom_level=level,
        bloom_standard_level=BLOOM_STANDARD_LEVELS[level],
        attack_enabled=False,
        subtype="",
        blueprint=blueprint,
        status=SlotStatus.PENDING,
        iter_count=iter_num,
    )


def _plan_bloom_full_coverage_slots(
    chunks: list[KnowledgeChunk],
    config: ExperimentConfig,
    iter_num: int,
    rng: random.Random,
    initial_primary_usage_counts: Optional[dict[str, int]] = None,
    initial_support_usage_counts: Optional[dict[str, int]] = None,
) -> list[Slot]:
    """Plan one clean Bloom slot for every accepted chunk that can support one.

    The input `chunks` is already post-prescreen accepted chunks. This mode
    therefore treats prescreen as the value filter, then attempts primary
    coverage on every chunk that can support at least one configured Bloom
    level. Chunks with no suitable Bloom pool are skipped rather than forced
    into low-quality questions.
    """
    bloom_cfg = getattr(config, "bloom_pilot", None)
    allowed_levels = set(_normalise_bloom_level_list(
        getattr(bloom_cfg, "full_coverage_levels", None),
        ["L1", "L2", "L3", "L4", "L5"],
    ))
    priority = [
        level for level in _normalise_bloom_level_list(
            getattr(bloom_cfg, "full_coverage_level_priority", None),
            ["L3", "L2", "L4", "L5", "L1"],
        )
        if level in allowed_levels
    ]
    for level in sorted(allowed_levels, key=lambda item: int(item[1]), reverse=True):
        if level not in priority:
            priority.append(level)

    qtypes = {**DEFAULT_BLOOM_QTYPES, **(getattr(bloom_cfg, "question_type_by_bloom", None) or {})}
    primary_usage_counts: dict[str, int] = dict(initial_primary_usage_counts or {})
    support_usage_counts: dict[str, int] = dict(initial_support_usage_counts or {})
    scenario_usage_counts: dict[str, int] = {}

    pools_by_level = {
        level: {chunk.chunk_id for chunk in _bloom_pool(chunks, level, config, allow_fallback=False)}
        for level in priority
    }

    candidates: list[tuple[KnowledgeChunk, str]] = []
    skipped_no_level = 0
    skipped_already_covered = 0
    skipped_weak_source = 0
    for chunk in sorted(
        chunks,
        key=lambda c: (
            primary_usage_counts.get(c.chunk_id, 0),
            -float(c.prior_score or 0.0),
            c.chunk_id,
        ),
    ):
        if primary_usage_counts.get(chunk.chunk_id, 0) > 0:
            skipped_already_covered += 1
            continue
        if _is_weak_bloom_source(chunk):
            skipped_weak_source += 1
            continue

        blueprint_levels = [
            str(bp.get("bloom_level") or bp.get("level") or "").strip().upper()
            for bp in (getattr(chunk, "question_blueprints", []) or [])
            if isinstance(bp, dict)
        ]
        blueprint_levels = [level for level in blueprint_levels if level in allowed_levels]
        level_order = [level for level in priority if level in blueprint_levels]
        if "L5" in allowed_levels and _has_strong_l5_material(chunk) and "L5" not in level_order:
            # True precedence/conflict material is rare and should remain L5
            # instead of being consumed by a lower-level multi-rule slot.
            level_order.append("L5")
        level_order.extend([level for level in priority if level not in level_order])

        chosen_level = ""
        for level in level_order:
            if chunk.chunk_id in pools_by_level.get(level, set()):
                chosen_level = level
                break
        if not chosen_level:
            skipped_no_level += 1
            continue
        candidates.append((chunk, chosen_level))

    max_slots = int(getattr(bloom_cfg, "full_coverage_max_slots", 0) or 0)
    if max_slots > 0:
        candidates = candidates[:max_slots]

    slots = [
        _make_bloom_slot_with_pack(
            chunk=chunk,
            chunks=chunks,
            level=level,
            rng=rng,
            iter_num=iter_num,
            qtype=qtypes.get(level, DEFAULT_BLOOM_QTYPES[level]),
            support_usage_counts=support_usage_counts,
            scenario_usage_counts=scenario_usage_counts,
        )
        for chunk, level in candidates
    ]

    counts = Counter(slot.bloom_level for slot in slots)
    logger.info(
        "[slot_planner][bloom][full_coverage] iter=%s accepted_chunks=%s planned=%s "
        "level_counts=%s skipped_no_suitable_level=%s skipped_weak_source=%s "
        "skipped_previously_covered=%s max_slots=%s",
        iter_num,
        len(chunks),
        len(slots),
        dict(counts),
        skipped_no_level,
        skipped_weak_source,
        skipped_already_covered,
        max_slots or "none",
    )
    return slots


def plan_bloom_pilot_slots(
    chunks: list[KnowledgeChunk],
    config: ExperimentConfig,
    iter_num: int = 1,
    rng: Optional[random.Random] = None,
    initial_primary_usage_counts: Optional[dict[str, int]] = None,
    initial_support_usage_counts: Optional[dict[str, int]] = None,
) -> list[Slot]:
    """按 Bloom pilot quota 严格规划 clean base question slots。"""
    if rng is None:
        rng = random.Random(iter_num * 42)

    avoid_chunk_ids = _load_avoid_chunk_ids(config)
    if avoid_chunk_ids:
        before = len(chunks)
        chunks = [chunk for chunk in chunks if chunk.chunk_id not in avoid_chunk_ids]
        logger.info(
            "[slot_planner][bloom] avoided %d/%d primary chunks from configured avoid list",
            before - len(chunks),
            before,
        )
    if not chunks:
        logger.warning("[slot_planner][bloom] No chunks available after avoid filter")
        return []

    if _bloom_full_coverage_enabled(config):
        return _plan_bloom_full_coverage_slots(
            chunks,
            config,
            iter_num=iter_num,
            rng=rng,
            initial_primary_usage_counts=initial_primary_usage_counts,
            initial_support_usage_counts=initial_support_usage_counts,
        )

    bloom_cfg = getattr(config, "bloom_pilot", None)
    raw_quota = getattr(bloom_cfg, "pilot_quota", None)
    quota_strategy = str(getattr(bloom_cfg, "quota_strategy", "fixed") or "fixed").strip().lower()
    if raw_quota is None or (not raw_quota and quota_strategy not in {"coverage_capacity", "auto_capacity"}):
        raw_quota = DEFAULT_BLOOM_QUOTA
    raw_qtypes = getattr(bloom_cfg, "question_type_by_bloom", None) or DEFAULT_BLOOM_QTYPES

    quota = _resolve_bloom_quota(chunks, config, raw_quota)
    qtypes = {**DEFAULT_BLOOM_QTYPES, **raw_qtypes}
    allow_replacement_levels = {
        str(level).strip().upper()
        for level in (getattr(bloom_cfg, "quota_allow_replacement_levels", None) or [])
    }

    slots: list[Slot] = []
    usage_counts: dict[str, int] = dict(initial_primary_usage_counts or {})
    support_usage_counts: dict[str, int] = dict(initial_support_usage_counts or {})
    theme_usage_counts: dict[str, int] = {}
    scenario_usage_counts: dict[str, int] = {}

    # Plan higher Bloom levels first because L4/L5-capable chunks are scarcer.
    # Lower levels can fall back to many factual chunks, so they should not
    # consume the strongest conflict/multi-rule sources before L4/L5 planning.
    for level in sorted(quota, key=lambda l: -int(l[1])):
        count = quota[level]
        if count <= 0:
            continue
        pool = _bloom_pool(chunks, level, config)
        if not pool:
            logger.warning(f"[slot_planner][bloom] No chunks available for {level}")
            continue

        allow_replacement = level in allow_replacement_levels
        sample_count = count if allow_replacement else min(count, len(pool))
        selected_chunks = _coverage_aware_sample(
            pool,
            sample_count,
            usage_counts,
            rng,
            prefer_score=True,
            theme_usage_counts=theme_usage_counts,
            allow_replacement=allow_replacement,
            blueprint_level=level,
        )
        for chunk in selected_chunks:
            slots.append(_make_bloom_slot_with_pack(
                chunk=chunk,
                chunks=chunks,
                level=level,
                rng=rng,
                iter_num=iter_num,
                qtype=qtypes.get(level, DEFAULT_BLOOM_QTYPES[level]),
                support_usage_counts=support_usage_counts,
                scenario_usage_counts=scenario_usage_counts,
            ))

    logger.info(
        f"[slot_planner][bloom] iter={iter_num}, planned {len(slots)} slots: "
        + ", ".join(f"{l}×{c}" for l, c in quota.items() if c > 0)
    )
    return slots


def plan_slots(
    chunks: list[KnowledgeChunk],
    config: ExperimentConfig,
    prev_summary: Optional[dict] = None,
    total_slots: int = 0,
    iter_num: int = 1,
    rng: Optional[random.Random] = None,
    initial_primary_usage_counts: Optional[dict[str, int]] = None,
    initial_support_usage_counts: Optional[dict[str, int]] = None,
) -> list[Slot]:
    """
    生成本轮 Slot 计划。
    - total_slots=0 时使用 config.max_questions_per_iter
    - prev_summary: Step 7 输出的 step7_summary.json 内容（dict）
    """
    if _bloom_enabled(config):
        return plan_bloom_pilot_slots(
            chunks,
            config,
            iter_num=iter_num,
            rng=rng,
            initial_primary_usage_counts=initial_primary_usage_counts,
            initial_support_usage_counts=initial_support_usage_counts,
        )

    if rng is None:
        rng = random.Random(iter_num * 42)

    n_slots = total_slots or config.max_questions_per_iter
    dist = config.level_distribution
    total_weight = sum(dist.values())

    # 归一化 level 权重
    level_counts: dict[str, int] = {
        level: max(1, round(w / total_weight * n_slots))
        for level, w in dist.items()
    }
    # 修正总数
    diff = sum(level_counts.values()) - n_slots
    if diff != 0:
        adj_level = max(level_counts, key=level_counts.get)
        level_counts[adj_level] -= diff

    # 读取 Step 7 推荐
    recommendations: list[dict] = []
    if prev_summary:
        recommendations = prev_summary.get("next_iter_recommendations", [])

    # 分离 L3 资质 chunk
    l3_chunks = [c for c in chunks if c.l3_capable]
    non_l3_chunks = [c for c in chunks if not c.l3_capable]

    slots: list[Slot] = []

    # 覆盖计数器：跨 level 共享，防止同一 chunk 在同一 iter 内被过度使用
    usage_counts: dict[str, int] = dict(initial_primary_usage_counts or {})
    support_usage_counts: dict[str, int] = dict(initial_support_usage_counts or {})
    scenario_usage_counts: dict[str, int] = {}

    for level, count in level_counts.items():
        if count <= 0:
            continue

        # L3/L4 只用 l3_capable chunk
        if level in ("L3", "L4"):
            pool = l3_chunks if l3_chunks else chunks
        else:
            pool = chunks  # L0/L1/L2B 可用全部

        if not pool:
            logger.warning(f"[slot_planner] No chunks available for level {level}")
            continue

        # 覆盖优先采样：本 iter 内优先选择使用次数少的 chunk
        selected_chunks = _coverage_aware_sample(pool, count, usage_counts, rng)

        for chunk in selected_chunks:
            question_type = _pick_question_type(level, config, rng)
            recipe = _pick_recipe(level, config, recommendations, rng)
            # 从配方名称查找攻击模式列表，填充 slot.attack_patterns
            patterns = RECIPE_PATTERNS.get(recipe, [])

            slot_id = f"iter{iter_num}_{level}_{uuid.uuid4().hex[:8]}"
            blueprint = attach_evidence_pack(
                _pick_blueprint_for_level(chunk, level, rng),
                primary=chunk,
                chunks=chunks,
                level=level,
                support_usage_counts=support_usage_counts,
            )
            blueprint = attach_scenario_frame(
                blueprint,
                chunk=chunk,
                level=level,
                rng=rng,
                scenario_usage_counts=scenario_usage_counts,
            )
            blueprint = attach_clean_difficulty(blueprint, level=level, rng=rng)
            slots.append(Slot(
                slot_id=slot_id,
                chunk_id=chunk.chunk_id,
                level=level,
                question_type=question_type,
                attack_recipe=recipe,
                attack_patterns=patterns,
                blueprint=blueprint,
                status=SlotStatus.PENDING,
                iter_count=iter_num,
            ))

    logger.info(f"[slot_planner] iter={iter_num}, planned {len(slots)} slots: "
                + ", ".join(f"{l}×{c}" for l, c in level_counts.items()))
    return slots


def save_slot_plan(slots: list[Slot], output_dir: Path, iter_num: int) -> None:
    iter_dir = output_dir / f"iter{iter_num}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    out_file = iter_dir / "slots.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump([{
            "slot_id": s.slot_id,
            "chunk_id": s.chunk_id,
            "level": s.level,
            "question_type": s.question_type,
            "attack_recipe": s.attack_recipe,
            "blueprint": getattr(s, "blueprint", {}) or {},
            "status": s.status,
            "prev_category": s.prev_category,
            "iter_count": s.iter_count,
            "last_fail_reason": s.last_fail_reason,
        } for s in slots], f, ensure_ascii=False, indent=2)
    logger.info(f"[slot_planner] Saved {len(slots)} slots → {out_file}")
