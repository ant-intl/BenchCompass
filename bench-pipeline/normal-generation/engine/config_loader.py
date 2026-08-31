"""
engine/config_loader.py — 加载 experiment.yaml，解析所有路径和 API 配置
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


# ─── Dataclasses ─────────────────────────────────────────────────────────────

@dataclass
class KnowledgeSourceConfig:
    id: str
    type: str                 # wiki / plain_text / json_chunks / markdown_corpus
    path: str
    max_chunks: int = 0       # 0 = no limit; useful for pilot runs with pre-chunked JSON
    max_chunks_per_file: int = 0  # 0 = no limit; keeps JSON pilots document-diverse
    filter_tags: list[str] = field(default_factory=list)
    audit_csv: str = ""       # markdown_corpus: optional OCR audit table under source root
    use_audit_filter: bool = True
    include_status: list[str] = field(default_factory=list)
    exclude_status: list[str] = field(default_factory=list)
    chunk_strategy: str = "h2_section"
    chunk_size: int = 800
    chunk_overlap: int = 100
    min_word_count: int = 200

@dataclass
class FAQConfig:
    normalize_faq: bool = True
    faq_pattern: str = r"^(Q|问)[：:]"

@dataclass
class GenerationModeConfig:
    mode: str = "hybrid"             # fresh / iterative / hybrid
    hybrid_switch_at_iter: int = 4
    max_slot_retries: int = 3        # iterative 模式下同一个 slot 最多重试几次，超过则放弃

@dataclass
class BloomPilotConfig:
    enabled: bool = False
    snapshot_id: str = ""
    attack_enabled: bool = False
    pilot_quota: dict[str, int] = field(default_factory=dict)
    coverage_mode: str = "quota"  # quota / full
    full_coverage_levels: list[str] = field(default_factory=lambda: ["L1", "L2", "L3", "L4", "L5"])
    full_coverage_level_priority: list[str] = field(default_factory=lambda: ["L3", "L2", "L4", "L5", "L1"])
    full_coverage_max_slots: int = 0
    quota_strategy: str = "fixed"
    quota_redistribution_order: list[str] = field(default_factory=lambda: ["L3", "L2", "L4", "L1", "L5"])
    quota_allow_replacement_levels: list[str] = field(default_factory=list)
    avoid_chunk_ids_path: str = ""
    expand_l4_with_evidence_packs: bool = False
    question_type_by_bloom: dict[str, str] = field(default_factory=dict)
    run_quality_gate: bool = False
    supplement_max_rounds: int = 2
    final_supplement_max_rounds: int = 2
    diagnostic_supplement_max_rounds: int = 0
    diagnostic_supplement_quota: dict[str, int] = field(default_factory=dict)
    min_research_target_count: int = 0
    min_research_target_ratio: float = 0.0
    reject_parametric_known_levels: list[str] = field(default_factory=list)
    strict_parametric_known_min_closed_score: float = 1.0
    min_prior_score_by_bloom: dict[str, float] = field(default_factory=dict)
    primary_coverage_target_rate: float = 0.0

@dataclass
class MonitoringConfig:
    enabled: bool = False
    port: int = 7370
    auto_open_browser: bool = True
    sse_interval_seconds: int = 2

@dataclass
class ExportConfig:
    sft_enabled: bool = True
    sft_include_categories: list[str] = field(default_factory=lambda: ["L0_EASY", "MEDIUM_L1", "HARD_L234"])
    sft_output_file: str = "export_sft.jsonl"
    dpo_enabled: bool = False
    dpo_output_file: str = "export_dpo.jsonl"

@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_file: str = "experiment.log"
    rich_console: bool = True

@dataclass
class APIRoleConfig:
    model: str
    base_url: str
    api_key: str
    provider: str = "openrouter"   # openrouter | deepseek | openai | qwen | ucloud | ucloud_ds
    enable_thinking: Optional[bool] = None
    max_concurrency: int = 8
    max_tokens: int = 1000
    temperature: float = 0.1
    timeout_seconds: float = 180.0
    retry_count: int = 3

@dataclass
class APIPrice:
    model: str
    input_price_per_1m: float = 0.0
    output_price_per_1m: float = 0.0
    thinking_price_per_1m: float = 0.0

@dataclass
class QCConfig:
    d1_min_question_length: int = 30
    d1_required_mcq_choices: int = 4
    d1_rubrics_range: tuple[int, int] = (3, 5)
    d5_separate_client: bool = True

@dataclass
class HintPolicy:
    required_for: list[str] = field(default_factory=lambda: ["L2B", "L3", "L4"])
    max_hint_length: int = 200

@dataclass
class ExperimentConfig:
    # 元信息
    exp_id: str
    description: str
    output_dir: Path
    base_dir: Path                           # experiment.yaml 所在目录

    # 知识库
    knowledge_sources: list[KnowledgeSourceConfig]
    faq_handling: FAQConfig

    # 目标数量
    target_counts: dict[str, int]
    level_distribution: dict[str, float]
    question_types: list[dict]
    attack_recipes: dict[str, dict]

    # 生成控制
    generation_mode: GenerationModeConfig
    max_iters: int
    max_questions_per_iter: int
    hint_policy: HintPolicy
    qc: QCConfig

    # API
    apis: dict[str, APIRoleConfig]
    api_prices: dict[str, APIPrice]

    # 基础设施
    logging: LoggingConfig
    monitoring: MonitoringConfig
    export: ExportConfig
    wiki_lint_every_n_iters: int = 0   # 每 N 轮运行 agent wiki lint（0=关闭）
    bloom_pilot: BloomPilotConfig = field(default_factory=BloomPilotConfig)


# ─── 辅助函数 ─────────────────────────────────────────────────────────────────

def _load_dotenv(start: Path) -> Optional[Path]:
    """Load KEY=VALUE lines from the nearest .env without overriding real env vars."""
    start_dir = start if start.is_dir() else start.parent
    for directory in (start_dir, *start_dir.parents):
        env_path = directory / ".env"
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
        return env_path
    return None


def _resolve_env(value: Any) -> Any:
    """将 ${VAR_NAME} 替换为环境变量值"""
    if isinstance(value, str):
        return re.sub(
            r"\$\{([^}]+)\}",
            lambda m: os.environ.get(m.group(1), f"<MISSING:{m.group(1)}>"),
            value
        )
    return value


def _resolve_source_path(raw_path: str, project_dir: Path) -> str:
    """Resolve knowledge source paths relative to the v7 experiment directory."""
    resolved = _resolve_env(raw_path)
    path = Path(str(resolved)).expanduser()
    if path.is_absolute():
        return str(path)
    return str((project_dir / path).resolve())


def _parse_api_role(raw: dict) -> APIRoleConfig:
    base_url = _resolve_env(raw.get("base_url", "https://openrouter.ai/api/v1"))
    # 自动检测 provider（也可在 yaml 中显式写 provider:）
    auto_provider = "openrouter"
    if "deepseek.com" in base_url:
        auto_provider = "deepseek"
    elif "dashscope" in base_url:
        auto_provider = "qwen"
    elif "localhost" in base_url or "127.0.0.1" in base_url:
        auto_provider = "openai"
    elif "openai.com" in base_url:
        auto_provider = "openai"
    return APIRoleConfig(
        model=_resolve_env(raw["model"]),
        base_url=base_url,
        api_key=_resolve_env(raw.get("api_key", "")),
        provider=raw.get("provider", auto_provider),
        enable_thinking=raw.get("enable_thinking", None),
        max_concurrency=raw.get("max_concurrency", 8),
        max_tokens=raw.get("max_tokens", 1000),
        temperature=raw.get("temperature", 0.1),
        timeout_seconds=float(raw.get("timeout_seconds", 180.0)),
        retry_count=int(raw.get("retry_count", 3)),
    )


def _derive_level_distribution(target_counts: dict[str, int]) -> dict[str, float]:
    """从 target_counts 自动推导 level_distribution（缺省时使用）"""
    l0   = target_counts.get("L0_EASY", 0)
    l1   = target_counts.get("MEDIUM_L1", 0)
    # MEDIUM_L234 + HARD_L234 都需要生成 L2B/L3/L4 题目
    hard = target_counts.get("HARD_L234", 0) + target_counts.get("MEDIUM_L234", 0)
    # HARD 按 L2B:L3:L4 = 5:3:2 分配
    l2b  = hard * 0.5
    l3   = hard * 0.3
    l4   = hard * 0.2
    total = (l0 + l1 + l2b + l3 + l4) or 1.0
    return {
        "L0":  round(l0  / total, 3),
        "L1":  round(l1  / total, 3),
        "L2B": round(l2b / total, 3),
        "L3":  round(l3  / total, 3),
        "L4":  round(l4  / total, 3),
    }


# ─── 主入口 ──────────────────────────────────────────────────────────────────

def load_config(config_path: str | Path) -> ExperimentConfig:
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    _load_dotenv(config_path)

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    base_dir = config_path.parent          # config/ 目录，用于定位 prompts/
    project_dir = base_dir.parent          # 项目根目录（cbp-Bench-design-v7/）
    exp = raw.get("experiment", {})
    exp_id = exp.get("exp_id", "v7-default")
    output_dir = project_dir / exp.get("output_dir", "output") / exp_id

    # knowledge sources
    ks_list = []
    for ks_raw in raw.get("knowledge_sources", []):
        ks_list.append(KnowledgeSourceConfig(
            id=ks_raw["id"],
            type=ks_raw["type"],
            path=_resolve_source_path(ks_raw["path"], project_dir),
            max_chunks=ks_raw.get("max_chunks", 0),
            max_chunks_per_file=ks_raw.get("max_chunks_per_file", 0),
            filter_tags=ks_raw.get("filter_tags", []),
            audit_csv=_resolve_env(ks_raw.get("audit_csv", "")),
            use_audit_filter=bool(ks_raw.get("use_audit_filter", True)),
            include_status=ks_raw.get("include_status", []) or [],
            exclude_status=ks_raw.get("exclude_status", []) or [],
            chunk_strategy=ks_raw.get("chunk_strategy", "h2_section"),
            chunk_size=ks_raw.get("chunk_size", 800),
            chunk_overlap=ks_raw.get("chunk_overlap", 100),
            min_word_count=ks_raw.get("min_word_count", 200),
        ))

    faq_raw = raw.get("faq_handling", {})
    faq = FAQConfig(
        normalize_faq=faq_raw.get("normalize_faq", True),
        faq_pattern=faq_raw.get("faq_pattern", r"^(Q|问)[：:]"),
    )

    gm_raw = raw.get("generation_mode", {})
    gen_mode = GenerationModeConfig(
        mode=gm_raw.get("mode", "hybrid"),
        hybrid_switch_at_iter=gm_raw.get("hybrid_switch_at_iter", 4),
        max_slot_retries=gm_raw.get("max_slot_retries", 3),
    )

    bloom_raw = raw.get("bloom_pilot", {})
    bloom_pilot = BloomPilotConfig(
        enabled=bool(bloom_raw.get("enabled", False) or gm_raw.get("mode") == "bloom_pilot"),
        snapshot_id=bloom_raw.get("snapshot_id", exp_id),
        attack_enabled=bool(bloom_raw.get("attack_enabled", False)),
        pilot_quota=bloom_raw.get("pilot_quota", {}) or {},
        coverage_mode=str(bloom_raw.get("coverage_mode", "quota") or "quota"),
        full_coverage_levels=bloom_raw.get("full_coverage_levels", ["L1", "L2", "L3", "L4", "L5"]) or ["L1", "L2", "L3", "L4", "L5"],
        full_coverage_level_priority=bloom_raw.get("full_coverage_level_priority", ["L3", "L2", "L4", "L5", "L1"]) or ["L3", "L2", "L4", "L5", "L1"],
        full_coverage_max_slots=int(bloom_raw.get("full_coverage_max_slots", 0) or 0),
        quota_strategy=str(bloom_raw.get("quota_strategy", "fixed") or "fixed"),
        quota_redistribution_order=bloom_raw.get("quota_redistribution_order", ["L3", "L2", "L4", "L1", "L5"]) or ["L3", "L2", "L4", "L1", "L5"],
        quota_allow_replacement_levels=bloom_raw.get("quota_allow_replacement_levels", []) or [],
        avoid_chunk_ids_path=str(_resolve_env(bloom_raw.get("avoid_chunk_ids_path", "") or "")),
        expand_l4_with_evidence_packs=bool(bloom_raw.get("expand_l4_with_evidence_packs", False)),
        question_type_by_bloom=bloom_raw.get("question_type_by_bloom", {}) or {},
        run_quality_gate=bool(bloom_raw.get("run_quality_gate", False)),
        supplement_max_rounds=int(bloom_raw.get("supplement_max_rounds", 2)),
        final_supplement_max_rounds=int(bloom_raw.get("final_supplement_max_rounds", bloom_raw.get("supplement_max_rounds", 2))),
        diagnostic_supplement_max_rounds=int(bloom_raw.get("diagnostic_supplement_max_rounds", 0) or 0),
        diagnostic_supplement_quota=bloom_raw.get("diagnostic_supplement_quota", {}) or {},
        min_research_target_count=int(bloom_raw.get("min_research_target_count", 0) or 0),
        min_research_target_ratio=float(bloom_raw.get("min_research_target_ratio", 0.0) or 0.0),
        reject_parametric_known_levels=bloom_raw.get("reject_parametric_known_levels", []) or [],
        strict_parametric_known_min_closed_score=float(bloom_raw.get("strict_parametric_known_min_closed_score", 1.0)),
        min_prior_score_by_bloom=bloom_raw.get("min_prior_score_by_bloom", {}) or {},
        primary_coverage_target_rate=float(bloom_raw.get("primary_coverage_target_rate", 0.0) or 0.0),
    )

    qc_raw = raw.get("qc", {})
    rubrics = qc_raw.get("d1_rubrics_range", [3, 5])
    qc = QCConfig(
        d1_min_question_length=qc_raw.get("d1_min_question_length", 30),
        d1_required_mcq_choices=qc_raw.get("d1_required_mcq_choices", 4),
        d1_rubrics_range=(rubrics[0], rubrics[1]),
        d5_separate_client=qc_raw.get("d5_separate_client", True),
    )

    hint_raw = raw.get("hint_policy", {})
    hint = HintPolicy(
        required_for=hint_raw.get("required_for", ["L2B", "L3", "L4"]),
        max_hint_length=hint_raw.get("max_hint_length", 200),
    )

    # APIs
    apis_raw = raw.get("apis", {})
    apis = {role: _parse_api_role(cfg) for role, cfg in apis_raw.items()}

    # API prices
    prices_raw = raw.get("api_prices", {})
    api_prices = {}
    for role, p in prices_raw.items():
        api_prices[role] = APIPrice(
            model=p.get("model", ""),
            input_price_per_1m=p.get("input_price_per_1m", 0.0),
            output_price_per_1m=p.get("output_price_per_1m", 0.0),
            thinking_price_per_1m=p.get("thinking_price_per_1m", 0.0),
        )

    log_raw = raw.get("logging", {})
    logging_cfg = LoggingConfig(
        level=log_raw.get("level", "INFO"),
        log_file=log_raw.get("log_file", "experiment.log"),
        rich_console=log_raw.get("rich_console", True),
    )

    mon_raw = raw.get("monitoring", {})
    monitoring = MonitoringConfig(
        enabled=mon_raw.get("enabled", False),
        port=mon_raw.get("port", 7370),
        auto_open_browser=mon_raw.get("auto_open_browser", True),
        sse_interval_seconds=mon_raw.get("sse_interval_seconds", 2),
    )

    exp_raw = raw.get("export", {})
    sft_raw = exp_raw.get("sft", {})
    dpo_raw = exp_raw.get("dpo", {})
    export = ExportConfig(
        sft_enabled=sft_raw.get("enabled", True),
        sft_include_categories=sft_raw.get("include_categories", ["L0_EASY", "MEDIUM_L1", "HARD_L234"]),
        sft_output_file=sft_raw.get("output_file", "export_sft.jsonl"),
        dpo_enabled=dpo_raw.get("enabled", False),
        dpo_output_file=dpo_raw.get("output_file", "export_dpo.jsonl"),
    )

    # validate required apis
    required_roles = {"generator", "qc", "evaluator", "judge", "analyst"}
    missing = required_roles - set(apis.keys())
    if missing:
        raise ValueError(f"experiment.yaml 缺少 api 角色配置: {missing}")

    return ExperimentConfig(
        exp_id=exp_id,
        description=exp.get("description", ""),
        output_dir=output_dir,
        base_dir=base_dir,
        knowledge_sources=ks_list,
        faq_handling=faq,
        target_counts=raw.get("target_counts", {}),
        level_distribution=raw.get("level_distribution") or _derive_level_distribution(raw.get("target_counts", {})),
        question_types=raw.get("question_types", []),
        attack_recipes=raw.get("attack_recipes", {}),
        generation_mode=gen_mode,
        max_iters=raw.get("max_iters", 10),
        max_questions_per_iter=raw.get("max_questions_per_iter", 200),
        hint_policy=hint,
        qc=qc,
        apis=apis,
        api_prices=api_prices,
        logging=logging_cfg,
        monitoring=monitoring,
        export=export,
        wiki_lint_every_n_iters=raw.get("wiki", {}).get("lint_every_n_iters", 0),
        bloom_pilot=bloom_pilot,
    )


def compute_cost(usage_dict: dict, api_prices: dict[str, APIPrice]) -> float:
    """根据 LLMUsage dict 和价格配置计算 cost_usd"""
    role = usage_dict.get("role", "")
    price = api_prices.get(role)
    if price is None:
        return 0.0
    prompt_cost = usage_dict.get("prompt_tokens", 0) * price.input_price_per_1m / 1_000_000
    completion_cost = usage_dict.get("completion_tokens", 0) * price.output_price_per_1m / 1_000_000
    thinking_cost = usage_dict.get("thinking_tokens", 0) * price.thinking_price_per_1m / 1_000_000
    return prompt_cost + completion_cost + thinking_cost
