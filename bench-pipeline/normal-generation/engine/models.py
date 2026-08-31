"""
engine/models.py — CBP Bench v7 所有核心 dataclass
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ─── 一、知识库 ───────────────────────────────────────────────────────────────

class SourceType(str, Enum):
    WIKI = "wiki"
    PLAIN_TEXT = "plain_text"
    JSON_CHUNKS = "json_chunks"
    MARKDOWN_CORPUS = "markdown_corpus"

@dataclass
class KnowledgeChunk:
    chunk_id: str
    source_id: str
    source_type: SourceType
    content: str
    kb_line_range: tuple[int, int]          # (start_line, end_line) 在原文件中的行范围
    section_path: str                        # e.g. "AlipayHK > 收款 > 费率"
    tags: list[str] = field(default_factory=list)
    domain: str = ""
    word_count: int = 0
    prior_score: float = 0.0                 # Step 1 预筛打分（0~1）
    l3_capable: bool = False                 # 是否可构造 L3 场景应用题
    max_bloom_level: Optional[int] = None     # Bloom pilot: chunk 最高可支持 L1-L5
    bloom_flags: dict[str, bool] = field(default_factory=dict)
    question_blueprints: list[dict[str, Any]] = field(default_factory=list)
    # Bloom pilot: prescreen 阶段提出的可审计出题蓝图。
    # 每个 blueprint 应指定 bloom_level、target、required_quotes 等，供 slot 规划和 generator 绑定考点。
    prescreen_status: str = "pending"        # pending / accept / reject
    prescreen_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ─── 二、Slot（题目生成计划单元）───────────────────────────────────────────────

class SlotStatus(str, Enum):
    PENDING = "pending"      # 未生成
    RUNNING = "running"      # 生成中
    DONE = "done"            # 本 slot 已关闭（题目进 bank 且 status=done/reject）
    RETRY = "retry"          # A类 RETRY_SLOT，攻击失效，下轮换配方重做

@dataclass
class Slot:
    slot_id: str
    chunk_id: str
    level: str                               # L0 / L1 / L2B / L3 / L4
    question_type: str                       # MCQ / fill_blank / applied_qa
    attack_patterns: list[str] = field(default_factory=list)
    attack_recipe: str = ""                  # 配方A/B/C/D/F/G
    bloom_level: str = ""                    # Bloom pilot: L1/L2/L3/L4/L5
    bloom_standard_level: str = ""           # Remember/Understand/Apply/Analyze/Evaluate
    attack_enabled: bool = True              # Bloom clean pilot 中为 false
    subtype: str = ""                        # Bloom pilot 可选子类型，如 L3-boundary
    blueprint: dict[str, Any] = field(default_factory=dict)
    status: SlotStatus = SlotStatus.PENDING
    prev_category: Optional[str] = None      # 上轮 V7Category（MEDIUM_L234 重做时有值）
    iter_count: int = 0                      # 已被重做次数
    last_fail_reason: str = ""              # 上轮失败原因（注入下轮 Prompt-B）


# ─── 三、Question（生成结果）────────────────────────────────────────────────────

@dataclass
class Question:
    qid: str
    slot_id: str
    level: str
    question_type: str
    body: str
    answer: str
    explanation: str
    hint: str = ""                           # L2B/L3/L4 必填
    rubrics: list[str] = field(default_factory=list)  # 评分要点（L2B/L3/L4 必填，JSON 数组）
    kb_line_refs: list[int] = field(default_factory=list)   # 答案所在行号
    attack_patterns_used: list[str] = field(default_factory=list)
    thinking: Optional[str] = None           # DeepSeek-R1 等模型的 <think> 内容
    choices: dict[str, str] = field(default_factory=dict)
    source_chunk_ids: list[str] = field(default_factory=list)
    source_quotes: list[str] = field(default_factory=list)
    reference_answer: str = ""
    rubric_items: list[str] = field(default_factory=list)
    bloom_level: str = ""
    bloom_standard_level: str = ""
    base_quality_gates: dict[str, str] = field(default_factory=dict)
    pilot_diagnostic_label: str = ""
    attack_family: Optional[str] = None
    attack_variant: Optional[str] = None
    attack_level: Optional[str] = None
    noise_context: Optional[str] = None
    attack_notes: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ─── 四、V7Category（验证分类结果）────────────────────────────────────────────
# ABCD 四象限分类（适用于 L2B/L3/L4）：
#   A: ctx✓ hint✓ → MEDIUM_L234  （攻击失效但题目 OK，中等难度训练数据）
#   B: ctx✓ hint✗ → RETRY_SLOT   （hint 异常/噪音，下轮换配方重做）
#   C: ctx✗ hint✓ → HARD_L234    （攻击有效，hint 才能解，benchmark 核心）
#   D: ctx✗ hint✗ → HARD_EXTREME （极强攻击成功，模型即使有 hint 也解不了，benchmark 精华）

class V7Category(str, Enum):
    L0_EASY = "L0_EASY"          # L0 闭卷✓ — easy 基础题
    MEDIUM_L1 = "MEDIUM_L1"      # L1 开✓ 闭✗ — SFT 主力
    RETRY_SLOT = "RETRY_SLOT"    # B类: ctx✓ hint✗ — hint 异常/噪音，下轮换配方重做
    MEDIUM_L234 = "MEDIUM_L234"  # A类: ctx✓ hint✓ — 攻击失效但题目 OK，中等难度训练数据
    HARD_L234 = "HARD_L234"      # C类: ctx✗ hint✓ — 攻击有效（context失败+hint通过），benchmark 核心
    HARD_EXTREME = "HARD_EXTREME" # D类: ctx✗ hint✗ — 极强攻击成功（context失败+hint也失败），benchmark 精华
    MISLEADING = "MISLEADING"    # 质量问题（L0闭✗/L1双✗/L1开✗闭✓），reject
    PARAMETRIC_KNOWN = "PARAMETRIC_KNOWN"  # Bloom clean pilot: 闭卷已会
    PARAMETRIC_UNKNOWN = "PARAMETRIC_UNKNOWN"  # Bloom L1: 闭卷未答对
    CONTEXT_RESCUED = "CONTEXT_RESCUED"  # Bloom L2-L5: 闭卷✗ 开卷✓
    REASONING_OR_TASK_GAP = "REASONING_OR_TASK_GAP"  # Bloom L2-L5: 闭卷✗ 开卷✗
    CONTEXT_DEGRADED_OR_JUDGE_ISSUE = "CONTEXT_DEGRADED_OR_JUDGE_ISSUE"  # Bloom L2-L5: 闭卷✓ 开卷✗


# ─── 攻击配方 → 攻击模式 映射 ─────────────────────────────────────────────────
# 用于 slot_planner 填充 slot.attack_patterns，让 gen_L*.jinja2 模板能正确渲染
# 配方名称来自 experiment.yaml attack_recipes，模式代码与 gen 模板中的 if/elif 分支一致
RECIPE_PATTERNS: dict[str, list[str]] = {
    "配方A": ["KA", "KH", "KK"],         # 条件资格（L2B/L3）：语义陷阱+规则冲突+双重混淆
    "配方B": ["KB", "KI", "KJ"],         # 知识链（L4）：概念反转+多步推断+资格链
    "配方C": ["KB", "KA", "KH"],         # 先验反转（L3）：概念反转+语义陷阱+规则冲突
    "配方D": ["KA", "KE", "KK"],         # 精确事实（L2B）：语义陷阱+表面相似+双重混淆
    "配方F": ["KD", "KI"],               # 时效边界（L3）：范围边界+多步推断
    "配方G": ["KH", "KB"],               # 拒绝后处理（L3）：规则冲突+概念反转
    # ── v2 新配方（基于 r3 实验数据分析，KA/KH/KB/KI 是最高频有效模式）────────────
    "配方H": ["KA", "KB", "KH", "KI"],  # 四重认知负荷（L3/L4）：语义陷阱+概念反转+规则冲突+多步推断
    "配方E": ["KA", "KH", "KJ", "KK"],  # 资格冲突链（L2B/L3）：语义陷阱+规则冲突+资格链+双重混淆
}

# ── 曾用名向后兼容（仅 bank 读取时使用，不再写入）────────────────────────────────
_LEGACY_V7_CATEGORY_MAP = {
    "HARD_RESISTANT": "HARD_EXTREME",  # 旧 HARD_RESISTANT（ctx✗ hint✗）→ 新 HARD_EXTREME
    "HARD_L1": "MISLEADING",           # 非常早期的旧名称
    "MEDIUM_EASY": "MEDIUM_L234",      # 旧 MEDIUM_EASY → MEDIUM_L234
}

# status 写入 bank.jsonl
CATEGORY_STATUS = {
    V7Category.L0_EASY: "done",
    V7Category.MEDIUM_L1: "done",
    V7Category.RETRY_SLOT: "retry",    # B类：ctx✓ hint✗，hint 异常；slot 仍需重试换配方
    V7Category.MEDIUM_L234: "done",    # A类：ctx✓ hint✓，攻击失效但题目 OK，中等难度训练数据
    V7Category.HARD_L234: "done",      # C类：攻击有效，benchmark 核心
    V7Category.HARD_EXTREME: "done",   # D类：极强攻击成功，benchmark 精华
    V7Category.MISLEADING: "reject",
    V7Category.PARAMETRIC_KNOWN: "done",
    V7Category.PARAMETRIC_UNKNOWN: "done",
    V7Category.CONTEXT_RESCUED: "done",
    V7Category.REASONING_OR_TASK_GAP: "done",
    V7Category.CONTEXT_DEGRADED_OR_JUDGE_ISSUE: "done",
}


# ─── 五、评测结果 ────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    mode: str           # open / closed / hint / context
    score: float        # 0 or 1（或 judge 给的 0~2）
    model_answer: str   # 模型的回答原文
    judge_reason: str = ""
    thinking: Optional[str] = None  # 模型作答时的 reasoning trace（若启用）


# ─── 六、成本追踪 ─────────────────────────────────────────────────────────────

@dataclass
class LLMUsage:
    model: str
    role: str                               # generator / qc / evaluator / judge / analyst
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0               # DeepSeek-R1 reasoning_tokens
    prompt_chars: int = 0
    completion_chars: int = 0
    cost_usd: float = 0.0

@dataclass
class CostSummary:
    qid: str
    step3_usage: Optional[LLMUsage] = None
    step4_usage: Optional[LLMUsage] = None
    step5_usages: list[LLMUsage] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_chars: int = 0

    def compute_total(self) -> None:
        usages = []
        if self.step3_usage:
            usages.append(self.step3_usage)
        if self.step4_usage:
            usages.append(self.step4_usage)
        usages.extend(self.step5_usages)
        self.total_cost_usd = sum(u.cost_usd for u in usages)
        self.total_chars = sum(u.prompt_chars + u.completion_chars for u in usages)


# ─── 七、BankEntry（最终 bank 条目）─────────────────────────────────────────

@dataclass
class BankEntry:
    qid: str
    v7_category: V7Category
    status: str                              # done / pending / reject
    question: Question
    context: str = ""                        # 题目所依据的原始 KB 文本
    open_result: Optional[EvalResult] = None    # L1 开卷结果
    closed_result: Optional[EvalResult] = None  # L0/L1 闭卷结果
    context_result: Optional[EvalResult] = None # L234 context-only 结果（mode='context'）
    hint_result: Optional[EvalResult] = None
    gen_thinking: Optional[str] = None      # 保留生成阶段 thinking，供 SFT 组装
    cost_summary: Optional[CostSummary] = None
    iter_created: int = 0                    # 哪轮创建
    pilot_diagnostic_label: str = ""
    base_quality_gates: dict[str, str] = field(default_factory=dict)


# ─── 八、迭代摘要（Step 7 输出）──────────────────────────────────────────────

@dataclass
class PatternStat:
    level: str
    domain: str
    recipe: str
    count: int = 0
    hard_count: int = 0
    easy_count: int = 0

    @property
    def hard_rate(self) -> float:
        return self.hard_count / self.count if self.count > 0 else 0.0

@dataclass
class IterSummary:
    iter_num: int
    pattern_stats: list[PatternStat] = field(default_factory=list)
    iter_lessons: str = ""                   # LLM 生成的经验总结（≤300 字）
    next_iter_recommendations: list[dict] = field(default_factory=list)
    bank_snapshot: dict[str, int] = field(default_factory=dict)   # V7Category → count
    cost_usd: float = 0.0
