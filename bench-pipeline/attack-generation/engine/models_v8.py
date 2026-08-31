"""
engine/models_v8.py — CBP Bench v8 核心数据模型

V8 从 V7 bank.jsonl 的 CONTEXT_RESCUED 条目出发，
通过攻击手段迭代生成更难的题目，直到答题模型无法回答。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional


# ─── 一、基础题目（来自 V7 bank.jsonl） ─────────────────────────────────────

@dataclass
class BaseQuestion:
    """一道从 V7 bank.jsonl 提取的 CONTEXT_RESCUED 题目"""
    qid: str
    bloom_level: str            # L2/L3/L4/L5
    bloom_standard_level: str   # Understand/Apply/Analyze/Evaluate
    question_type: str          # open_qa / MCQ
    body: str                   # 题干
    answer: str                 # 标准答案
    reference_answer: str       # 参考答案（同 answer）
    explanation: str            # 解析
    rubrics: list[str]          # 评分要点
    source_quotes: list[str]    # 来源引用
    source_chunk_ids: list[str] # chunk id 列表
    context: str                # 知识材料（原始 context 字段）
    choices: dict = field(default_factory=dict)  # MCQ 选项
    hint: str = ""
    metadata: dict = field(default_factory=dict)
    orig_v7_category: str = "CONTEXT_RESCUED"


# ─── 二、攻击 Slot（攻击计划单元）──────────────────────────────────────────

@dataclass
class AttackSlot:
    """一个攻击生成计划单元：从一道基础题派生一道更难的变体"""
    slot_id: str
    base_qid: str               # 对应 BaseQuestion.qid
    bloom_level: str            # L2/L3/L4/L5
    attack_codes: list[str]     # 本次组合使用的攻击模式代码，如 ["A", "H"]
    iter_num: int               # 当前迭代轮次
    prev_lessons: list[str]     # 此 context 前几轮的出题经验
    status: str = "pending"     # pending / done / failed


# ─── 三、强化题目（LLM 生成结果）──────────────────────────────────────────

@dataclass
class HardenedQuestion:
    """V8 生成的强化题目"""
    qid: str
    base_qid: str
    slot_id: str
    bloom_level: str
    bloom_standard_level: str
    question_type: str
    attack_codes: list[str]     # 使用的攻击模式代码列表
    body: str                   # 题干
    answer: str                 # 标准答案
    reference_answer: str
    explanation: str
    rubrics: list[str]
    source_quotes: list[str]
    source_chunk_ids: list[str]  # 继承自 BaseQuestion（用作 context_id 键）
    context: str                # 来自 BaseQuestion 的原始 context（用于 context 模式验证）
    gen_thinking: Optional[str] = None
    iter_num: int = 0


# ─── 四、答题结果 ──────────────────────────────────────────────────────────

@dataclass
class AnswerResult:
    """答题模型的作答结果"""
    qid: str
    base_qid: str
    mode: str                   # closed（无材料）/ context（有材料）
    model_answer: str
    thinking: Optional[str] = None


# ─── 五、Judge 评估结果 ──────────────────────────────────────────────────

@dataclass
class JudgeResult:
    """Judge 对【题目质量】与【开卷答题情况】的综合评估（v8 仅评估开卷）"""
    qid: str
    base_qid: str
    attack_codes: list[str]
    bloom_level: str

    # 题目质量评分（0/1/2）
    question_score: int
    question_reason: str
    question_valid: bool        # score >= 1

    # 答题模型开卷评分（0/1/2）
    context_score: int
    context_reason: str
    context_correct: bool       # score >= 1

    # 综合分类（三分类）
    attack_effective: bool = False  # question_valid AND NOT context_correct
    v8_category: str = ""           # HARD_CASE / TOO_EASY / BAD_QUESTION


# ─── 六、进化 Lesson ──────────────────────────────────────────────────────

@dataclass
class LessonEntry:
    """针对某个 context 的本轮出题经验"""
    context_id: str             # source_chunk_ids[0]
    iter_num: int
    attack_codes: list[str]     # 本轮尝试的攻击模式
    effective: bool             # 攻击是否有效
    qid: str                    # 对应 HardenedQuestion.qid
    lesson_text: str            # LLM 总结的经验文本


@dataclass
class EmergenceEntry:
    """Evolver 从 HARD_CASE 中挖掘出的新攻击模式"""
    emerge_id: str              # EMERGED_{iter}_{seq}
    name: str
    name_zh: str
    mechanism: str
    construction: str
    bloom_levels: list[str]     # 适用层级
    source_qid: str             # 来源 HardenedQuestion.qid
    source_context_id: str
    iter_discovered: int
    bloom_level_discovered: str
    confidence: str = "medium"  # high / medium / low


@dataclass
class FailureAnalysis:
    """攻击无效或题目质量问题的失败分析"""
    qid: str
    attack_codes: list[str]
    v8_category: str            # TOO_EASY or BAD_QUESTION
    failure_reason: str         # 模型为什么没上当
    attack_defect: str          # 攻击方式的具体缺陷
    improvement: str            # 下轮改进建议


# ─── 七、攻击池（跨迭代持久化）──────────────────────────────────────────────

@dataclass
class AttackPoolEntry:
    """单个攻击模式的统计"""
    attempts: int = 0
    hits: int = 0               # 攻击有效次数（hard case 产出）
    rate: float = 0.0           # hits / attempts

    def update(self, effective: bool) -> None:
        self.attempts += 1
        if effective:
            self.hits += 1
        self.rate = self.hits / self.attempts if self.attempts else 0.0


@dataclass
class AttackPool:
    """各 Bloom 层级的攻击模式统计 + 各 context 的历史经验"""
    # pool[bloom_level][attack_code] = AttackPoolEntry
    pool: dict[str, dict[str, AttackPoolEntry]] = field(default_factory=dict)
    # lessons_by_context[context_id] = [lesson_text, ...]
    lessons_by_context: dict[str, list[str]] = field(default_factory=dict)
    # failure_analyses_by_context[context_id] = [FailureAnalysis.as_dict, ...]
    failure_analyses_by_context: dict[str, list[dict]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "pool": {
                lvl: {
                    code: {"attempts": e.attempts, "hits": e.hits, "rate": e.rate}
                    for code, e in codes.items()
                }
                for lvl, codes in self.pool.items()
            },
            "lessons_by_context": self.lessons_by_context,
            "failure_analyses_by_context": self.failure_analyses_by_context,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AttackPool":
        pool = {}
        for lvl, codes in data.get("pool", {}).items():
            pool[lvl] = {}
            for code, stats in codes.items():
                pool[lvl][code] = AttackPoolEntry(
                    attempts=stats.get("attempts", 0),
                    hits=stats.get("hits", 0),
                    rate=stats.get("rate", 0.0),
                )
        return cls(
            pool=pool,
            lessons_by_context=data.get("lessons_by_context", {}),
            failure_analyses_by_context=data.get("failure_analyses_by_context", {}),
        )


# ─── 八、LLM 用量（复用 V7 结构）────────────────────────────────────────────

@dataclass
class LLMUsage:
    model: str
    role: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    prompt_chars: int = 0
    completion_chars: int = 0
    cost_usd: float = 0.0


# ─── 九、BankEntry（V8 最终入库条目）─────────────────────────────────────────

@dataclass
class V8BankEntry:
    """写入 bank.jsonl 的最终条目"""
    qid: str
    base_qid: str
    v8_category: str            # HARD_CASE / TOO_EASY / BAD_QUESTION
    bloom_level: str
    bloom_standard_level: str
    question_type: str
    attack_codes: list[str]
    body: str
    answer: str
    reference_answer: str
    explanation: str
    rubrics: list[str]
    source_quotes: list[str]
    source_chunk_ids: list[str]
    context: str
    iter_created: int
    # 评估结果（仅开卷）
    question_score: int
    context_score: int
    context_correct: bool
    attack_effective: bool
    # LLM thinking
    gen_thinking: Optional[str] = None
    metadata: dict = field(default_factory=dict)
