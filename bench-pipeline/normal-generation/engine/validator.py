"""
engine/validator.py — Step 5: 双轨验证，三种流程

流程：
  L0: validate_L0  → 只做闭卷评测 → L0_EASY（pass） or MISLEADING（fail）
  L1: validate_L1  → 开卷 + 闭卷  → MEDIUM_L1 / MISLEADING
  L234: validate_L234 → context_only(open) + context+hint → MEDIUM_L234 / HARD_L234

分类标准：
MEDIUM_L234: ctx✓ hint✓ — 攻击失效但题目 OK，中等难度训练数据
  HARD_L234:   ctx✗ hint✓ — 攻击有效，benchmark 核心
  HARD_EXTREME: ctx✗ hint✗ — 极强，benchmark 精华

judge 评分：调用 judge 角色，打分 0/1/2，≥1 视为正确（pass）

append-only 写入 iter{N}/step5_validation.jsonl
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .config_loader import ExperimentConfig
from .evidence_pack import materialize_question_context
from .llm_client import LLMClient
from .models import EvalResult, KnowledgeChunk, LLMUsage, Question, V7Category

logger = logging.getLogger(__name__)

_TEMPLATE_DIR = Path(__file__).parent.parent / "config" / "prompts"
_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    undefined=StrictUndefined,
    autoescape=False,
)

# 评分阈值：judge 打分 ≥ PASS_THRESHOLD 视为正确
_PASS_THRESHOLD = 1
_BLOOM_FULL_SCORE_THRESHOLD = 2


# ─── 数据结构 ─────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    qid: str
    level: str
    v7_category: V7Category
    open_result: Optional[EvalResult] = None    # L1 开卷结果
    closed_result: Optional[EvalResult] = None  # L0/L1 闭卷结果
    context_result: Optional[EvalResult] = None # L234 context-only 结果（mode='context'）
    hint_result: Optional[EvalResult] = None    # L234 context+hint 结果
    usages: list[LLMUsage] = field(default_factory=list)
    pilot_diagnostic_label: str = ""
    bloom_level: str = ""
    bloom_standard_level: str = ""


# ─── Prompt 构建 ──────────────────────────────────────────────────────────────

def _build_eval_messages(
    template_name: str,
    question: Question,
    chunk: KnowledgeChunk,
) -> list[dict]:
    template = _jinja_env.get_template(template_name)
    user_content = template.render(
        question_type=question.question_type,
        body=question.body,
        content=chunk.content,
        hint=question.hint,
    )
    return [
        {"role": "system", "content": "你是金融专业考试答题者，请按要求简洁作答。"},
        {"role": "user",   "content": user_content},
    ]


def _build_judge_messages(question: Question, model_answer: str) -> list[dict]:
    template = _jinja_env.get_template("judge.jinja2")
    metadata = getattr(question, "metadata", {}) or {}
    user_content = template.render(
        question_type=question.question_type,
        body=question.body,
        answer=question.answer,
        explanation=question.explanation,
        model_answer=model_answer,
        level=question.level,
        bloom_level=getattr(question, "bloom_level", "") or "",
        bloom_standard_level=getattr(question, "bloom_standard_level", "") or "",
        rubrics=getattr(question, "rubrics", None) or [],
        difficulty_mechanism=metadata.get("difficulty_mechanism", ""),
        required_evidence=metadata.get("required_evidence", []) or [],
    )
    return [
        {"role": "system", "content": "你是严格的金融专业考试评卷专家，请客观评分。"},
        {"role": "user",   "content": user_content},
    ]


# ─── Judge 评分 ───────────────────────────────────────────────────────────────

def _parse_judge_response(text: str) -> tuple[int, str]:
    """从 judge LLM 输出中解析 score 和 reason。"""
    # 先剥离 <think>...</think> 块，避免 reasoning 内容中的临时数字干扰解析
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean, re.DOTALL)
    raw = md_match.group(1) if md_match else clean.strip()
    try:
        data = json.loads(raw if raw.startswith("{") else re.search(r"\{.*\}", raw, re.DOTALL).group(0))
        return int(data.get("score", 0)), data.get("reason", "")
    except Exception:
        # fallback: 尝试在清理后的文本中找 0/1/2 分字样
        m = re.search(r"(?<!\d)([012])(?:分|/2|\s|$|[^\d])", clean)
        if m:
            return int(m.group(1)), "parse_fallback"
        # 再试：找孤立的数字
        m2 = re.search(r"[^\d]([012])[^\d]|^([012])$", clean)
        if m2:
            return (int((m2.group(1) or m2.group(2)))), "parse_fallback"
        # 完全无法解析（通常是输出被截断）：返回 -1 作为哨兵值，避免误判 0 分
        return -1, "parse_error:no_score_found"


async def _judge(
    question: Question,
    model_answer: str,
    llm: LLMClient,
) -> tuple[int, str, LLMUsage]:
    """调用 judge 角色，返回 (score, reason, usage)。

    parse 失败（score=-1）时自动重试一次，重试仍失败则记录 judge_error 并返回 0
    以避免因解析问题导致题目被错误分类为 HARD_EXTREME。
    """
    messages = _build_judge_messages(question, model_answer)
    content, usage = await llm.chat(role="judge", messages=messages)
    score, reason = _parse_judge_response(content)

    if score == -1:
        # 解析失败（通常是输出截断），重试一次
        logger.warning(f"[judge] parse failed for qid={getattr(question,'qid','?')}, retrying...")
        content2, usage2 = await llm.chat(role="judge", messages=messages)
        score2, reason2 = _parse_judge_response(content2)
        if score2 != -1:
            # 合并 usage
            from .models import LLMUsage as _U
            merged = LLMUsage(
                model=usage.model, role=usage.role,
                prompt_tokens=usage.prompt_tokens + usage2.prompt_tokens,
                completion_tokens=usage.completion_tokens + usage2.completion_tokens,
                thinking_tokens=usage.thinking_tokens + usage2.thinking_tokens,
                prompt_chars=usage.prompt_chars,
                completion_chars=usage2.completion_chars,
                cost_usd=usage.cost_usd + usage2.cost_usd,
            )
            return score2, reason2, merged
        # 重试仍失败：返回 0 + 明确的错误标记，不让 -1 流入分类逻辑
        logger.error(f"[judge] parse failed after retry for qid={getattr(question,'qid','?')}, defaulting to score=0")
        score, reason = 0, "judge_error:parse_failed_after_retry"

    return score, reason, usage


# ─── 单次评测 ─────────────────────────────────────────────────────────────────

async def _eval_once(
    template_name: str,
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
    eval_role: str = "evaluator",
    extract_thinking: bool = False,
) -> tuple[EvalResult, LLMUsage, LLMUsage]:
    """
    执行一次评测：
    1. 用 eval_role 让模型作答（可选 extract_thinking）
    2. 用 judge 角色评分

    Returns:
        (EvalResult, eval_usage, judge_usage)
    """
    messages = _build_eval_messages(template_name, question, chunk)
    api_cfg = llm.config.apis.get(eval_role)
    provider = (getattr(api_cfg, "provider", "") or "").lower()
    model_name = (getattr(api_cfg, "model", "") or "").lower()
    # The evaluator is the model under test. For Qwen-family evaluators, forcing
    # thinking mode changes the tested behavior and can produce empty final
    # content on vLLM-style UCloud endpoints. Judge only needs the final answer.
    effective_extract_thinking = extract_thinking and not (
        eval_role == "evaluator" and ("qwen" in provider or "qwen" in model_name)
    )
    if effective_extract_thinking:
        eval_response = await llm.chat(
            role=eval_role, messages=messages, extract_thinking=True
        )
        if len(eval_response) == 3:
            model_answer, thinking, eval_usage = eval_response
        elif len(eval_response) == 2:
            model_answer, eval_usage = eval_response
            thinking = None
        else:
            raise ValueError(f"Unexpected evaluator response shape: {len(eval_response)}")
    else:
        model_answer, eval_usage = await llm.chat(role=eval_role, messages=messages)
        thinking = None
    score, reason, judge_usage = await _judge(question, model_answer, llm)

    mode_map = {
        "eval_open.jinja2":   "open",
        "eval_closed.jinja2": "closed",
        "eval_hint.jinja2":   "hint",
    }
    return (
        EvalResult(
            mode=mode_map.get(template_name, template_name),
            score=float(score),
            model_answer=model_answer,
            judge_reason=reason,
            thinking=thinking,
        ),
        eval_usage,
        judge_usage,
    )


# ─── 三种验证流程 ─────────────────────────────────────────────────────────────

async def validate_L0(
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
) -> ValidationResult:
    """
    L0 仅做闭卷评测（无材料）。
    - 闭卷✓ → L0_EASY
    - 闭卷✗ → MISLEADING（L0 题应在无context下可答，吵了说明题目质量有问题）
    """
    closed_res, eval_u, judge_u = await _eval_once("eval_closed.jinja2", question, chunk, llm, extract_thinking=True)
    category = V7Category.L0_EASY if closed_res.score >= _PASS_THRESHOLD else V7Category.MISLEADING

    return ValidationResult(
        qid=question.qid,
        level=question.level,
        v7_category=category,
        closed_result=closed_res,
        usages=[eval_u, judge_u],
    )


async def validate_L1(
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
) -> ValidationResult:
    """
    L1 双轨：开卷 + 闭卷（并行）。
    - 开✓ 闭✗ → MEDIUM_L1  （SFT 主力）
    - 开✗ 闭✗ → MISLEADING  （质量问题：有材料也不能答）
    - 开✗ 闭✓ → MISLEADING  （质量警告：逻辑矛盾）
    - 开✓ 闭✓ → L0_EASY    （退化为 L0，题太简单）
    """
    open_task  = asyncio.create_task(_eval_once("eval_open.jinja2",   question, chunk, llm, extract_thinking=True))
    closed_task = asyncio.create_task(_eval_once("eval_closed.jinja2", question, chunk, llm, extract_thinking=True))

    open_res, o_eu, o_ju = await open_task
    closed_res, c_eu, c_ju = await closed_task

    open_pass   = open_res.score >= _PASS_THRESHOLD
    closed_pass = closed_res.score >= _PASS_THRESHOLD

    if open_pass and not closed_pass:
        category = V7Category.MEDIUM_L1
    elif open_pass and closed_pass:
        category = V7Category.L0_EASY   # 退化为 L0
    elif not open_pass and closed_pass:
        category = V7Category.MISLEADING
    else:  # both fail
        category = V7Category.MISLEADING

    return ValidationResult(
        qid=question.qid,
        level=question.level,
        v7_category=category,
        open_result=open_res,
        closed_result=closed_res,
        usages=[o_eu, o_ju, c_eu, c_ju],
    )


async def validate_L234(
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
) -> ValidationResult:
    """
    L2B/L3/L4 双轨：context_only(open) + context+hint（并行）。

    ABCD 四象限分类（ctx = open 通过, hint = hint 通过）：
      A: ctx✓ hint✓ → RETRY_SLOT   — 攻击失效，下轮换配方重做
      B: ctx✓ hint✗ → MEDIUM_L234  — 开卷可解，保存为训练数据
      C: ctx✗ hint✓ → HARD_L234    — 攻击有效，hint 才能解，benchmark 核心
      D: ctx✗ hint✗ → HARD_EXTREME — 极强攻击成功，context 失败 + hint 也失败，benchmark 精华
    """
    open_task = asyncio.create_task(_eval_once("eval_open.jinja2",  question, chunk, llm, extract_thinking=True))
    hint_task = asyncio.create_task(_eval_once("eval_hint.jinja2",  question, chunk, llm, extract_thinking=True))

    open_res, o_eu, o_ju = await open_task
    hint_res, h_eu, h_ju = await hint_task

    # L234 的 open 评测实际上是 context-only，重命名 mode 以示区分
    open_res.mode = "context"

    ctx_pass  = open_res.score >= _PASS_THRESHOLD
    hint_pass = hint_res.score >= _PASS_THRESHOLD

    # 四象限 ABCD 分类
    if ctx_pass and hint_pass:
        category = V7Category.MEDIUM_L234     # A: 攻击失效但题目质量 OK，中等难度训练数据
    elif ctx_pass and not hint_pass:
        category = V7Category.RETRY_SLOT      # B: hint 异常/噪音, slot 重做
    elif not ctx_pass and hint_pass:
        category = V7Category.HARD_L234       # C: 攻击有效，benchmark 核心
    else:
        category = V7Category.HARD_EXTREME    # D: 极强攻击，benchmark 精华

    return ValidationResult(
        qid=question.qid,
        level=question.level,
        v7_category=category,
        context_result=open_res,   # 用 context_result 字段存 L234 context-only 结果
        hint_result=hint_res,
        usages=[o_eu, o_ju, h_eu, h_ju],
    )


async def validate_bloom_clean(
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
) -> ValidationResult:
    """
    Bloom clean pilot 验证：
      - L1 Remember: closed only
      - L2-L5: closed + clean open context
    """
    bloom_level = getattr(question, "bloom_level", "") or question.level
    bloom_standard_level = getattr(question, "bloom_standard_level", "") or ""

    if bloom_level == "L1":
        closed_res, c_eu, c_ju = await _eval_once(
            "eval_closed.jinja2", question, chunk, llm, extract_thinking=True
        )
        # Bloom clean 的 PARAMETRIC_KNOWN 应表示闭卷已经完整答对。
        # 部分命中不能算“模型已会”，否则会把 context precision gain
        # 错标成 parametric known。
        closed_pass = closed_res.score >= _BLOOM_FULL_SCORE_THRESHOLD
        category = V7Category.PARAMETRIC_KNOWN if closed_pass else V7Category.PARAMETRIC_UNKNOWN
        return ValidationResult(
            qid=question.qid,
            level=question.level,
            v7_category=category,
            closed_result=closed_res,
            usages=[c_eu, c_ju],
            pilot_diagnostic_label=category.value,
            bloom_level=bloom_level,
            bloom_standard_level=bloom_standard_level,
        )

    open_pack, closed_pack = await asyncio.gather(
        _eval_once("eval_open.jinja2", question, chunk, llm, extract_thinking=True),
        _eval_once("eval_closed.jinja2", question, chunk, llm, extract_thinking=True),
        return_exceptions=True,
    )
    errors = [err for err in (open_pack, closed_pack) if isinstance(err, Exception)]
    if errors:
        raise RuntimeError("; ".join(str(err) for err in errors))

    open_res, o_eu, o_ju = open_pack
    closed_res, c_eu, c_ju = closed_pack

    open_pass = open_res.score >= _BLOOM_FULL_SCORE_THRESHOLD
    closed_pass = closed_res.score >= _BLOOM_FULL_SCORE_THRESHOLD

    if closed_pass and open_pass:
        category = V7Category.PARAMETRIC_KNOWN
    elif not closed_pass and open_pass:
        category = V7Category.CONTEXT_RESCUED
    elif not closed_pass and not open_pass:
        category = V7Category.REASONING_OR_TASK_GAP
    else:
        category = V7Category.CONTEXT_DEGRADED_OR_JUDGE_ISSUE

    return ValidationResult(
        qid=question.qid,
        level=question.level,
        v7_category=category,
        open_result=open_res,
        closed_result=closed_res,
        usages=[o_eu, o_ju, c_eu, c_ju],
        pilot_diagnostic_label=category.value,
        bloom_level=bloom_level,
        bloom_standard_level=bloom_standard_level,
    )


# ─── 统一入口 ─────────────────────────────────────────────────────────────────

async def validate_question(
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
) -> ValidationResult:
    """根据 question.level 路由到正确的验证流程。"""
    if getattr(question, "bloom_level", ""):
        return await validate_bloom_clean(question, chunk, llm)

    level = question.level
    if level == "L0":
        return await validate_L0(question, chunk, llm)
    elif level == "L1":
        return await validate_L1(question, chunk, llm)
    elif level in ("L2B", "L3", "L4"):
        return await validate_L234(question, chunk, llm)
    else:
        raise ValueError(f"Unknown level: {level!r}")


# ─── 批量验证（带 resume）────────────────────────────────────────────────────

async def run_validator(
    questions: list[Question],
    chunks_by_id: dict[str, KnowledgeChunk],
    config: ExperimentConfig,
    llm: LLMClient,
    iter_num: int,
    output_dir: Path,
    slot_to_chunk_id: Optional[dict[str, str]] = None,
) -> list[ValidationResult]:
    """
    批量验证，支持 resume（跳过已在 step5_validation.jsonl 中的 qid）。
    """
    jsonl_path = output_dir / "step5_validation.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resume
    completed_qids: set[str] = set()
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line.strip())
                    if "qid" in rec:
                        completed_qids.add(rec["qid"])
                except json.JSONDecodeError:
                    pass
        if completed_qids:
            logger.info(f"[iter{iter_num}][Validator] Resuming: {len(completed_qids)} qid(s) already done")

    pending = [q for q in questions if q.qid not in completed_qids]
    logger.info(f"[iter{iter_num}][Validator] Validating {len(pending)}/{len(questions)} questions")

    results: list[ValidationResult] = []
    error_path = output_dir / "step5_validation_errors.jsonl"

    async def _val_one(q: Question) -> None:
        # 查找对应的 chunk（优先用 slot_to_chunk_id 映射）
        chunk = None
        if slot_to_chunk_id is not None:
            cid = slot_to_chunk_id.get(q.slot_id)
            if cid:
                chunk = chunks_by_id.get(cid)
        if chunk is None:
            for cid, c in chunks_by_id.items():
                if cid in q.slot_id:
                    chunk = c
                    break
        if chunk is None:
            # 用第一个可用 chunk 作为 fallback（记录警告）
            logger.warning(f"[Validator] Chunk not found for qid={q.qid}, using fallback")
            if chunks_by_id:
                chunk = next(iter(chunks_by_id.values()))
            else:
                from .models import SourceType
                chunk = KnowledgeChunk(
                    chunk_id="unknown", source_id="unknown",
                    source_type=SourceType.PLAIN_TEXT,
                    content="[内容不可用]", kb_line_range=(0, 0),
                    section_path="unknown",
                )
        else:
            chunk = materialize_question_context(q, chunks_by_id, slot_to_chunk_id) or chunk

        try:
            vr = await validate_question(q, chunk, llm)
        except Exception as e:
            logger.error(f"[Validator] Exception for qid={q.qid}: {e}")
            with open(error_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "qid": q.qid,
                    "level": q.level,
                    "bloom_level": getattr(q, "bloom_level", "") or "",
                    "bloom_standard_level": getattr(q, "bloom_standard_level", "") or "",
                    "error": str(e),
                    "retry": "safe_to_rerun_validator; this qid was not written to step5_validation.jsonl",
                }, ensure_ascii=False) + "\n")
            return

        results.append(vr)

        # Append-only 写 jsonl
        record = {
            "qid": vr.qid,
            "level": vr.level,
            "v7_category": vr.v7_category.value,
            "pilot_diagnostic_label": vr.pilot_diagnostic_label,
            "bloom_level": vr.bloom_level,
            "bloom_standard_level": vr.bloom_standard_level,
            "open_score": vr.open_result.score if vr.open_result else None,
            "open_model_answer": vr.open_result.model_answer if vr.open_result else None,
            "open_judge_reason": vr.open_result.judge_reason if vr.open_result else None,
            "closed_score": vr.closed_result.score if vr.closed_result else None,
            "closed_model_answer": vr.closed_result.model_answer if vr.closed_result else None,
            "closed_judge_reason": vr.closed_result.judge_reason if vr.closed_result else None,
            "hint_score": vr.hint_result.score if vr.hint_result else None,
            "hint_model_answer": vr.hint_result.model_answer if vr.hint_result else None,
            "hint_judge_reason": vr.hint_result.judge_reason if vr.hint_result else None,
        }
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    await asyncio.gather(*[_val_one(q) for q in pending])

    logger.info(
        f"[iter{iter_num}][Validator] Done: {len(results)} validated. "
        f"Categories: { {c.value: sum(1 for r in results if r.v7_category == c) for c in V7Category} }"
    )
    return results
