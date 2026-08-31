#!/usr/bin/env python3
"""Pass@1 evaluation for the integrated CBP benchmark datasets.

Default setup:
- Answer model: Qwen3.5-9B via Alibaba Cloud Bailian/DashScope.
- Judge model: self-hosted DeepSeek V4 Flash, OpenAI-compatible endpoint.
- Concurrency: 16.

The script writes durable per-split JSONL results and Markdown reports. It is
intentionally pass@1 only: one model answer per item, and open-QA correctness
requires every rubric item to pass.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import httpx
from openai import AsyncOpenAI
from tqdm import tqdm

try:
    from google import genai as google_genai
    from google.genai import types as google_genai_types
except Exception:  # pragma: no cover - optional dependency
    google_genai = None
    google_genai_types = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
DEFAULT_DATASET_ROOT = REPO_ROOT / "dataset"
DEFAULT_OUTPUT_ROOT = DEFAULT_DATASET_ROOT / "eval_runs"
DEFAULT_SPLITS = ("attack", "L1-normal", "L2-L5-normal")
DEFAULT_EVAL_TASKS = (
    ("attack", "open"),
    ("L1-normal", "closed"),
    ("L1-normal", "open"),
    ("L2-L5-normal", "open"),
    ("L2-L5-normal", "closed"),
)
BOOK_MODES = ("open", "closed")

DEFAULT_GEN_MODEL = "qwen3.5-9b"
DEFAULT_GEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_JUDGE_MODEL = "deepseek-v4-flash"
DEFAULT_JUDGE_BASE_URL = "https://api.deepseek.com"

logger = logging.getLogger("cbp_eval_pass1")


@dataclass(frozen=True)
class ApiConfig:
    model: str
    base_url: str
    api_key: str
    timeout: float
    disable_thinking: bool = False
    enable_thinking: bool = False


@dataclass(frozen=True)
class GenConfig(ApiConfig):
    provider: str = "openai"


@dataclass(frozen=True)
class LLMCallResult:
    text: str
    finish_reason: str = ""
    usage: Optional[Dict[str, Any]] = None
    response_model: str = ""
    error: str = ""


class AsyncRateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._lock = asyncio.Lock()
        self._last_call_at = 0.0

    async def wait(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait_for = self._last_call_at + self.min_interval_seconds - now
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last_call_at = time.monotonic()


class FatalProviderError(RuntimeError):
    """Provider-side failure that would make subsequent results invalid."""


def is_fatal_provider_error(exc: Exception) -> bool:
    text = str(exc).lower()
    fatal_markers = (
        "key limit exceeded",
        "monthly limit",
        "quota exceeded",
        "insufficient_quota",
        "billing",
        "arrearage",
        "access denied",
        "good standing",
        "resource_exhausted",
        "not available in your region",
    )
    return any(marker in text for marker in fatal_markers)


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def redact(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "***"
    return value[:4] + "***" + value[-4:]


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=False)


def jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if hasattr(obj, "model_dump"):
        try:
            return jsonable(obj.model_dump())
        except Exception:
            pass
    if hasattr(obj, "dict"):
        try:
            return jsonable(obj.dict())
        except Exception:
            pass
    return str(obj)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{lineno}: {exc}") from exc
    return rows


def label_of(item: Dict[str, Any]) -> str:
    return (
        item.get("final_category")
        or item.get("pilot_diagnostic_label")
        or item.get("v7_category")
        or item.get("v8_category")
        or item.get("attack_eval_label")
        or item.get("attack_label")
        or "NA"
    )


def level_of(item: Dict[str, Any]) -> str:
    return item.get("bloom_level") or item.get("level") or "NA"


def normalize_rubrics(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
        lines = [re.sub(r"^[-*0-9.、\s]+", "", x).strip() for x in stripped.splitlines()]
        return [x for x in lines if x]
    return [str(value).strip()]


def build_mcq_prompt(item: Dict[str, Any], use_context: bool = False) -> str:
    body = str(item.get("body", "")).strip()
    choices = item.get("choices") or {}
    choice_lines = []
    if isinstance(choices, dict) and choices and not all(f"{k}." in body for k in choices):
        for key in ("A", "B", "C", "D"):
            if key in choices:
                choice_lines.append(f"{key}. {choices[key]}")

    context_block = ""
    if use_context and item.get("context"):
        context_block = f"\n\n参考材料：\n{item['context']}\n"

    choices_text = ("\n" + "\n".join(choice_lines)) if choice_lines else ""
    return (
        "你是一位支付、清算与跨境金融领域的评测对象。\n"
        "请回答下面的单项选择题。只输出一个选项字母 A、B、C 或 D，不要解释。"
        f"{context_block}\n\n题目：\n{body}{choices_text}"
    )


def build_open_prompt(item: Dict[str, Any], *, use_context: bool = True) -> str:
    context = str(item.get("context", "")).strip()
    body = str(item.get("body", "")).strip()
    if not use_context:
        return (
            "你是一位支付、清算与跨境金融领域的评测对象。\n"
            "你不会收到参考材料。请仅基于你已有的知识和推理回答下面的问题；"
            "不要声称看到了未提供的材料，不要编造引用来源。\n\n"
            "问题：\n"
            f"{body}\n\n"
            "请给出直接、完整的答案。"
        )
    return (
        "你是一位支付、清算与跨境金融领域的评测对象。\n"
        "请严格依据给定参考材料回答问题；如果材料中存在具体规则、例外条件、数字或流程，"
        "必须以材料为准，不要用常识覆盖材料。\n\n"
        "参考材料：\n"
        f"{context}\n\n"
        "问题：\n"
        f"{body}\n\n"
        "请给出直接、完整的答案。"
    )


def extract_mcq_answer(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip().upper()
    patterns = [
        r"(?:答案|选项|选择|ANSWER)\s*[:：为是]?\s*([ABCD])",
        r"^\s*([ABCD])\s*[.。)、:：]?\s*$",
        r"\b([ABCD])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            return match.group(1)
    return ""


def reference_choice(item: Dict[str, Any]) -> str:
    for key in ("reference_answer", "answer"):
        value = str(item.get(key, "")).strip()
        parsed = extract_mcq_answer(value)
        if parsed:
            return parsed
    return ""


def task_dir_name(split: str, book_mode: str) -> str:
    return f"{split}__{book_mode}"


def parse_eval_task(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise argparse.ArgumentTypeError("eval task must use format SPLIT:open or SPLIT:closed")
    split, book_mode = value.rsplit(":", 1)
    split = split.strip()
    book_mode = book_mode.strip().lower()
    if not split:
        raise argparse.ArgumentTypeError("eval task split cannot be empty")
    if book_mode not in BOOK_MODES:
        raise argparse.ArgumentTypeError(f"book mode must be one of {BOOK_MODES}")
    return split, book_mode


def default_eval_tasks_for_splits(splits: Iterable[str]) -> List[tuple[str, str]]:
    requested = set(splits)
    return [(split, mode) for split, mode in DEFAULT_EVAL_TASKS if split in requested]


def build_judge_prompt(item: Dict[str, Any], model_answer: str) -> str:
    rubrics = normalize_rubrics(item.get("rubrics") or item.get("rubric_items"))
    rubric_text = "\n".join(f"{idx + 1}. {rubric}" for idx, rubric in enumerate(rubrics))
    if not rubric_text:
        rubric_text = "1. 模型回答与标准答案在关键事实、条件、数字和结论上等价。"

    return f"""你是一位严格的 benchmark judge。请判断模型回答是否满足每一条 rubric。

判定规则：
1. 必须逐条检查 rubric。
2. 只要任意一条 rubric 没有满足，最终 verdict 必须是 INCORRECT。
3. 不接受“方向大致正确但漏掉关键条件/数字/流程”的答案。
4. 如果模型回答与标准答案语义等价，且所有 rubric 都满足，才判 CORRECT。
5. 不要因为表达方式不同而扣分；只扣关键事实、规则、条件、数字、流程和最终结论错误或缺失。

题目：
{item.get("body", "")}

标准答案：
{item.get("reference_answer") or item.get("answer") or ""}

Rubrics：
{rubric_text}

模型回答：
{model_answer}

请只输出一个 JSON 对象，不要输出 Markdown。格式如下：
{{
  "verdict": "CORRECT" 或 "INCORRECT",
  "rubric_results": [
    {{"rubric": "rubric原文", "passed": true 或 false, "reason": "简短原因"}}
  ],
  "key_errors": ["如果正确则为空数组；否则列出关键错误或缺失"],
  "reason": "总体判断原因"
}}"""


def is_reasoning_heavy_answer_model(cfg: GenConfig) -> bool:
    if cfg.enable_thinking:
        return True
    model = (cfg.model or "").lower()
    base_url = (cfg.base_url or "").lower()
    if "gemini-3.1-pro" in model or ("openrouter" in base_url and "gemini" in model):
        return True
    if "openrouter" in base_url and ("gpt-5" in model or "claude-opus" in model):
        return True
    return False


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    candidates = [stripped]
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def judge_is_correct(parsed: Optional[Dict[str, Any]], rubrics: List[str]) -> bool:
    if not parsed:
        return False
    verdict = str(parsed.get("verdict", "")).strip().upper()
    rubric_results = parsed.get("rubric_results")
    if not isinstance(rubric_results, list):
        return False
    if rubrics and len(rubric_results) < len(rubrics):
        return False
    for result in rubric_results:
        if not isinstance(result, dict) or result.get("passed") is not True:
            return False
    key_errors = parsed.get("key_errors")
    has_key_errors = False
    if isinstance(key_errors, list):
        has_key_errors = any(str(err).strip() for err in key_errors)
    elif key_errors is not None:
        has_key_errors = bool(str(key_errors).strip())
    if verdict != "CORRECT" or has_key_errors:
        parsed["consistency_warning"] = "all_rubrics_passed_but_verdict_or_key_errors_conflict"
    return True


def is_reusable_existing_record(rec: Dict[str, Any]) -> bool:
    if rec.get("gen_error") or rec.get("judge_error"):
        return False
    gen_output = str(rec.get("gen_output", "") or "")
    if gen_output.startswith("__ERROR__"):
        return False
    judge_output = str(rec.get("judge_output", "") or "")
    if judge_output.startswith("SKIPPED: answer model failed"):
        return False
    return bool(rec.get("qid"))


async def call_llm_result(
    client: AsyncOpenAI,
    cfg: ApiConfig,
    prompt: str,
    *,
    system_prompt: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    retries: int = 3,
) -> LLMCallResult:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            extra_kwargs: Dict[str, Any] = {}
            base_url = (cfg.base_url or "").lower()
            model_name = (cfg.model or "").lower()
            if cfg.disable_thinking:
                if "dashscope.aliyuncs.com" in base_url or "bailian" in base_url:
                    extra_kwargs["extra_body"] = {"enable_thinking": False}
                elif "openrouter.ai" in base_url:
                    extra_kwargs["extra_body"] = {"reasoning": {"enabled": False}}
                else:
                    extra_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            elif cfg.enable_thinking:
                if "dashscope.aliyuncs.com" in base_url or "bailian" in base_url:
                    extra_kwargs["extra_body"] = {"enable_thinking": True}
                elif "openrouter.ai" in base_url:
                    if "anthropic/claude" in model_name or "google/gemma" in model_name:
                        extra_kwargs["extra_body"] = {"reasoning": {"enabled": True}}
                    else:
                        extra_kwargs["extra_body"] = {"reasoning": {"effort": "high"}}
                else:
                    extra_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
                    extra_kwargs["reasoning_effort"] = "high"

            use_stream = (
                cfg.enable_thinking
                and ("dashscope.aliyuncs.com" in base_url or "bailian" in base_url)
                and model_name.startswith("qwen3-")
                and not model_name.startswith("qwen3-235b")
            )
            if use_stream:
                stream = await client.chat.completions.create(
                    model=cfg.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    stream_options={"include_usage": True},
                    **extra_kwargs,
                )
                content_parts: List[str] = []
                finish_reason = ""
                usage: Dict[str, Any] = {}
                response_model = ""
                async for chunk in stream:
                    response_model = str(getattr(chunk, "model", "") or response_model)
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        usage = jsonable(chunk_usage) or usage
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if getattr(choice, "finish_reason", None):
                        finish_reason = str(choice.finish_reason or "")
                    delta = getattr(choice, "delta", None)
                    delta_content = getattr(delta, "content", None) if delta is not None else None
                    if delta_content:
                        content_parts.append(delta_content)
                content = "".join(content_parts)
                if not content.strip():
                    raise RuntimeError("empty streamed response content")
                return LLMCallResult(
                    text=content,
                    finish_reason=finish_reason,
                    usage=usage,
                    response_model=response_model,
                )

            response = await client.chat.completions.create(
                model=cfg.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **extra_kwargs,
            )
            if not response.choices:
                raise RuntimeError("empty response choices")
            choice = response.choices[0]
            msg = choice.message
            content = msg.content or ""
            if not content.strip():
                reasoning = getattr(msg, "reasoning_content", None)
                if reasoning:
                    content = reasoning
            if not content.strip():
                raise RuntimeError("empty response content")
            return LLMCallResult(
                text=content,
                finish_reason=str(getattr(choice, "finish_reason", "") or ""),
                usage=jsonable(getattr(response, "usage", None)) or {},
                response_model=str(getattr(response, "model", "") or ""),
            )
        except Exception as exc:
            last_error = exc
            if is_fatal_provider_error(exc):
                raise FatalProviderError(str(exc)) from exc
            if attempt < retries:
                await asyncio.sleep(min(2 ** (attempt - 1), 8))
            else:
                logger.error("LLM call failed for model=%s: %s", cfg.model, exc)
    return LLMCallResult(
        text=f"__ERROR__: {type(last_error).__name__}: {last_error}",
        error=f"{type(last_error).__name__}: {last_error}",
    )


async def call_llm(
    client: AsyncOpenAI,
    cfg: ApiConfig,
    prompt: str,
    *,
    system_prompt: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    retries: int = 3,
) -> str:
    return (
        await call_llm_result(
            client,
            cfg,
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
        )
    ).text


def call_gemini_sync(cfg: GenConfig, prompt: str, *, temperature: float, max_tokens: int) -> str:
    if google_genai is None or google_genai_types is None:
        raise RuntimeError("google-genai is not installed")
    client = google_genai.Client(api_key=cfg.api_key)
    config = google_genai_types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    response = client.models.generate_content(
        model=cfg.model,
        contents=prompt,
        config=config,
    )
    text = getattr(response, "text", None)
    if text and text.strip():
        return text
    parts: List[str] = []
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                parts.append(part_text)
    if parts:
        return "\n".join(parts)
    return ""


async def call_answer_model_result(
    gen_client: Optional[AsyncOpenAI],
    cfg: GenConfig,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    retries: int = 3,
) -> LLMCallResult:
    if cfg.provider == "gemini":
        last_error: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                output = await asyncio.to_thread(
                    call_gemini_sync,
                    cfg,
                    prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                if not output.strip():
                    raise RuntimeError("empty Gemini response")
                return LLMCallResult(text=output)
            except Exception as exc:
                last_error = exc
                if is_fatal_provider_error(exc):
                    raise FatalProviderError(str(exc)) from exc
                if attempt < retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 8))
                else:
                    logger.error("Gemini call failed for model=%s: %s", cfg.model, exc)
        return LLMCallResult(
            text=f"__ERROR__: {type(last_error).__name__}: {last_error}",
            error=f"{type(last_error).__name__}: {last_error}",
        )

    if gen_client is None:
        raise RuntimeError("OpenAI-compatible answer client is required")
    return await call_llm_result(
        gen_client,
        cfg,
        prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
    )


async def call_answer_model(
    gen_client: Optional[AsyncOpenAI],
    cfg: GenConfig,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    retries: int = 3,
) -> str:
    return (
        await call_answer_model_result(
            gen_client,
            cfg,
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
        )
    ).text


def create_client(cfg: ApiConfig, *, trust_env: bool) -> AsyncOpenAI:
    http_client = httpx.AsyncClient(timeout=cfg.timeout, trust_env=trust_env)
    default_headers: Dict[str, str] = {}
    if "openrouter.ai" in (cfg.base_url or "").lower():
        default_headers = {
            "HTTP-Referer": "https://openai.com",
            "X-Title": "cbp-payment-benchmark-final-eval",
        }
    return AsyncOpenAI(
        api_key=cfg.api_key or "EMPTY",
        base_url=cfg.base_url,
        timeout=cfg.timeout,
        max_retries=0,
        http_client=http_client,
        default_headers=default_headers or None,
    )


async def preflight_one(name: str, cfg: ApiConfig, *, trust_env: bool) -> Dict[str, Any]:
    client = create_client(cfg, trust_env=trust_env)
    try:
        output = await call_llm(
            client,
            cfg,
            "请直接输出 OK 两个字母，不要输出其他内容。",
            temperature=0.0,
            max_tokens=1024,
            retries=1,
        )
        ok = "OK" in output.strip().upper()
        return {
            "name": name,
            "ok": ok,
            "model": cfg.model,
            "base_url": cfg.base_url,
            "output_preview": output[:200],
        }
    except Exception as exc:
        return {
            "name": name,
            "ok": False,
            "model": cfg.model,
            "base_url": cfg.base_url,
            "error_type": type(exc).__name__,
            "error": str(exc)[:800],
        }
    finally:
        await client.close()


async def preflight_answer(name: str, cfg: GenConfig, *, trust_env: bool) -> Dict[str, Any]:
    if cfg.provider == "gemini":
        try:
            output = await call_answer_model(
                None,
                cfg,
                "请直接输出 OK 两个字母，不要输出其他内容。",
                temperature=0.0,
                max_tokens=1024,
                retries=3,
            )
            return {
                "name": name,
                "ok": "OK" in output.strip().upper(),
                "provider": cfg.provider,
                "model": cfg.model,
                "base_url": cfg.base_url,
                "output_preview": output[:200],
            }
        except Exception as exc:
            return {
                "name": name,
                "ok": False,
                "provider": cfg.provider,
                "model": cfg.model,
                "base_url": cfg.base_url,
                "error_type": type(exc).__name__,
                "error": str(exc)[:800],
            }
    result = await preflight_one(name, cfg, trust_env=trust_env)
    result["provider"] = cfg.provider
    return result


async def evaluate_item(
    item: Dict[str, Any],
    split: str,
    book_mode: str,
    gen_client: Optional[AsyncOpenAI],
    judge_client: AsyncOpenAI,
    gen_cfg: GenConfig,
    judge_cfg: ApiConfig,
    *,
    mcq_use_context: bool,
    gen_rate_limiter: Optional[AsyncRateLimiter],
    answer_open_max_tokens: Optional[int],
) -> Dict[str, Any]:
    qid = item.get("qid", "")
    question_type = item.get("question_type", "open_qa")
    rubrics = normalize_rubrics(item.get("rubrics") or item.get("rubric_items"))
    uses_context = book_mode == "open"

    if question_type == "MCQ":
        prompt = build_mcq_prompt(item, use_context=uses_context or mcq_use_context)
        if gen_rate_limiter:
            await gen_rate_limiter.wait()
        gen_call = await call_answer_model_result(
            gen_client,
            gen_cfg,
            prompt,
            temperature=0.0,
            max_tokens=4096 if gen_cfg.enable_thinking else (1024 if is_reasoning_heavy_answer_model(gen_cfg) else 32),
            retries=3,
        )
        gen_output = gen_call.text
        parsed_choice = extract_mcq_answer(gen_output)
        ref_choice = reference_choice(item)
        is_correct = bool(parsed_choice and ref_choice and parsed_choice == ref_choice)
        judge_output = ""
        judge_parsed: Optional[Dict[str, Any]] = None
        judge_call = LLMCallResult(text="")
    else:
        prompt = build_open_prompt(item, use_context=uses_context)
        if gen_rate_limiter:
            await gen_rate_limiter.wait()
        gen_call = await call_answer_model_result(
            gen_client,
            gen_cfg,
            prompt,
            temperature=0.0,
            max_tokens=answer_open_max_tokens
            if answer_open_max_tokens is not None
            else (8192 if is_reasoning_heavy_answer_model(gen_cfg) else 2048),
            retries=3,
        )
        gen_output = gen_call.text
        parsed_choice = ""
        ref_choice = ""
        if gen_output.startswith("__ERROR__"):
            judge_output = "SKIPPED: answer model failed"
            judge_parsed = None
            is_correct = False
            judge_call = LLMCallResult(text=judge_output)
        else:
            judge_prompt = build_judge_prompt(item, gen_output)
            judge_call = await call_llm_result(
                judge_client,
                judge_cfg,
                judge_prompt,
                temperature=0.0,
                max_tokens=2048,
                retries=3,
            )
            judge_output = judge_call.text
            judge_parsed = extract_json_object(judge_output)
            is_correct = judge_is_correct(judge_parsed, rubrics)

    return {
        "bench_id": item.get("bench_id", ""),
        "dataset_split": item.get("dataset_split", split),
        "qid": qid,
        "split": split,
        "eval_task": task_dir_name(split, book_mode),
        "book_mode": book_mode,
        "uses_context": uses_context,
        "question_type": question_type,
        "bloom_level": level_of(item),
        "label": label_of(item),
        "body": item.get("body", ""),
        "choices": item.get("choices", {}),
        "reference_answer": item.get("reference_answer") or item.get("answer") or "",
        "rubrics": rubrics,
        "gen_model": gen_cfg.model,
        "gen_finish_reason": gen_call.finish_reason,
        "gen_usage": gen_call.usage or {},
        "gen_response_model": gen_call.response_model,
        "gen_error": gen_call.error,
        "judge_model": judge_cfg.model if question_type != "MCQ" else "",
        "judge_finish_reason": judge_call.finish_reason if question_type != "MCQ" else "",
        "judge_usage": judge_call.usage if question_type != "MCQ" else {},
        "judge_response_model": judge_call.response_model if question_type != "MCQ" else "",
        "judge_error": judge_call.error if question_type != "MCQ" else "",
        "pass_k": 1,
        "gen_output": gen_output,
        "mcq_parsed_answer": parsed_choice,
        "mcq_reference_answer": ref_choice,
        "judge_output": judge_output,
        "judge_parsed": judge_parsed,
        "is_correct": is_correct,
    }


def write_report(records: List[Dict[str, Any]], out_path: Path, *, title: str, split: str, book_mode: str) -> None:
    total = len(records)
    correct = sum(1 for r in records if r.get("is_correct") is True)
    acc = correct / total if total else 0.0

    def table(counter: Counter[str], header: str) -> List[str]:
        lines = [f"## {header}", "", "| Key | Count | Accuracy |", "| --- | ---: | ---: |"]
        for key, count in counter.items():
            subset = [r for r in records if key == r.get("_group_key")]
            sub_correct = sum(1 for r in subset if r.get("is_correct") is True)
            sub_acc = sub_correct / count if count else 0.0
            lines.append(f"| `{key}` | {count} | {sub_acc:.2%} |")
        lines.append("")
        return lines

    by_level = Counter(str(r.get("bloom_level", "NA")) for r in records)
    by_label = Counter(str(r.get("label", "NA")) for r in records)
    by_type = Counter(str(r.get("question_type", "NA")) for r in records)

    lines = [
        f"# {title}",
        "",
        f"- Split: `{split}`",
        f"- Book mode: `{book_mode}`",
        f"- Uses context: `{book_mode == 'open'}`",
        f"- Items: {total}",
        f"- Correct: {correct}",
        f"- Accuracy/pass@1: {acc:.2%}",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## By Question Type",
        "",
        "| Type | Count | Correct | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, count in sorted(by_type.items()):
        sub = [r for r in records if str(r.get("question_type", "NA")) == key]
        c = sum(1 for r in sub if r.get("is_correct") is True)
        lines.append(f"| `{key}` | {count} | {c} | {c / count:.2%} |")

    lines.extend(["", "## By Bloom Level", "", "| Level | Count | Correct | Accuracy |", "| --- | ---: | ---: | ---: |"])
    for key, count in sorted(by_level.items()):
        sub = [r for r in records if str(r.get("bloom_level", "NA")) == key]
        c = sum(1 for r in sub if r.get("is_correct") is True)
        lines.append(f"| `{key}` | {count} | {c} | {c / count:.2%} |")

    lines.extend(["", "## By Label", "", "| Label | Count | Correct | Accuracy |", "| --- | ---: | ---: | ---: |"])
    for key, count in by_label.most_common():
        sub = [r for r in records if str(r.get("label", "NA")) == key]
        c = sum(1 for r in sub if r.get("is_correct") is True)
        lines.append(f"| `{key}` | {count} | {c} | {c / count:.2%} |")

    incorrect = [r for r in records if r.get("is_correct") is not True]
    lines.extend(["", "## Incorrect Examples", ""])
    for r in incorrect[:20]:
        reason = ""
        parsed = r.get("judge_parsed")
        if isinstance(parsed, dict):
            reason = str(parsed.get("reason") or parsed.get("key_errors") or "")[:220]
        elif r.get("question_type") == "MCQ":
            reason = f"parsed={r.get('mcq_parsed_answer')} ref={r.get('mcq_reference_answer')}"
        lines.append(f"- `{r.get('qid')}` [{r.get('bloom_level')}/{r.get('label')}]: {reason}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def evaluate_split(
    split: str,
    book_mode: str,
    input_path: Path,
    output_dir: Path,
    gen_cfg: GenConfig,
    judge_cfg: ApiConfig,
    *,
    concurrency: int,
    trust_env: bool,
    mcq_use_context: bool,
    gen_min_interval_seconds: float,
    max_items: Optional[int],
    answer_open_max_tokens: Optional[int],
) -> List[Dict[str, Any]]:
    task_name = task_dir_name(split, book_mode)
    split_dir = output_dir / task_name
    split_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = split_dir / "eval_results.jsonl"
    output_report = split_dir / "eval_report.md"

    raw_items = read_jsonl(input_path)
    seen_qids = set()
    items = []
    for item in raw_items:
        qid = item.get("qid")
        if not qid or qid in seen_qids:
            continue
        seen_qids.add(qid)
        items.append(item)
    if max_items is not None:
        items = items[:max_items]

    existing: Dict[str, Dict[str, Any]] = {}
    if output_jsonl.exists():
        for rec in read_jsonl(output_jsonl):
            if is_reusable_existing_record(rec):
                existing[rec["qid"]] = rec

    todo = [item for item in items if item.get("qid") not in existing]
    logger.info("[%s/%s] loaded=%d existing=%d todo=%d", split, book_mode, len(items), len(existing), len(todo))

    gen_client = None if gen_cfg.provider == "gemini" else create_client(gen_cfg, trust_env=trust_env)
    judge_client = create_client(judge_cfg, trust_env=trust_env)
    sem = asyncio.Semaphore(concurrency)
    gen_rate_limiter = AsyncRateLimiter(gen_min_interval_seconds) if gen_min_interval_seconds > 0 else None

    async def guarded(item: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            return await evaluate_item(
                item,
                split,
                book_mode,
                gen_client,
                judge_client,
                gen_cfg,
                judge_cfg,
                mcq_use_context=mcq_use_context,
                gen_rate_limiter=gen_rate_limiter,
                answer_open_max_tokens=answer_open_max_tokens,
            )

    new_records: List[Dict[str, Any]] = []
    try:
        with output_jsonl.open("a", encoding="utf-8") as f:
            tasks = [asyncio.create_task(guarded(item)) for item in todo]
            with tqdm(total=len(tasks), desc=f"eval {task_name}", unit="item") as pbar:
                for fut in asyncio.as_completed(tasks):
                    try:
                        rec = await fut
                    except FatalProviderError as exc:
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        interrupted_path = split_dir / "RUN_INTERRUPTED.md"
                        interrupted_path.write_text(
                            "\n".join(
                                [
                                    f"# {task_name} Evaluation Interrupted",
                                    "",
                                    f"- Interrupted at: {datetime.now().isoformat(timespec='seconds')}",
                                    f"- Completed new records before interruption: {len(new_records)}",
                                    f"- Existing records before this run: {len(existing)}",
                                    f"- Reason: fatal answer-provider error: {exc}",
                                    "",
                                    "This split was stopped before writing additional model-failure rows. "
                                    "Do not treat this split as complete unless it is resumed successfully.",
                                ]
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        raise
                    f.write(json_dumps(rec) + "\n")
                    f.flush()
                    new_records.append(rec)
                    pbar.update(1)
                    pbar.set_postfix({"ok": rec.get("is_correct"), "qid": str(rec.get("qid", ""))[:12]})
    finally:
        if gen_client is not None:
            await gen_client.close()
        await judge_client.close()

    records = list(existing.values()) + new_records
    records.sort(key=lambda r: str(r.get("qid", "")))
    output_jsonl.write_text("".join(json_dumps(r) + "\n" for r in records), encoding="utf-8")
    write_report(records, output_report, title=f"{task_name} pass@1 evaluation", split=split, book_mode=book_mode)
    return records


def write_aggregate_report(all_records: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    lines = [
        "# Aggregate Pass@1 Evaluation Report",
        "",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Split Summary",
        "",
        "| Task | Split | Book Mode | Uses Context | Items | Correct | Accuracy |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for task_name, records in all_records.items():
        total = len(records)
        correct = sum(1 for r in records if r.get("is_correct") is True)
        split = str(records[0].get("split", task_name)) if records else task_name
        book_mode = str(records[0].get("book_mode", "NA")) if records else "NA"
        uses_context = str(records[0].get("uses_context", "NA")) if records else "NA"
        lines.append(
            f"| `{task_name}` | `{split}` | `{book_mode}` | `{uses_context}` | "
            f"{total} | {correct} | {correct / total if total else 0:.2%} |"
        )

    normal = [
        r
        for records in all_records.values()
        for r in records
        if r.get("split") in {"L1-normal", "L2-L5-normal"}
    ]
    if normal:
        lines.extend(
            [
                "",
                "## Normal Closed/Open Comparison",
                "",
                "| Split | Book Mode | Items | Correct | Accuracy |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        grouped: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for record in normal:
            grouped[(str(record.get("split", "NA")), str(record.get("book_mode", "NA")))].append(record)
        for split in ("L1-normal", "L2-L5-normal"):
            for book_mode in ("closed", "open"):
                records = grouped.get((split, book_mode), [])
                if not records:
                    continue
                total = len(records)
                correct = sum(1 for r in records if r.get("is_correct") is True)
                lines.append(f"| `{split}` | `{book_mode}` | {total} | {correct} | {correct / total:.2%} |")

    merged = [r for records in all_records.values() for r in records]
    lines.extend(["", "## Overall By Label", "", "| Label | Items | Correct | Accuracy |", "| --- | ---: | ---: | ---: |"])
    for label, count in Counter(str(r.get("label", "NA")) for r in merged).most_common():
        sub = [r for r in merged if str(r.get("label", "NA")) == label]
        c = sum(1 for r in sub if r.get("is_correct") is True)
        lines.append(f"| `{label}` | {count} | {c} | {c / count:.2%} |")

    lines.extend(["", "## Overall By Bloom Level", "", "| Level | Items | Correct | Accuracy |", "| --- | ---: | ---: | ---: |"])
    for level, count in sorted(Counter(str(r.get("bloom_level", "NA")) for r in merged).items()):
        sub = [r for r in merged if str(r.get("bloom_level", "NA")) == level]
        c = sum(1 for r in sub if r.get("is_correct") is True)
        lines.append(f"| `{level}` | {count} | {c} | {c / count:.2%} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def async_main() -> int:
    parser = argparse.ArgumentParser(description="CBP pass@1 eval with configurable answer and judge models")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=f"qwen35_9b_pass1_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument(
        "--eval-tasks",
        nargs="+",
        type=parse_eval_task,
        default=None,
        help=(
            "Explicit tasks in SPLIT:open or SPLIT:closed format. "
            "Default CBP plan: attack:open, L1-normal:closed/open, L2-L5-normal:open/closed."
        ),
    )
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--gen-provider", choices=["openai", "gemini"], default=os.getenv("GEN_PROVIDER", "openai"))
    parser.add_argument("--gen-model", default=os.getenv("GEN_MODEL", DEFAULT_GEN_MODEL))
    parser.add_argument("--gen-base-url", default=os.getenv("GEN_BASE_URL") or os.getenv("DASHSCOPE_BASE_URL", DEFAULT_GEN_BASE_URL))
    parser.add_argument("--gen-api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--gen-disable-thinking", action="store_true", help="Disable answer-model thinking for providers that require explicit control, e.g. Bailian Qwen3 non-streaming calls.")
    parser.add_argument("--gen-enable-thinking", action="store_true", help="Explicitly enable answer-model thinking when supported.")
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", DEFAULT_JUDGE_MODEL))
    parser.add_argument("--judge-base-url", default=os.getenv("JUDGE_BASE_URL", DEFAULT_JUDGE_BASE_URL))
    parser.add_argument("--judge-api-key-env", default="JUDGE_API_KEY")
    parser.add_argument("--judge-disable-thinking", action="store_true", help="Disable DeepSeek thinking while keeping the same judge model.")
    parser.add_argument("--judge-enable-thinking", action="store_true", help="Explicitly enable DeepSeek thinking while keeping the same judge model.")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--gen-min-interval-seconds", type=float, default=0.0, help="Minimum wall-clock spacing between answer-model requests.")
    parser.add_argument(
        "--answer-open-max-tokens",
        type=int,
        default=None,
        help=(
            "Override answer-model max_tokens for open-QA items. "
            "Default keeps the model-specific setting: 8192 for reasoning-heavy answer models, 2048 otherwise."
        ),
    )
    parser.add_argument("--trust-env-proxy", action="store_true", help="Use proxy settings from environment. Default is false.")
    parser.add_argument(
        "--mcq-use-context",
        action="store_true",
        help="Deprecated compatibility switch. In the default CBP plan, MCQ context is controlled by book_mode.",
    )
    parser.add_argument("--max-items", type=int, default=None, help="Debug limit per split.")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    load_env_file(args.env_file)
    gen_key = os.environ.get(args.gen_api_key_env, "")
    judge_key = os.environ.get(args.judge_api_key_env, "") or "EMPTY"

    gen_cfg = GenConfig(
        model=args.gen_model,
        base_url=args.gen_base_url,
        api_key=gen_key,
        timeout=args.timeout,
        provider=args.gen_provider,
        disable_thinking=args.gen_disable_thinking,
        enable_thinking=args.gen_enable_thinking,
    )
    if args.gen_disable_thinking and args.gen_enable_thinking:
        parser.error("--gen-disable-thinking and --gen-enable-thinking cannot both be set")
    if args.judge_disable_thinking and args.judge_enable_thinking:
        parser.error("--judge-disable-thinking and --judge-enable-thinking cannot both be set")
    judge_cfg = ApiConfig(
        model=args.judge_model,
        base_url=args.judge_base_url,
        api_key=judge_key,
        timeout=args.timeout,
        disable_thinking=args.judge_disable_thinking,
        enable_thinking=args.judge_enable_thinking,
    )

    run_dir = args.output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "run_config.json"
    config_path.write_text(
        json.dumps(
            {
                "dataset_root": str(args.dataset_root),
                "splits": args.splits,
                "eval_tasks": [f"{split}:{book_mode}" for split, book_mode in (args.eval_tasks or default_eval_tasks_for_splits(args.splits))],
                "gen_model": gen_cfg.model,
                "gen_provider": gen_cfg.provider,
                "gen_base_url": gen_cfg.base_url,
                "gen_disable_thinking": gen_cfg.disable_thinking,
                "gen_enable_thinking": gen_cfg.enable_thinking,
                "gen_api_key_env": args.gen_api_key_env,
                "gen_api_key_redacted": redact(gen_key),
                "judge_model": judge_cfg.model,
                "judge_base_url": judge_cfg.base_url,
                "judge_disable_thinking": judge_cfg.disable_thinking,
                "judge_enable_thinking": judge_cfg.enable_thinking,
                "judge_api_key_env": args.judge_api_key_env,
                "judge_api_key_redacted": redact(judge_key),
                "concurrency": args.concurrency,
                "gen_min_interval_seconds": args.gen_min_interval_seconds,
                "answer_open_max_tokens": args.answer_open_max_tokens,
                "pass_k": 1,
                "mcq_use_context": args.mcq_use_context,
                "trust_env_proxy": args.trust_env_proxy,
                "max_items": args.max_items,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if not gen_key:
        (run_dir / "preflight.json").write_text(
            json.dumps({"ok": False, "error": f"Missing {args.gen_api_key_env}"}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.error("Missing answer model API key env: %s", args.gen_api_key_env)
        return 2

    if not args.skip_preflight:
        preflight = {
            "answer_model": await preflight_answer("answer_model", gen_cfg, trust_env=args.trust_env_proxy),
            "judge_model": await preflight_one("judge_model", judge_cfg, trust_env=args.trust_env_proxy),
        }
        ok = preflight["answer_model"]["ok"] and preflight["judge_model"]["ok"]
        preflight["ok"] = ok
        (run_dir / "preflight.json").write_text(json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if not ok:
            (run_dir / "PRECHECK_FAILED.md").write_text(
                "# Eval Precheck Failed\n\n"
                "The run was not started because at least one model endpoint failed the smoke test.\n\n"
                f"```json\n{json.dumps(preflight, ensure_ascii=False, indent=2)}\n```\n",
                encoding="utf-8",
            )
            logger.error("Preflight failed. Details: %s", run_dir / "preflight.json")
            return 3

    eval_tasks = args.eval_tasks or default_eval_tasks_for_splits(args.splits)
    if not eval_tasks:
        raise RuntimeError("No eval tasks selected")

    all_records: Dict[str, List[Dict[str, Any]]] = {}
    for split, book_mode in eval_tasks:
        input_path = args.dataset_root / split / "bank.jsonl"
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        task_name = task_dir_name(split, book_mode)
        all_records[task_name] = await evaluate_split(
            split,
            book_mode,
            input_path,
            run_dir,
            gen_cfg,
            judge_cfg,
            concurrency=args.concurrency,
            trust_env=args.trust_env_proxy,
            mcq_use_context=args.mcq_use_context,
            gen_min_interval_seconds=args.gen_min_interval_seconds,
            max_items=args.max_items,
            answer_open_max_tokens=args.answer_open_max_tokens,
        )

    write_aggregate_report(all_records, run_dir / "aggregate_report.md")
    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    raise SystemExit(asyncio.run(async_main()))


if __name__ == "__main__":
    main()
