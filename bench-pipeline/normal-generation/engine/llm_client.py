"""
engine/llm_client.py — OpenRouter SDK 封装（统一 async client）
支持 5 个角色独立配置，内置 retry + concurrency 控制，generator 角色自动提取 thinking
"""
from __future__ import annotations
import asyncio
import logging
import re
import time
from dataclasses import asdict
from typing import Optional

import httpx
from openai import AsyncOpenAI, APIStatusError, APIConnectionError, APITimeoutError

from .config_loader import ExperimentConfig, compute_cost
from .models import LLMUsage

logger = logging.getLogger(__name__)
DEFAULT_REQUEST_TIMEOUT_SECONDS = 180.0
UCLOUD_PROVIDER_PREFIX = "ucloud"


def _is_ucloud_provider(provider: str) -> bool:
    """UCloud serve endpoints must bypass local proxy env vars."""
    return (provider or "").lower().startswith(UCLOUD_PROVIDER_PREFIX)


class EmptyLLMResponseError(RuntimeError):
    """Raised when the API succeeds but returns no final answer content."""


def _is_degenerate_content(content: str) -> bool:
    """Detect failed generations such as thousands of repeated punctuation marks."""
    compact = re.sub(r"\s+", "", content or "")
    if len(compact) < 32:
        return False
    top_char = max(set(compact), key=compact.count)
    top_ratio = compact.count(top_char) / len(compact)
    if top_ratio < 0.85:
        return False
    return not (top_char.isalnum() or "\u4e00" <= top_char <= "\u9fff")


class LLMClient:
    """统一 LLM 客户端，按 role 区分配置"""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self._clients: dict[str, AsyncOpenAI] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}

        for role, api_cfg in config.apis.items():
            client_kwargs = {}
            if _is_ucloud_provider(api_cfg.provider):
                client_kwargs["http_client"] = httpx.AsyncClient(trust_env=False)
            self._clients[role] = AsyncOpenAI(
                base_url=api_cfg.base_url,
                api_key=api_cfg.api_key,
                max_retries=0,
                **client_kwargs,
            )
            self._semaphores[role] = asyncio.Semaphore(api_cfg.max_concurrency)

    async def chat(
        self,
        role: str,
        messages: list[dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        extract_thinking: bool = False,
    ) -> tuple[str, LLMUsage]:
        """
        发送 chat 请求，返回 (content, LLMUsage)
        extract_thinking=True 时只有 generator 角色应该传入
        """
        api_cfg = self.config.apis[role]
        client = self._clients[role]
        sem = self._semaphores[role]
        _max_tokens = max_tokens or api_cfg.max_tokens
        _temperature = temperature if temperature is not None else api_cfg.temperature

        prompt_text = "".join(m.get("content", "") for m in messages)
        prompt_chars = len(prompt_text)

        last_exc = None
        response = None
        min_retry_count = 2 if _is_ucloud_provider(api_cfg.provider) else 1
        retry_count = max(min_retry_count, int(getattr(api_cfg, "retry_count", 3) or 3))
        timeout_seconds = float(getattr(api_cfg, "timeout_seconds", DEFAULT_REQUEST_TIMEOUT_SECONDS) or DEFAULT_REQUEST_TIMEOUT_SECONDS)
        for attempt in range(retry_count):
            try:
                async with sem:
                    # DeepSeek thinking 模式：provider=deepseek 且 extract_thinking 时启用
                    # deepseek-v4-pro 也支持，需同时传 reasoning_effort + extra_body
                    #
                    # provider 字段对应关系：
                    #   deepseek     → 发送 extra_body thinking 参数（官方 API / 兼容该扩展的代理）
                    #                  thinking 从 reasoning_content 字段提取
                    #   ucloud*      → UCloud 自部署 vLLM 后端，绕过本机代理；
                    #                  发送 chat_template_kwargs 控制 thinking
                    #   qwen / qwen3 → DashScope/OpenAI-compatible Qwen；非 thinking 任务显式关闭 thinking
                    #   （其他值）    → 通用路径，不发 extra_body，thinking 提取依赖模型输出格式
                    extra_kwargs: dict = {}
                    enable_thinking_override = getattr(api_cfg, "enable_thinking", None)
                    thinking_enabled = bool(extract_thinking) if enable_thinking_override is None else bool(enable_thinking_override)
                    if api_cfg.provider == "deepseek" and extract_thinking:
                        extra_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
                        extra_kwargs["reasoning_effort"] = "high"
                    elif _is_ucloud_provider(api_cfg.provider):
                        extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking_enabled}}
                    elif api_cfg.provider == "qwen" and not thinking_enabled:
                        extra_kwargs["extra_body"] = {"enable_thinking": False}

                    response = await asyncio.wait_for(
                        client.chat.completions.create(
                            model=api_cfg.model,
                            messages=messages,
                            max_tokens=_max_tokens,
                            temperature=_temperature,
                            timeout=timeout_seconds,
                            **extra_kwargs,
                        ),
                        timeout=timeout_seconds + 10.0,
                    )

                if not response.choices:
                    raise EmptyLLMResponseError("no choices in model response")
                response_content = response.choices[0].message.content or ""
                if not response_content.strip():
                    raise EmptyLLMResponseError("empty model response content")
                if _is_degenerate_content(response_content):
                    raise EmptyLLMResponseError("degenerate repeated-symbol response content")
                break
            except (APIStatusError, APIConnectionError, APITimeoutError, asyncio.TimeoutError, EmptyLLMResponseError) as e:
                last_exc = e
                if attempt + 1 < retry_count:
                    wait = 2 ** attempt
                    logger.warning(f"[{role}] API error (attempt {attempt+1}/{retry_count}): {e}. Retry in {wait}s")
                    await asyncio.sleep(wait)
                else:
                    logger.warning(f"[{role}] API error (attempt {attempt+1}/{retry_count}): {e}. No retries left")
        else:
            raise RuntimeError(f"[{role}] API failed after {retry_count} retries: {last_exc}")

        choice = response.choices[0]
        content = choice.message.content or ""

        # 提取 thinking
        thinking: Optional[str] = None
        if extract_thinking:
            # DeepSeek 官方 API (R1): reasoning_content 字段
            rc = getattr(choice.message, "reasoning_content", None)
            if rc:
                thinking = rc
            else:
                # UCloud vLLM 部署 DeepSeek-V4-Pro: reasoning 字段（非 reasoning_content）
                rv = getattr(choice.message, "reasoning", None)
                if rv:
                    thinking = rv
                else:
                    # Qwen3 等：<think>...</think> 在 content 中
                    m = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
                    if m:
                        thinking = m.group(1).strip()
                        # 从 content 中移除 <think> 块
                        content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()

        usage = response.usage
        thinking_tokens = 0
        if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
            thinking_tokens = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0

        completion_chars = len(content) + len(thinking or "")

        llm_usage = LLMUsage(
            model=api_cfg.model,
            role=role,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            thinking_tokens=thinking_tokens,
            prompt_chars=prompt_chars,
            completion_chars=completion_chars,
            cost_usd=0.0,
        )
        # 计算成本
        llm_usage.cost_usd = compute_cost(
            {
                "role": role,
                "prompt_tokens": llm_usage.prompt_tokens,
                "completion_tokens": llm_usage.completion_tokens,
                "thinking_tokens": llm_usage.thinking_tokens,
            },
            self.config.api_prices,
        )

        if extract_thinking:
            return content, thinking, llm_usage
        return content, llm_usage

    async def close(self):
        for client in self._clients.values():
            await client.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
