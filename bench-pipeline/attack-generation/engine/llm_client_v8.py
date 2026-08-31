"""
engine/llm_client_v8.py — V8 LLM 客户端（从 V7 llm_client.py 精简移植）

支持 generator / answerer / judge / evolver 四个角色独立配置，
内置 retry + concurrency 控制，generator 角色自动提取 thinking。
"""
from __future__ import annotations
import asyncio
import logging
import re
from typing import Optional

from openai import AsyncOpenAI, APIStatusError, APIConnectionError, APITimeoutError

from .config_v8 import V8Config
from .models_v8 import LLMUsage

logger = logging.getLogger(__name__)
REQUEST_TIMEOUT_SECONDS = 180.0


class EmptyResponseError(RuntimeError):
    pass


class LLMClientV8:
    """V8 统一 LLM 客户端"""

    def __init__(self, config: V8Config):
        self.config = config
        self._clients: dict[str, AsyncOpenAI] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}

        for role, api_cfg in config.apis.items():
            self._clients[role] = AsyncOpenAI(
                base_url=api_cfg.base_url,
                api_key=api_cfg.api_key,
            )
            self._semaphores[role] = asyncio.Semaphore(api_cfg.max_concurrency)

    async def chat(
        self,
        role: str,
        messages: list[dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        extract_thinking: bool = False,
    ) -> tuple[str, Optional[str], LLMUsage]:
        """
        发送 chat 请求，返回 (content, thinking, LLMUsage)
        thinking 仅在 extract_thinking=True 且模型支持时有值。
        """
        if role not in self._clients:
            raise ValueError(f"Unknown LLM role: {role!r}. Available: {list(self._clients)}")

        api_cfg = self.config.apis[role]
        client = self._clients[role]
        sem = self._semaphores[role]
        _max_tokens = max_tokens or api_cfg.max_tokens
        _temperature = temperature if temperature is not None else api_cfg.temperature

        prompt_text = "".join(m.get("content", "") for m in messages)
        prompt_chars = len(prompt_text)

        last_exc = None
        response = None
        for attempt in range(3):
            try:
                async with sem:
                    extra_kwargs: dict = {}
                    if api_cfg.provider == "deepseek" and extract_thinking:
                        extra_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
                        extra_kwargs["reasoning_effort"] = "high"
                    elif api_cfg.provider == "ucloud_ds" and extract_thinking:
                        extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}

                    response = await client.chat.completions.create(
                        model=api_cfg.model,
                        messages=messages,
                        max_tokens=_max_tokens,
                        temperature=_temperature,
                        timeout=REQUEST_TIMEOUT_SECONDS,
                        **extra_kwargs,
                    )

                if not response.choices:
                    raise EmptyResponseError("no choices in model response")
                if not (response.choices[0].message.content or "").strip():
                    raise EmptyResponseError("empty model response content")
                break
            except (APIStatusError, APIConnectionError, APITimeoutError, EmptyResponseError) as e:
                last_exc = e
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning(f"[{role}] API error (attempt {attempt+1}/3): {e}. Retry in {wait}s")
                    await asyncio.sleep(wait)
                else:
                    logger.warning(f"[{role}] API error after 3 attempts: {e}")
        else:
            raise RuntimeError(f"[{role}] API failed after 3 retries: {last_exc}")

        choice = response.choices[0]
        content = choice.message.content or ""

        # 提取 thinking
        thinking: Optional[str] = None
        if extract_thinking:
            rc = getattr(choice.message, "reasoning_content", None)
            if rc:
                thinking = rc
            else:
                rv = getattr(choice.message, "reasoning", None)
                if rv:
                    thinking = rv
                else:
                    m = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
                    if m:
                        thinking = m.group(1).strip()
                        content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()

        usage = response.usage
        thinking_tokens = 0
        if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
            thinking_tokens = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0

        llm_usage = LLMUsage(
            model=api_cfg.model,
            role=role,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            thinking_tokens=thinking_tokens,
            prompt_chars=prompt_chars,
            completion_chars=len(content) + len(thinking or ""),
        )

        return content, thinking, llm_usage

    async def close(self):
        for client in self._clients.values():
            await client.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
