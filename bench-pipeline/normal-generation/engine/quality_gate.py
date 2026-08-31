"""
engine/quality_gate.py — LLM-based quality gate for HARD entries

替代 tools/cfuse_validator.py（cfuse CLI），直接通过 LLM API 验证题目质量。
支持 openrouter / deepseek / codefuse 等任何 OpenAI 兼容端点。

验证逻辑（四重验证）：
  1. 模型回答验证
  2. 矛盾检查
  3. 答案支撑验证
  4. 评分系统误判检查

输出：
  - output/{exp_id}/quality_gate/qg_results.jsonl   (checkpoint + 最终结果)
  - output/{exp_id}/dataset/all_valid.jsonl + csv
  - output/{exp_id}/dataset/invalid.jsonl + csv
"""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional

import httpx
from openai import AsyncOpenAI, APIStatusError, APIConnectionError, APITimeoutError

from .jsonl import load_jsonl

logger = logging.getLogger(__name__)

# ─── 最大并发（外部可通过 config 覆盖）────────────────────────────────────────
_DEFAULT_MAX_CONCURRENCY = 3
_DEFAULT_TIMEOUT = 120  # seconds per call
_RETRY_COUNT = 3


def _is_ucloud_provider(provider: str) -> bool:
    return (provider or "").lower().startswith("ucloud")

# ─── Prompt ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """你是一位专业的题目质量审核专家。对给定的题目进行四重严格验证，判定其是否存在逻辑缺陷或答案支撑不足的问题。

## 步骤

1. **模型回答验证**：对比模型答案与正确答案，若不一致则结合模型回答进行推理验证，判定是模型回答错误还是题目本身存在缺陷

2. **矛盾检查**：检查题目陈述本身是否存在逻辑矛盾；检查已知条件之间是否相互冲突；检查问题与条件是否指向不一致的目标

3. **答案支撑验证**：验证答案是否能直接从context和hint中找到明确依据；检查是否存在context/hint未覆盖但答案需要的隐含假设；判定答案与context+hint的关联强度（直接支撑/间接推断/无法支撑）

4. **评分系统误判检查**：核查自动评分（0/1/2分）是否准确反映了模型的实际作答质量。需判断：
   - 模型回答是否与正确答案「语义等价」但因措辞/格式差异被打了低分？
   - 模型回答是否「核心要点正确」但因未覆盖次要细节被扣分？
   - 是否存在「关键词匹配失败」导致的误判（模型实质正确但分数异常低）？
   若发现上述情形，在「评分误判」字段填"是｜<具体原因>"。

## 输出格式（严格遵守，便于程序解析）

```
结论：【题目有效】
依据：<关键证据和分析，100字以内>
缺陷定位：无
评分误判：否
```
或
```
结论：【题目有效】
依据：<关键证据和分析，100字以内>
缺陷定位：无
评分误判：是｜<具体描述>
```
或
```
结论：【题目存在缺陷】
依据：<关键证据和分析，100字以内>
缺陷定位：<问题位置、性质及严重程度>
评分误判：否
```

**注意**：
- 评分误判=是 与 结论（题目是否有效）相互独立
- 判定标准从严：任何逻辑断层、支撑不足均视为缺陷
- 不修改题目，仅执行验证和判定"""


def _build_prompt(entry: dict) -> str:
    qid = entry.get("qid", "")
    level = entry.get("level", "")
    cat = entry.get("v7_category", "")
    q_type = entry.get("question_type", "")
    body = entry.get("body", "")
    answer = entry.get("answer", "")
    hint = entry.get("hint", "") or ""
    explanation = entry.get("explanation", "") or ""
    context = entry.get("context", "") or ""

    ctx_eval = entry.get("context_result") or entry.get("open_result") or {}
    hint_eval = entry.get("hint_result") or {}

    ctx_ans = ctx_eval.get("model_answer", "(无)") if ctx_eval else "(无)"
    hint_ans = hint_eval.get("model_answer", "(无)") if hint_eval else "(无)"
    ctx_score = ctx_eval.get("score", "?") if ctx_eval else "?"
    hint_score = hint_eval.get("score", "?") if hint_eval else "?"

    ctx_snippet = context[:1500]
    if len(context) > 1500:
        ctx_snippet += "\n... [截断，仅显示前1500字]"

    return f"""## 待验证题目

**题目 ID**：{qid}
**难度层**：{level}  **类别**：{cat}  **题型**：{q_type}

---
### 参考材料（Context）
{ctx_snippet}

---
### 题干
{body}

### 正确答案
{answer}

### 出题者解析
{explanation if explanation else "(未提供)"}

### Hint
{hint if hint else "(无)"}

---
### 评测模型的实际回答

**Context-only 模型回答**（score={ctx_score}）：
{ctx_ans}

**Context+Hint 模型回答**（score={hint_score}）：
{hint_ans}

---
请按照系统提示中规定的格式，对以上题目执行四重验证并输出结论。"""


def _parse_result(text: str) -> dict:
    """解析 LLM 返回的结构化字段。"""
    # 剥离 <think> 块
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    verdict = "unknown"
    basis = ""
    defect = ""
    judge_misjudge = "unknown"
    judge_misjudge_detail = ""

    m = re.search(r"结论[：:]\s*【?(题目有效|题目存在缺陷)】?", clean)
    if m:
        verdict = m.group(1)

    m = re.search(r"依据[：:]\s*(.+?)(?=\n缺陷定位|\n评分误判|$)", clean, re.DOTALL)
    if m:
        basis = m.group(1).strip().replace("\n", " ")[:300]

    m = re.search(r"缺陷定位[：:]\s*(.+?)(?=\n评分误判|$)", clean, re.DOTALL)
    if m:
        defect = m.group(1).strip().replace("\n", " ")[:300]

    m = re.search(r"评分误判[：:]\s*(.+?)(?:\n|$)", clean)
    if m:
        raw = m.group(1).strip()
        if raw.startswith("是"):
            judge_misjudge = "是"
            dm = re.match(r"是[｜|：:]+\s*(.+)", raw)
            if dm:
                judge_misjudge_detail = dm.group(1).strip()[:300]
        elif raw.startswith("否"):
            judge_misjudge = "否"
    elif re.search(r"评分系统误判", clean):
        judge_misjudge = "是"

    return {
        "verdict": verdict,
        "basis": basis,
        "defect": defect,
        "judge_misjudge": judge_misjudge,
        "judge_misjudge_detail": judge_misjudge_detail,
    }


# ─── LLM 调用 ────────────────────────────────────────────────────────────────

class QualityGateClient:
    """轻量 async 客户端，与 LLMClient 对齐但独立（避免角色配置耦合）。"""

    def __init__(self, base_url: str, api_key: str, model: str,
                 max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
                 max_tokens: int = 4096, temperature: float = 0.1,
                 provider: str = ""):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.provider = provider
        client_kwargs = {}
        if _is_ucloud_provider(provider):
            client_kwargs["http_client"] = httpx.AsyncClient(trust_env=False)
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key, **client_kwargs)
        self._sem = asyncio.Semaphore(max_concurrency)

    async def call(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        last_exc = None
        for attempt in range(_RETRY_COUNT):
            try:
                extra_kwargs = {}
                if _is_ucloud_provider(self.provider):
                    extra_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                async with self._sem:
                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            max_tokens=self.max_tokens,
                            temperature=self.temperature,
                            timeout=_DEFAULT_TIMEOUT,
                            **extra_kwargs,
                        ),
                        timeout=_DEFAULT_TIMEOUT + 10,
                    )
                content = resp.choices[0].message.content or ""
                # 剥离 <think> 块（Qwen3 等）
                content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()
                return content
            except (APIStatusError, APIConnectionError, APITimeoutError, asyncio.TimeoutError) as e:
                last_exc = e
                wait = 2 ** attempt
                logger.warning(f"[quality_gate] API error (attempt {attempt+1}): {e}. Retry in {wait}s")
                await asyncio.sleep(wait)
        raise RuntimeError(f"[quality_gate] API failed after {_RETRY_COUNT} retries: {last_exc}")

    async def close(self):
        await self._client.close()


# ─── 主验证流程 ───────────────────────────────────────────────────────────────

async def run_quality_gate(
    exp_dir: Path,
    output_dir: Path,
    qg_cfg: dict,
    categories: set[str] | None = None,
    resume: bool = True,
) -> list[dict]:
    """
    对 bank.jsonl 中指定类别的 done 条目执行质量验证。

    Args:
        exp_dir:    实验目录（含 bank.jsonl）
        output_dir: 输出目录（quality_gate/ 子目录会自动创建）
        qg_cfg:     quality_gate 配置 dict，含 base_url/api_key/model 等
        categories: 需要验证的类别（默认 HARD_EXTREME + HARD_L234）
        resume:     是否断点续传

    Returns:
        List of result dicts with qg fields merged.
    """
    if categories is None:
        categories = {"HARD_EXTREME", "HARD_L234"}

    qg_dir = output_dir / "quality_gate"
    qg_dir.mkdir(parents=True, exist_ok=True)
    chk_path = qg_dir / "qg_results.jsonl"

    # 加载 bank
    bank_path = exp_dir / "bank.jsonl"
    if not bank_path.exists():
        raise FileNotFoundError(f"bank.jsonl not found: {bank_path}")

    entries = []
    for e in load_jsonl(bank_path):
        if e.get("v7_category") in categories and e.get("status") == "done":
            entries.append(e)

    logger.info(f"[quality_gate] 加载题目: {len(entries)} 条 ({sorted(categories)})")

    # 加载 checkpoint
    done: dict[str, dict] = {}
    if resume and chk_path.exists():
        for r in load_jsonl(chk_path):
            done[r["qid"]] = r
        logger.info(f"[quality_gate] Resume: 已完成 {len(done)} 条，跳过")

    pending = [e for e in entries if e["qid"] not in done]
    logger.info(f"[quality_gate] 待处理: {len(pending)} 条")

    if not pending:
        logger.info("[quality_gate] 全部已完成")
        return list(done.values())

    # 初始化客户端
    client = QualityGateClient(
        base_url=qg_cfg.get("base_url", "https://openrouter.ai/api/v1"),
        api_key=qg_cfg.get("api_key", ""),
        model=qg_cfg.get("model", ""),
        max_concurrency=qg_cfg.get("max_concurrency", _DEFAULT_MAX_CONCURRENCY),
        max_tokens=qg_cfg.get("max_tokens", 4096),
        temperature=qg_cfg.get("temperature", 0.1),
        provider=qg_cfg.get("provider", ""),
    )

    results = list(done.values())

    async def _process_one(entry: dict, idx: int, total: int) -> dict:
        qid = entry["qid"]
        cat = entry.get("v7_category", "")
        level = entry.get("level", "")
        t0 = time.time()
        try:
            prompt = _build_prompt(entry)
            raw = await client.call(prompt)
            parsed = _parse_result(raw)
            elapsed = time.time() - t0

            mj = "🔍" if parsed["judge_misjudge"] == "是" else ""
            verdict_icon = "✓" if parsed["verdict"] == "题目有效" else ("⚠" if parsed["verdict"] == "题目存在缺陷" else "?")
            logger.info(f"[{idx}/{total}] {qid} [{cat} {level}] {verdict_icon}【{parsed['verdict']}】{mj} ({elapsed:.1f}s)")

            rec = {
                "qid": qid,
                "v7_category": cat,
                "level": level,
                "qg_status": "ok",
                **parsed,
            }
        except Exception as exc:
            elapsed = time.time() - t0
            logger.warning(f"[{idx}/{total}] {qid} ✗ {exc} ({elapsed:.1f}s)")
            rec = {
                "qid": qid,
                "v7_category": cat,
                "level": level,
                "qg_status": f"failed:{exc}",
                "verdict": "unknown",
                "basis": "",
                "defect": "",
                "judge_misjudge": "unknown",
                "judge_misjudge_detail": "",
            }

        # 写 checkpoint
        with chk_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    # 并发处理
    tasks = [_process_one(e, i + 1, len(pending)) for i, e in enumerate(pending)]
    new_results = await asyncio.gather(*tasks)
    results.extend(new_results)

    await client.close()

    _print_qg_summary(results)
    return results


def _print_qg_summary(results: list[dict]) -> None:
    from collections import Counter
    verdicts = Counter(r.get("verdict", "unknown") for r in results)
    mj_yes = sum(1 for r in results if r.get("judge_misjudge") == "是")
    total = len(results)
    logger.info("\n=== Quality Gate 汇总 ===")
    logger.info(f"总验证: {total}")
    for v, n in sorted(verdicts.items()):
        pct = round(n / total * 100) if total else 0
        icon = "✓" if v == "题目有效" else ("⚠" if v == "题目存在缺陷" else "?")
        logger.info(f"  {icon} {v:<12}: {n} ({pct}%)")
    if mj_yes:
        logger.info(f"  🔍 评分系统误判: {mj_yes} 条 → 将降级至 MEDIUM_L234")
