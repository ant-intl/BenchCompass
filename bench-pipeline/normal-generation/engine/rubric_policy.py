"""
Rubric policy helpers for Bloom clean questions.

Rubrics are grading criteria, not evidence-retrieval instructions. They must be
usable for both closed-book and open-context answers; otherwise closed-book
validation is unfairly penalized for not "finding material".
"""
from __future__ import annotations

import re
from typing import Iterable


_SOURCE_BOUND_RUBRIC_RE = re.compile(
    r"材料中|参考材料|给定材料|上下文|原文|source[_ -]?quotes?|context|"
    r"根据材料|依据材料|基于材料|结合材料|从材料|在材料|引用|逐字|定位|出处|"
    r"找出材料|找到材料|材料证据|证据引用",
    re.IGNORECASE,
)

_PLACEHOLDER_RUBRIC_RE = re.compile(
    r"要点\s*\d+|核心要点|规则/证据\s*[A-ZＡ-Ｚ]?|证据\s*[A-ZＡ-Ｚ]$|"
    r"规则\s*[A-ZＡ-Ｚ]$|concept\s*\d+|point\s*\d+",
    re.IGNORECASE,
)

_RUBRIC_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"正确(?:找出|找到|定位)(?:参考|给定)?材料中关于?"), "正确说明"),
    (re.compile(r"正确(?:找出|找到|定位)(?:参考|给定)?材料中的?"), "正确说明"),
    (re.compile(r"正确(?:找出|找到|定位)"), "正确说明"),
    (re.compile(r"给出(?:参考|给定)?材料中的?明确"), "说明明确的"),
    (re.compile(r"给出(?:参考|给定)?材料中的?"), "说明"),
    (re.compile(r"基于(?:参考|给定)?材料(?:中)?"), ""),
    (re.compile(r"根据(?:参考|给定)?材料(?:中)?"), ""),
    (re.compile(r"依据(?:参考|给定)?材料(?:中)?"), ""),
    (re.compile(r"结合(?:参考|给定)?材料(?:中)?"), ""),
    (re.compile(r"从(?:参考|给定)?材料(?:中)?"), ""),
    (re.compile(r"在(?:参考|给定)?材料(?:中)?"), ""),
    (re.compile(r"(?:参考|给定)?材料中关于?"), ""),
    (re.compile(r"(?:参考|给定)?材料中的?"), ""),
    (re.compile(r"source[_ -]?quotes?\s*(?:中|里的?)?", re.IGNORECASE), ""),
    (re.compile(r"context\s*(?:中|里的?)?", re.IGNORECASE), ""),
    (re.compile(r"上下文(?:中|里的?)?"), ""),
    (re.compile(r"原文(?:中|里的?)?"), ""),
    (re.compile(r"逐字(?:引用|摘录)?"), ""),
    (re.compile(r"引用(?:依据|证据)?"), "说明依据"),
    (re.compile(r"证据引用"), "依据"),
)


def has_source_bound_rubric(rubric: str) -> bool:
    """Return True if a rubric asks for source lookup/citation rather than answer content."""
    return bool(_SOURCE_BOUND_RUBRIC_RE.search(rubric or ""))


def has_placeholder_rubric(rubric: str) -> bool:
    """Return True for generator placeholders that are not substantive grading criteria."""
    text = (rubric or "").strip()
    if not text:
        return True
    return bool(_PLACEHOLDER_RUBRIC_RE.search(text))


def source_bound_rubrics(rubrics: Iterable[str]) -> list[str]:
    return [str(r).strip() for r in rubrics if has_source_bound_rubric(str(r))]


def placeholder_rubrics(rubrics: Iterable[str]) -> list[str]:
    return [str(r).strip() for r in rubrics if has_placeholder_rubric(str(r))]


def sanitize_rubric_item(rubric: str) -> str:
    """Rewrite a rubric into a source-neutral answer-content criterion."""
    text = str(rubric or "").strip()
    for pattern, repl in _RUBRIC_REPLACEMENTS:
        text = pattern.sub(repl, text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"正确说明关于", "正确说明", text)
    text = re.sub(r"说明明确的关于", "说明明确的", text)
    text = re.sub(r"说明依据依据", "说明依据", text)
    text = re.sub(r"符合对", "符合", text)
    text = text.strip(" ，,；;。")
    return text


def sanitize_rubrics(rubrics: Iterable[str]) -> list[str]:
    """Sanitize and deduplicate rubric items while preserving order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for rubric in rubrics or []:
        item = sanitize_rubric_item(str(rubric))
        if not item:
            continue
        key = re.sub(r"\s+", "", item).lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)
    return cleaned
