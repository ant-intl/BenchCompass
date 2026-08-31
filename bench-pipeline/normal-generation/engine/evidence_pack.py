"""
engine/evidence_pack.py — deterministic evidence-pack construction.

The pack is intentionally lightweight: it records why a few chunks belong
together without requiring embeddings or an LLM pairwise scorer.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from .models import KnowledgeChunk, Question, Slot


_PACK_TARGET_SIZE = {
    "L1": 1,
    "L2": 1,
    "L3": 2,
    "L4": 3,
    "L5": 3,
}


def _meta(chunk: KnowledgeChunk) -> dict[str, Any]:
    return chunk.metadata or {}


def _semantic(chunk: KnowledgeChunk) -> dict[str, Any]:
    return _meta(chunk).get("semantic_profile", {}) or {}


def _as_set(value: Any) -> set[str]:
    if isinstance(value, list):
        return {str(v).strip() for v in value if str(v).strip()}
    if isinstance(value, str) and value.strip():
        return {value.strip()}
    return set()


def _weak_source(chunk: KnowledgeChunk) -> bool:
    roles = _as_set(_semantic(chunk).get("domain_roles"))
    return "document_metadata" in roles


def _relation_score(primary: KnowledgeChunk, candidate: KnowledgeChunk, level: str) -> tuple[float, list[str]]:
    if primary.chunk_id == candidate.chunk_id or _weak_source(candidate):
        return -100.0, []

    p_meta = _meta(primary)
    c_meta = _meta(candidate)
    p_sem = _semantic(primary)
    c_sem = _semantic(candidate)

    score = 0.0
    relations: list[str] = []

    if candidate.chunk_id == p_meta.get("prev_chunk_id"):
        score += 5.0
        relations.append("adjacent_prev")
    if candidate.chunk_id == p_meta.get("next_chunk_id"):
        score += 5.0
        relations.append("adjacent_next")

    if p_meta.get("md_filename") and p_meta.get("md_filename") == c_meta.get("md_filename"):
        score += 2.0
        relations.append("same_document")

    p_rules = _as_set(p_meta.get("rule_ids"))
    c_rules = _as_set(c_meta.get("rule_ids"))
    shared_rules = sorted(p_rules & c_rules)
    if shared_rules:
        score += 4.0
        relations.append("shared_rule_id:" + ",".join(shared_rules[:3]))

    if primary.domain and primary.domain == candidate.domain:
        score += 1.5
        relations.append("same_document_family")

    shared_systems = sorted(_as_set(p_meta.get("systems")) & _as_set(c_meta.get("systems")))
    if shared_systems:
        score += 1.5
        relations.append("shared_system:" + ",".join(shared_systems[:3]))

    shared_currencies = sorted(_as_set(p_meta.get("currencies")) & _as_set(c_meta.get("currencies")))
    if shared_currencies:
        score += 0.8
        relations.append("shared_currency:" + ",".join(shared_currencies[:3]))

    p_heading = p_meta.get("heading_path") if isinstance(p_meta.get("heading_path"), list) else []
    c_heading = c_meta.get("heading_path") if isinstance(c_meta.get("heading_path"), list) else []
    if len(p_heading) >= 2 and len(c_heading) >= 2 and p_heading[:2] == c_heading[:2]:
        score += 1.0
        relations.append("same_heading_parent")

    shared_scenarios = sorted(_as_set(p_sem.get("business_scenarios")) & _as_set(c_sem.get("business_scenarios")))
    if shared_scenarios:
        score += 1.2
        relations.append("shared_business_scenario:" + ",".join(shared_scenarios[:3]))

    c_roles = _as_set(c_sem.get("domain_roles"))
    if "definition" in c_roles:
        score += 0.8
        relations.append("supporting_definition")
    if "field_spec" in c_roles:
        score += 0.8
        relations.append("supporting_field_spec")
    if "exception_or_priority" in c_roles:
        score += 1.2 if level == "L5" else 0.6
        relations.append("supporting_exception_or_priority")
    if "settlement_flow" in c_roles:
        score += 0.6
        relations.append("supporting_settlement_flow")

    flags = candidate.bloom_flags or {}
    if level in {"L4", "L5"} and flags.get("has_multiple_rules"):
        score += 1.0
        relations.append("supports_multi_rule_reasoning")
    if level == "L5" and flags.get("has_conflict_or_exception"):
        score += 1.0
        relations.append("supports_exception_reasoning")

    return score, relations


def _pack_item(chunk: KnowledgeChunk, role: str, relations: list[str] | None = None, score: float = 0.0) -> dict[str, Any]:
    meta = _meta(chunk)
    semantic = _semantic(chunk)
    return {
        "chunk_id": chunk.chunk_id,
        "role": role,
        "relations": relations or [],
        "score": round(score, 3),
        "section_path": chunk.section_path,
        "document_title": meta.get("document_title", ""),
        "document_family": meta.get("document_family", chunk.domain),
        "systems": meta.get("systems", []),
        "currencies": meta.get("currencies", []),
        "rule_ids": meta.get("rule_ids", [])[:8],
        "semantic_profile": {
            "domain_roles": semantic.get("domain_roles", []),
            "business_scenarios": semantic.get("business_scenarios", []),
            "domain_skill_targets": semantic.get("domain_skill_targets", []),
            "evidence_complexity": semantic.get("evidence_complexity", ""),
        },
    }


def build_evidence_pack(
    primary: KnowledgeChunk,
    chunks: list[KnowledgeChunk],
    level: str,
    max_items: int | None = None,
    support_usage_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, explainable evidence pack for a slot."""
    target_size = max_items or _PACK_TARGET_SIZE.get(level, 1)
    target_size = max(1, min(4, int(target_size)))

    candidates: list[tuple[float, KnowledgeChunk, list[str]]] = []
    for candidate in chunks:
        score, relations = _relation_score(primary, candidate, level)
        if score > 0 and relations:
            candidates.append((score, candidate, relations))

    candidates.sort(
        key=lambda item: (
            -item[0],
            (support_usage_counts or {}).get(item[1].chunk_id, 0),
            -float(item[1].prior_score or 0.0),
            item[1].chunk_id,
        )
    )
    selected = candidates[: max(0, target_size - 1)]

    context_chunks = [_pack_item(primary, "primary")]
    context_chunks.extend(
        _pack_item(chunk, "support", relations=relations, score=score)
        for score, chunk, relations in selected
    )
    strategies = sorted({rel.split(":", 1)[0] for _, _, relations in selected for rel in relations})
    return {
        "pack_id": f"pack_{primary.chunk_id}_{level}",
        "primary_chunk_id": primary.chunk_id,
        "level": level,
        "strategy": "single_chunk" if len(context_chunks) == 1 else "+".join(strategies[:8]),
        "context_chunks": context_chunks,
        "pack_rationale": [
            "primary chunk anchors the target question",
            *[
                f"{chunk.chunk_id}: " + "; ".join(relations[:5])
                for _, chunk, relations in selected
            ],
        ],
    }


def attach_evidence_pack(
    blueprint: dict[str, Any],
    primary: KnowledgeChunk,
    chunks: list[KnowledgeChunk],
    level: str,
    support_usage_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Return a blueprint copy with an evidence pack attached."""
    updated = dict(blueprint or {})
    pack = build_evidence_pack(
        primary,
        chunks,
        level,
        support_usage_counts=support_usage_counts,
    )
    updated["evidence_pack"] = pack
    if support_usage_counts is not None:
        for item in pack.get("context_chunks", []):
            if not isinstance(item, dict) or item.get("role") == "primary":
                continue
            cid = str(item.get("chunk_id") or "").strip()
            if cid:
                support_usage_counts[cid] = support_usage_counts.get(cid, 0) + 1
    return updated


def _composite_chunk(
    primary: KnowledgeChunk,
    chunks: list[KnowledgeChunk],
    pack: dict[str, Any] | None = None,
    max_chars_per_chunk: int = 2800,
) -> KnowledgeChunk:
    content_parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = (chunk.content or "").strip()
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + "\n[...truncated...]"
        content_parts.append(f"## Source {idx}: {chunk.section_path}\n{text}")

    composite = replace(
        primary,
        chunk_id=primary.chunk_id,
        content="\n\n".join(content_parts),
        word_count=sum(len(part) for part in content_parts),
        metadata={
            **(primary.metadata or {}),
            "evidence_pack": pack or {},
            "materialized_from_chunk_ids": [chunk.chunk_id for chunk in chunks],
        },
    )
    return composite


def _chunks_from_pack_items(items: list[Any], chunks_by_id: dict[str, KnowledgeChunk]) -> list[KnowledgeChunk]:
    chunks: list[KnowledgeChunk] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        cid = item.get("chunk_id")
        if not cid or cid in seen or cid not in chunks_by_id:
            continue
        seen.add(cid)
        chunks.append(chunks_by_id[cid])
    return chunks


def materialize_evidence_pack(
    slot: Slot,
    chunks_by_id: dict[str, KnowledgeChunk],
    max_chars_per_chunk: int = 2800,
) -> KnowledgeChunk | None:
    """
    Create a composite KnowledgeChunk from the slot's evidence pack.

    The resulting content is raw source snippets with section headings only;
    pack scores and construction rationale remain in metadata, not in context.
    """
    primary = chunks_by_id.get(slot.chunk_id)
    if primary is None:
        return None
    pack = (slot.blueprint or {}).get("evidence_pack", {}) or {}
    items = pack.get("context_chunks") if isinstance(pack, dict) else None
    if not isinstance(items, list) or len(items) <= 1:
        return primary
    chunks = _chunks_from_pack_items(items, chunks_by_id)
    if len(chunks) <= 1:
        return primary
    return _composite_chunk(primary, chunks, pack=pack, max_chars_per_chunk=max_chars_per_chunk)


def materialize_question_context(
    question: Question,
    chunks_by_id: dict[str, KnowledgeChunk],
    slot_to_chunk_id: dict[str, str] | None = None,
    max_chars_per_chunk: int = 2800,
) -> KnowledgeChunk | None:
    """Materialize the context that should be used to QC/validate/bank a question."""
    blueprint = (question.metadata or {}).get("blueprint", {}) or {}
    pack = blueprint.get("evidence_pack", {}) if isinstance(blueprint, dict) else {}
    items = pack.get("context_chunks") if isinstance(pack, dict) else None

    ids: list[str] = []
    for cid in getattr(question, "source_chunk_ids", []) or []:
        if cid in chunks_by_id and cid not in ids:
            ids.append(cid)
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                cid = item.get("chunk_id")
                if cid in chunks_by_id and cid not in ids:
                    ids.append(cid)
    if not ids and slot_to_chunk_id:
        cid = slot_to_chunk_id.get(question.slot_id)
        if cid in chunks_by_id:
            ids.append(cid)
    if not ids:
        return None

    primary = chunks_by_id[ids[0]]
    chunks = [chunks_by_id[cid] for cid in ids if cid in chunks_by_id]
    if len(chunks) <= 1:
        return primary
    return _composite_chunk(primary, chunks, pack=pack, max_chars_per_chunk=max_chars_per_chunk)
