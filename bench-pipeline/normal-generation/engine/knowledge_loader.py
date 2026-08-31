"""
engine/knowledge_loader.py — Step 0: 知识库加载
支持 wiki(.md) 和 plain_text，FAQ 自动转换为段落
"""
from __future__ import annotations
import csv
import hashlib
import html
import json
import logging
import re
from pathlib import Path
from typing import Optional

from .config_loader import ExperimentConfig, KnowledgeSourceConfig
from .models import KnowledgeChunk, SourceType

logger = logging.getLogger(__name__)


# ─── FAQ 转换 ─────────────────────────────────────────────────────────────────

def normalize_faq(text: str, faq_pattern: str = r"^(Q|问)[：:]") -> str:
    """
    将 FAQ 格式（Q: ... A: ...）转换为连续叙述段落。
    仅转换匹配 faq_pattern 的块，其余原样保留。
    """
    lines = text.splitlines()
    output: list[str] = []
    i = 0
    pat_q = re.compile(faq_pattern, re.MULTILINE)
    pat_a = re.compile(r"^(A|答)[：:]", re.MULTILINE)

    while i < len(lines):
        line = lines[i]
        if pat_q.match(line.strip()):
            # 提取问题文本
            q_text = pat_q.sub("", line.strip()).strip()
            i += 1
            # 收集答案行
            a_lines: list[str] = []
            while i < len(lines):
                a_line = lines[i]
                if pat_a.match(a_line.strip()):
                    a_text = pat_a.sub("", a_line.strip()).strip()
                    a_lines.append(a_text)
                    i += 1
                elif a_lines and not a_line.strip():
                    # 空行结束答案块
                    break
                elif a_lines:
                    a_lines.append(a_line.strip())
                    i += 1
                else:
                    break
            answer_text = " ".join(a_lines)
            output.append(f"{q_text}：{answer_text}")
        else:
            output.append(line)
            i += 1

    return "\n".join(output)


# ─── Wiki 加载 ───────────────────────────────────────────────────────────────

def _split_by_heading(content: str, level: int) -> list[tuple[str, str]]:
    """按 Markdown heading level 拆分，返回 [(heading, section_text), ...]"""
    pattern = rf"^(#{{{level}}}\s+.+)$"
    parts: list[tuple[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in content.splitlines():
        if re.match(pattern, line.strip()):
            if current_lines or current_heading:
                parts.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line.strip().lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines or current_heading:
        parts.append((current_heading, "\n".join(current_lines).strip()))

    return parts


def _extract_frontmatter_tags(content: str) -> tuple[list[str], str, str]:
    """提取 YAML frontmatter 中的 tags 和 domain，返回 (tags, domain, content_without_frontmatter)"""
    tags: list[str] = []
    domain = ""
    if content.startswith("---"):
        end = content.find("---", 3)
        if end != -1:
            fm = content[3:end].strip()
            body = content[end + 3:].strip()
            for line in fm.splitlines():
                if line.startswith("tags:"):
                    raw_tags = line.split(":", 1)[1].strip()
                    tags = [t.strip().strip("[]\"'") for t in raw_tags.split(",") if t.strip()]
                elif line.startswith("domain:"):
                    domain = line.split(":", 1)[1].strip().strip("\"'")
            return tags, domain, body
    return tags, domain, content


# ─── Markdown corpus 加载辅助函数 ────────────────────────────────────────────

_HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
_HTML_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_HTML_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_LOW_VALUE_HEADING_RE = re.compile(
    r"(table of content|contents|amendment summary|revision history|legal notice|"
    r"disclaimer|contact|copyright|list of publicly available resources|目录|修订|"
    r"修訂|免责声明|免責聲明|联系|聯絡)",
    re.IGNORECASE,
)
_LOW_VALUE_TEXT_MARKERS = (
    "made available publicly for general information purposes only",
    "does not warrant that all, or any part of, the information provided",
)


def _clean_html_cell(cell: str) -> str:
    cell = re.sub(r"<br\s*/?>", "\n", cell, flags=re.IGNORECASE)
    cell = _HTML_TAG_RE.sub("", cell)
    cell = html.unescape(cell).replace("\xa0", " ")
    return " ".join(cell.split())


def _convert_html_table(match: re.Match[str]) -> str:
    rows: list[list[str]] = []
    for row_html in _HTML_ROW_RE.findall(match.group(0)):
        cells = [_clean_html_cell(c) for c in _HTML_CELL_RE.findall(row_html)]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""

    max_cols = max(len(row) for row in rows)
    padded = [row + [""] * (max_cols - len(row)) for row in rows]
    md_lines = ["| " + " | ".join(padded[0]) + " |"]
    md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    for row in padded[1:]:
        md_lines.append("| " + " | ".join(row) + " |")
    return "\n" + "\n".join(md_lines) + "\n"


def _normalize_markdown_ocr(raw: str) -> str:
    """Normalize OCR markdown while preserving source wording as much as possible."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _HTML_TABLE_RE.sub(_convert_html_table, text)
    text = html.unescape(text).replace("\xa0", " ")

    cleaned: list[str] = []
    blank_seen = 0
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"!\[[^\]]*]\([^)]*\)", stripped):
            continue
        if re.fullmatch(r"<img\b[^>]*>", stripped, flags=re.IGNORECASE):
            continue
        if not stripped:
            blank_seen += 1
            if blank_seen > 2:
                continue
        else:
            blank_seen = 0
        cleaned.append(line.rstrip())
    return "\n".join(cleaned).strip()


def _load_audit_rows(root: Path, source: KnowledgeSourceConfig) -> dict[str, dict[str, str]]:
    if not getattr(source, "use_audit_filter", True):
        return {}

    audit_raw = source.audit_csv or "ocr_context_audit.csv"
    audit_path = Path(audit_raw).expanduser()
    if not audit_path.is_absolute():
        audit_path = root / audit_path
    if not audit_path.exists():
        return {}

    include_status = set(source.include_status or ["retained"])
    exclude_status = set(source.exclude_status or [])
    rows: dict[str, dict[str, str]] = {}
    with open(audit_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            filename = (row.get("md_filename") or "").strip()
            if not filename:
                continue
            status = (row.get("status") or "").strip()
            if include_status and status not in include_status:
                continue
            if exclude_status and status in exclude_status:
                continue
            rows[filename] = {k: (v or "").strip() for k, v in row.items()}
    return rows


def _infer_document_family(filename: str, row: dict[str, str]) -> str:
    haystack = " ".join([
        filename,
        row.get("title", ""),
        row.get("source", ""),
        row.get("category", ""),
        row.get("source_pdf", ""),
    ]).lower()
    if "fps-rules" in haystack or ("fps" in haystack and "rules" in haystack) or ("faster payment system" in haystack and "rules" in haystack):
        return "FPS_RULES"
    if "clearing-house-rules" in haystack or "clearing house rules" in haystack:
        return "CHATS_RULES"
    if "chats-disclosure" in haystack or ("pfmi" in haystack and "chats" in haystack):
        return "CHATS_DISCLOSURE"
    if "common-qr" in haystack or "qr-code" in haystack or "二维码" in haystack:
        return "QR_SPEC"
    if "iso20022" in haystack or "iso 20022" in haystack:
        return "ISO20022"
    if "swift" in haystack:
        return "SWIFT_ISO20022"
    if "aml" in haystack or "反洗钱" in haystack or "pep" in haystack or "政治人物" in haystack:
        return "HKMA_AML"
    if "支付清算理论" in haystack:
        return "PAYMENT_CLEARING_TEXTBOOK"
    if "bis" in haystack or filename[:3] in {"107", "108", "109", "110"}:
        return "BIS_CROSS_BORDER_PAYMENTS"
    if "icc" in haystack:
        return "ICC_TRADE_FINANCE"
    if "certicm" in haystack or "awardicm" in haystack:
        return "ICM_SYLLABUS"
    return row.get("category") or row.get("source") or "UNKNOWN"


def _infer_systems(filename: str, row: dict[str, str], text: str) -> list[str]:
    haystack = " ".join([filename, row.get("title", ""), row.get("source_pdf", ""), text[:4000]]).lower()
    systems: list[str] = []
    checks = [
        ("FPS", ("fps", "faster payment system", "轉數快", "转数快")),
        ("CHATS", ("chats", "clearing house automated transfer system")),
        ("ISO20022", ("iso 20022", "iso20022")),
        ("SWIFT", ("swift",)),
        ("QR_CODE", ("qr code", "qr-code", "二维码", "二維碼")),
        ("CIPS", ("cips", "人民币跨境支付系统")),
        ("CNAPS", ("cnaps", "大额支付系统", "小额支付系统")),
        ("RMB_BUSINESS", ("renminbi", "rmb", "人民币", "人民幣")),
    ]
    for label, needles in checks:
        if any(n in haystack for n in needles):
            systems.append(label)
    return systems


def _infer_currency(filename: str, row: dict[str, str], text: str) -> list[str]:
    haystack = " ".join([filename, row.get("title", ""), row.get("source_pdf", ""), text[:4000]]).lower()
    currencies: list[str] = []
    checks = [
        ("HKD", ("hkd", "hong kong dollar", "港元", "港币", "港幣")),
        ("RMB", ("rmb", "renminbi", "人民币", "人民幣", "数字人民币")),
        ("USD", ("usd", "us dollar", "美元")),
        ("EUR", ("eur", "euro", "欧元", "歐元")),
    ]
    for label, needles in checks:
        if any(n in haystack for n in needles):
            currencies.append(label)
    return currencies


def _extract_rule_ids(text: str, heading_path: list[str]) -> list[str]:
    patterns = [
        r"\bRule\s+\d+(?:\.\d+)*(?:\([a-z0-9]+\))*\b",
        r"\bRules\s+\d+(?:\.\d+)*(?:\s+to\s+\d+(?:\.\d+)*)?\b",
        r"\bSection\s+[A-Z]?\d+(?:\.\d+)*\b",
        r"\bPart\s+[IVXLC]+(?:\s+[A-Z][A-Za-z]+)?\b",
        r"第[一二三四五六七八九十百千0-9]+[条條章节節]",
    ]
    values: list[str] = []
    for pattern in patterns:
        values.extend(re.findall(pattern, text, flags=re.IGNORECASE))
    for heading in heading_path:
        m = re.match(r"^(\d+(?:\.\d+)+)", heading)
        if m:
            values.append(m.group(1))
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        normalized = " ".join(str(value).split())
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            deduped.append(normalized)
    return deduped[:20]


def _split_markdown_sections(text: str) -> list[tuple[list[str], int, int, str]]:
    sections: list[tuple[list[str], int, int, str]] = []
    lines = text.splitlines()
    heading_stack: list[str] = []
    current_path: list[str] = []
    current_lines: list[str] = []
    current_start = 1

    def flush(end_line: int) -> None:
        nonlocal current_lines, current_path, current_start
        block = "\n".join(current_lines).strip()
        if block:
            sections.append((list(current_path), current_start, end_line, block))
        current_lines = []

    for line_no, line in enumerate(lines, start=1):
        heading = _HEADING_RE.match(line)
        if heading:
            if current_lines:
                flush(line_no - 1)
            level = len(heading.group(1))
            title = heading.group(2).strip()
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
            current_path = list(heading_stack)
            current_lines = [line]
            current_start = line_no
            continue

        if current_lines or line.strip():
            if not current_lines:
                current_start = line_no
                current_path = list(heading_stack)
            current_lines.append(line)

    if current_lines:
        flush(len(lines))
    return sections


def _paragraph_blocks(text: str) -> list[tuple[int, str]]:
    blocks: list[tuple[int, str]] = []
    lines = text.splitlines()
    buf: list[str] = []
    start = 1
    for offset, line in enumerate(lines, start=1):
        if not line.strip() and buf:
            blocks.append((start, "\n".join(buf).strip()))
            buf = []
            continue
        if line.strip():
            if not buf:
                start = offset
            buf.append(line)
    if buf:
        blocks.append((start, "\n".join(buf).strip()))
    return blocks


def _split_long_block(text: str, start_line: int, max_chars: int) -> list[tuple[int, int, str]]:
    if len(text) <= max_chars:
        return [(start_line, start_line + len(text.splitlines()) - 1, text)]

    chunks: list[tuple[int, int, str]] = []
    buf: list[str] = []
    buf_start = start_line
    buf_end = start_line

    def split_oversized_block(block_text: str, block_start: int) -> None:
        block_lines = block_text.splitlines()
        window: list[str] = []
        window_start = block_start
        for idx, block_line in enumerate(block_lines):
            candidate_line = "\n".join([*window, block_line]) if window else block_line
            if window and len(candidate_line) > max_chars:
                window_end = block_start + idx - 1
                chunks.append((window_start, window_end, "\n".join(window).strip()))
                window = [block_line]
                window_start = block_start + idx
            else:
                window.append(block_line)
        if window:
            chunks.append((window_start, window_start + len(window) - 1, "\n".join(window).strip()))

    for rel_start, block in _paragraph_blocks(text):
        block_start = start_line + rel_start - 1
        block_end = block_start + len(block.splitlines()) - 1
        if len(block) > max_chars:
            if buf:
                chunks.append((buf_start, buf_end, "\n\n".join(buf).strip()))
                buf = []
            split_oversized_block(block, block_start)
            continue

        candidate = "\n\n".join([*buf, block]) if buf else block
        if buf and len(candidate) > max_chars:
            chunks.append((buf_start, buf_end, "\n\n".join(buf).strip()))
            buf = [block]
            buf_start = block_start
            buf_end = block_end
        else:
            if not buf:
                buf_start = block_start
            buf.append(block)
            buf_end = block_end
    if buf:
        chunks.append((buf_start, buf_end, "\n\n".join(buf).strip()))
    return chunks


def _is_low_value_section(heading_path: list[str], text: str) -> bool:
    if any(_LOW_VALUE_HEADING_RE.search(title) for title in heading_path if title):
        return True
    lower = text[:1200].lower()
    return all(marker in lower for marker in _LOW_VALUE_TEXT_MARKERS)


def load_markdown_corpus(source: KnowledgeSourceConfig) -> list[KnowledgeChunk]:
    """Load OCR markdown documents with audit filtering and structured metadata."""
    chunks: list[KnowledgeChunk] = []
    root = Path(source.path)
    if not root.exists():
        logger.warning(f"Markdown corpus path not found: {root}")
        return chunks

    audit_rows = _load_audit_rows(root, source)
    md_files = [
        p for p in sorted(root.rglob("*.md"))
        if p.name != "README.md" and not p.name.startswith(".")
    ]
    logger.info(
        f"[knowledge_loader] Found {len(md_files)} markdown files in {root}; "
        f"audit filter rows={len(audit_rows)}"
    )

    for md_file in md_files:
        rel_path = md_file.relative_to(root)
        row = audit_rows.get(md_file.name, {})
        if audit_rows and not row:
            continue

        try:
            raw = md_file.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Cannot read {md_file}: {e}")
            continue

        body = _normalize_markdown_ocr(raw)
        if not body:
            continue

        doc_title = row.get("title") or rel_path.stem
        doc_family = _infer_document_family(md_file.name, row)
        systems = _infer_systems(md_file.name, row, body)
        currencies = _infer_currency(md_file.name, row, body)
        base_tags = [
            "markdown_corpus",
            row.get("source", ""),
            row.get("category", ""),
            doc_family,
            *systems,
            *currencies,
        ]
        tags = [t for t in base_tags if t]
        doc_chunks: list[KnowledgeChunk] = []

        for heading_path, start_line, end_line, section_text in _split_markdown_sections(body):
            if _is_low_value_section(heading_path, section_text):
                continue

            split_blocks = _split_long_block(
                section_text,
                start_line=start_line,
                max_chars=max(source.chunk_size, source.min_word_count),
            )
            for sub_idx, (c_start, c_end, c_text) in enumerate(split_blocks):
                c_text = c_text.strip()
                if len(c_text) < source.min_word_count:
                    continue
                if source.max_chunks_per_file and len(doc_chunks) >= source.max_chunks_per_file:
                    break

                heading_label = " > ".join(heading_path)
                section_path = f"{doc_title} > {heading_label}" if heading_label else doc_title
                if sub_idx:
                    section_path = f"{section_path} > part {sub_idx + 1}"
                chunk_id = hashlib.md5(
                    f"{source.id}:{rel_path}:{c_start}:{c_end}:{sub_idx}".encode()
                ).hexdigest()[:12]
                rule_ids = _extract_rule_ids(c_text, heading_path)
                metadata = {
                    "document_id": rel_path.stem,
                    "md_filename": md_file.name,
                    "source_pdf": row.get("source_pdf", ""),
                    "document_title": doc_title,
                    "source_name": row.get("source", ""),
                    "category": row.get("category", ""),
                    "audit_status": row.get("status", ""),
                    "audit_reason": row.get("reason", ""),
                    "recommended_use": row.get("recommended_use", ""),
                    "document_family": doc_family,
                    "systems": systems,
                    "currencies": currencies,
                    "heading_path": heading_path,
                    "heading_depth": len(heading_path),
                    "rule_ids": rule_ids,
                    "start_line": c_start,
                    "end_line": c_end,
                    "chunk_index_in_doc": len(doc_chunks),
                    "prev_chunk_id": "",
                    "next_chunk_id": "",
                }

                doc_chunks.append(KnowledgeChunk(
                    chunk_id=chunk_id,
                    source_id=source.id,
                    source_type=SourceType.MARKDOWN_CORPUS,
                    content=c_text,
                    kb_line_range=(c_start, c_end),
                    section_path=section_path,
                    tags=tags,
                    domain=doc_family,
                    word_count=len(c_text),
                    metadata=metadata,
                ))

            if source.max_chunks_per_file and len(doc_chunks) >= source.max_chunks_per_file:
                break

        for idx, chunk in enumerate(doc_chunks):
            chunk.metadata["chunk_index_in_doc"] = idx
            if idx > 0:
                chunk.metadata["prev_chunk_id"] = doc_chunks[idx - 1].chunk_id
            if idx + 1 < len(doc_chunks):
                chunk.metadata["next_chunk_id"] = doc_chunks[idx + 1].chunk_id

        chunks.extend(doc_chunks)
        if source.max_chunks and len(chunks) >= source.max_chunks:
            chunks = chunks[: source.max_chunks]
            break

    logger.info(f"[knowledge_loader] Loaded {len(chunks)} chunks from markdown_corpus {source.id}")
    return chunks


def load_wiki(
    source: KnowledgeSourceConfig,
    faq_pattern: str = r"^(Q|问)[：:]",
    normalize_faq_flag: bool = True,
) -> list[KnowledgeChunk]:
    chunks: list[KnowledgeChunk] = []
    root = Path(source.path)
    if not root.exists():
        logger.warning(f"Wiki path not found: {root}")
        return chunks

    md_files = list(root.rglob("*.md"))
    logger.info(f"[knowledge_loader] Found {len(md_files)} .md files in {root}")

    for md_file in sorted(md_files):
        try:
            raw = md_file.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Cannot read {md_file}: {e}")
            continue

        tags, domain, body = _extract_frontmatter_tags(raw)

        # tag 过滤
        if source.filter_tags:
            if not any(t in tags for t in source.filter_tags):
                continue

        if normalize_faq_flag:
            body = normalize_faq(body, faq_pattern)

        # 计算基准行偏移（frontmatter 占的行数）
        fm_lines = len(raw.splitlines()) - len(body.splitlines())

        # 确定拆分策略
        strategy = source.chunk_strategy
        if strategy == "page":
            sections = [("", body)]
        elif strategy == "h2_section":
            sections = _split_by_heading(body, 2) or [("", body)]
        elif strategy == "h3_section":
            sections = _split_by_heading(body, 3) or [("", body)]
        else:
            sections = [("", body)]

        rel_path = md_file.relative_to(root)
        current_line = fm_lines

        for heading, sec_text in sections:
            sec_text = sec_text.strip()
            if not sec_text:
                continue
            word_count = len(sec_text)
            if word_count < source.min_word_count:
                current_line += len(sec_text.splitlines())
                continue

            sec_lines = sec_text.splitlines()
            start_line = current_line
            end_line = current_line + len(sec_lines)
            current_line = end_line

            chunk_id = hashlib.md5(
                f"{source.id}:{rel_path}:{heading}:{start_line}".encode()
            ).hexdigest()[:12]

            section_path = f"{rel_path.stem} > {heading}" if heading else str(rel_path.stem)

            chunks.append(KnowledgeChunk(
                chunk_id=chunk_id,
                source_id=source.id,
                source_type=SourceType.WIKI,
                content=sec_text,
                kb_line_range=(start_line, end_line),
                section_path=section_path,
                tags=tags,
                domain=domain,
                word_count=word_count,
            ))

    logger.info(f"[knowledge_loader] Loaded {len(chunks)} chunks from wiki {source.id}")
    return chunks


# ─── Plain Text 加载 ──────────────────────────────────────────────────────────

def load_plain_text(
    source: KnowledgeSourceConfig,
    faq_pattern: str = r"^(Q|问)[：:]",
    normalize_faq_flag: bool = True,
) -> list[KnowledgeChunk]:
    chunks: list[KnowledgeChunk] = []
    path = Path(source.path)
    if not path.exists():
        logger.warning(f"Plain text path not found: {path}")
        return chunks

    files = [path] if path.is_file() else list(path.rglob("*.txt")) + list(path.rglob("*.md"))
    logger.info(f"[knowledge_loader] Found {len(files)} text files in {path}")

    for txt_file in sorted(files):
        try:
            raw = txt_file.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Cannot read {txt_file}: {e}")
            continue

        if normalize_faq_flag:
            raw = normalize_faq(raw, faq_pattern)

        # 按空行+标题切分段落
        paragraphs: list[tuple[int, str]] = []  # (start_line, text)
        lines = raw.splitlines()
        current: list[str] = []
        start: int = 0

        for i, line in enumerate(lines):
            is_heading = re.match(r"^#{1,4}\s", line)
            if (not line.strip() or is_heading) and current:
                paragraphs.append((start, "\n".join(current)))
                current = []
                start = i + 1
            if line.strip():
                if not current:
                    start = i
                current.append(line)
        if current:
            paragraphs.append((start, "\n".join(current)))

        # 合并段落到 chunk_size
        chunk_size = source.chunk_size
        overlap = source.chunk_overlap
        merged: list[tuple[int, str]] = []
        buf_lines: list[str] = []
        buf_start = 0

        for p_start, p_text in paragraphs:
            p_lines = p_text.splitlines()
            if len("\n".join(buf_lines)) + len(p_text) > chunk_size and buf_lines:
                merged.append((buf_start, "\n".join(buf_lines)))
                # overlap: 保留末尾 overlap 个字符
                tail = "\n".join(buf_lines)[-overlap:]
                buf_lines = tail.splitlines() if tail else []
                buf_start = p_start
            if not buf_lines:
                buf_start = p_start
            buf_lines.extend(p_lines)

        if buf_lines:
            merged.append((buf_start, "\n".join(buf_lines)))

        rel = txt_file.relative_to(path.parent if path.is_file() else path)

        for c_start, c_text in merged:
            c_text = c_text.strip()
            if len(c_text) < source.min_word_count:
                continue
            c_lines = c_text.splitlines()
            chunk_id = hashlib.md5(
                f"{source.id}:{rel}:{c_start}".encode()
            ).hexdigest()[:12]

            chunks.append(KnowledgeChunk(
                chunk_id=chunk_id,
                source_id=source.id,
                source_type=SourceType.PLAIN_TEXT,
                content=c_text,
                kb_line_range=(c_start, c_start + len(c_lines)),
                section_path=str(rel.stem),
                domain="",
                word_count=len(c_text),
            ))

    logger.info(f"[knowledge_loader] Loaded {len(chunks)} chunks from plain_text {source.id}")
    return chunks


# ─── Pre-chunked JSON 加载 ───────────────────────────────────────────────────

def load_json_chunks(source: KnowledgeSourceConfig) -> list[KnowledgeChunk]:
    """
    加载外部已切好的 chunk JSON。

    期望格式为 JSON array，每个 item 至少包含 content；会优先使用 name、
    fileName、summary、projectId、size 等字段补齐 KnowledgeChunk 元数据。
    """
    chunks: list[KnowledgeChunk] = []
    path = Path(source.path)
    if not path.exists():
        logger.warning(f"JSON chunks path not found: {path}")
        return chunks

    try:
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
    except Exception as e:
        logger.warning(f"Cannot read JSON chunks {path}: {e}")
        return chunks

    if isinstance(records, dict):
        for key in ("chunks", "data", "items", "records"):
            if isinstance(records.get(key), list):
                records = records[key]
                break

    if not isinstance(records, list):
        logger.warning(f"JSON chunks file must contain a list or a dict with a list field: {path}")
        return chunks

    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            continue

        content = str(item.get("content") or "").strip()
        if len(content) < source.min_word_count:
            continue

        name = str(item.get("name") or item.get("section_path") or f"chunk-{idx + 1}")
        file_name = str(item.get("fileName") or item.get("file_name") or item.get("domain") or path.name)
        if source.max_chunks_per_file:
            seen_for_file = sum(1 for c in chunks if c.domain == file_name.rsplit(".", 1)[0])
            if seen_for_file >= source.max_chunks_per_file:
                continue
        summary = str(item.get("summary") or "").strip()
        project_id = str(item.get("projectId") or "")
        raw_size = item.get("size")
        try:
            word_count = int(raw_size) if raw_size is not None else len(content)
        except (TypeError, ValueError):
            word_count = len(content)

        chunk_id = str(item.get("chunk_id") or "").strip()
        if not chunk_id:
            chunk_id = hashlib.md5(
                f"{source.id}:{path}:{idx}:{name}:{file_name}".encode()
            ).hexdigest()[:12]

        section_path = str(item.get("section_path") or "").strip()
        if not section_path:
            section_path = f"{file_name} > {summary}" if summary else f"{file_name} > {name}"
        domain = str(item.get("domain") or file_name.rsplit(".", 1)[0])
        tags = list(item.get("tags") or [])
        if "json_chunks" not in tags:
            tags.append("json_chunks")
        if project_id:
            tags.append(f"project:{project_id}")

        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        metadata = dict(metadata or {})
        if isinstance(item.get("semantic_profile"), dict):
            metadata["semantic_profile"] = item.get("semantic_profile")

        try:
            prior_score = float(item.get("prior_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            prior_score = 0.0
        max_bloom_level = item.get("max_bloom_level")
        try:
            max_bloom_level = int(max_bloom_level) if max_bloom_level is not None else None
        except (TypeError, ValueError):
            max_bloom_level = None

        chunks.append(KnowledgeChunk(
            chunk_id=chunk_id,
            source_id=str(item.get("source_id") or source.id),
            source_type=SourceType.JSON_CHUNKS,
            content=content,
            kb_line_range=(0, len(content.splitlines())),
            section_path=section_path,
            tags=tags,
            domain=domain,
            word_count=word_count,
            prior_score=prior_score,
            l3_capable=bool(item.get("l3_capable", False)),
            max_bloom_level=max_bloom_level,
            bloom_flags=item.get("bloom_flags") if isinstance(item.get("bloom_flags"), dict) else {},
            question_blueprints=item.get("question_blueprints") if isinstance(item.get("question_blueprints"), list) else [],
            prescreen_status=str(item.get("prescreen_status") or "pending"),
            prescreen_reason=str(item.get("prescreen_reason") or ""),
            metadata=metadata,
        ))
        if source.max_chunks and len(chunks) >= source.max_chunks:
            break

    logger.info(f"[knowledge_loader] Loaded {len(chunks)} chunks from json_chunks {source.id}")
    return chunks


# ─── 主入口 ──────────────────────────────────────────────────────────────────

def load_knowledge(config: ExperimentConfig) -> list[KnowledgeChunk]:
    """加载所有知识源，写入 context_raw.jsonl，返回 KnowledgeChunk 列表"""
    all_chunks: list[KnowledgeChunk] = []

    for source in config.knowledge_sources:
        if source.type == "wiki":
            chunks = load_wiki(
                source,
                faq_pattern=config.faq_handling.faq_pattern,
                normalize_faq_flag=config.faq_handling.normalize_faq,
            )
        elif source.type == "plain_text":
            chunks = load_plain_text(
                source,
                faq_pattern=config.faq_handling.faq_pattern,
                normalize_faq_flag=config.faq_handling.normalize_faq,
            )
        elif source.type == "json_chunks":
            chunks = load_json_chunks(source)
        elif source.type == "markdown_corpus":
            chunks = load_markdown_corpus(source)
        else:
            logger.warning(f"Unknown source type: {source.type}")
            continue
        all_chunks.extend(chunks)

    # 落盘
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "context_raw.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps({
                "chunk_id": chunk.chunk_id,
                "source_id": chunk.source_id,
                "source_type": chunk.source_type,
                "content": chunk.content,
                "kb_line_range": list(chunk.kb_line_range),
                "section_path": chunk.section_path,
                "tags": chunk.tags,
                "domain": chunk.domain,
                "word_count": chunk.word_count,
                "prior_score": chunk.prior_score,
                "l3_capable": chunk.l3_capable,
                "max_bloom_level": chunk.max_bloom_level,
                "bloom_flags": chunk.bloom_flags,
                "question_blueprints": chunk.question_blueprints,
                "prescreen_status": chunk.prescreen_status,
                "prescreen_reason": chunk.prescreen_reason,
                "metadata": chunk.metadata,
            }, ensure_ascii=False) + "\n")

    logger.info(f"[knowledge_loader] Total {len(all_chunks)} chunks → {out_file}")
    return all_chunks
