"""Small JSONL helpers.

Use file iteration instead of ``str.splitlines()`` for JSONL. Some source
documents contain Unicode line-separator characters that are valid inside JSON
strings but are treated as line breaks by ``splitlines()``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="\n") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))
