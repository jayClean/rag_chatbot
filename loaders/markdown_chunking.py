# loaders/markdown_chunking.py
from __future__ import annotations

import re
from typing import Any, Dict, List

DEFAULT_MAX_CHUNK_CHARS = 2000


def _split_oversized(text: str, max_chars: int) -> List[str]:
    if len(text) <= max_chars:
        return [text] if text else []
    parts: List[str] = []
    paras = text.split("\n\n")
    cur = ""
    for p in paras:
        if not p.strip():
            continue
        if len(cur) + len(p) + 2 <= max_chars:
            cur = f"{cur}\n\n{p}".strip() if cur else p
        else:
            if cur:
                parts.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                for i in range(0, len(p), max_chars):
                    parts.append(p[i : i + max_chars])
                cur = ""
    if cur:
        parts.append(cur)
    return parts


def chunk_markdown(
    markdown: str,
    base_metadata: Dict[str, Any],
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> List[Dict[str, Any]]:
    """Split markdown on ## / ### headings; subdivide long sections by size."""
    text = markdown.strip()
    if not text:
        return []

    sections = re.split(r"(?m)(?=^#{2,3} )", text)
    chunks: List[Dict[str, Any]] = []
    idx = 0
    for section in sections:
        section = section.strip()
        if not section:
            continue
        first_line = section.split("\n", 1)[0]
        section_title = None
        if re.match(r"^#{2,3} ", first_line):
            section_title = re.sub(r"^#+\s*", "", first_line).strip()

        for piece in _split_oversized(section, max_chars):
            meta = {**base_metadata, "chunk_index": idx}
            if section_title:
                meta["section"] = section_title
            chunks.append({"text": piece, "metadata": meta})
            idx += 1
    return chunks
