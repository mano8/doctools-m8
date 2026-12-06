"""
The page-text splitter shared by the PDF parser and the OCR merge (core).

:func:`split_blocks` cuts one page's text into ``text`` blocks at blank
lines and at headings (a short, unpunctuated line followed by a longer
one). The heuristic decides where a block starts, never what it is (D-28).
It is pure Python, so the core's OCR merge (``T50``) needs no ``[pdf]``
extra; its output is part of ``parse_revision``'s parser config through
``HEADING_MAX_CHARS`` and must never change silently.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

from doctools_m8.models import Block, TextSource

__all__ = ["HEADING_MAX_CHARS", "split_blocks"]

HEADING_MAX_CHARS: Final = 80
_SENTENCE_END: Final = (".", ":", ";", ",", "!", "?")
_BLANK_LINES: Final = re.compile(r"\n[ \t]*\n+")


def _is_heading(line: str, following: str | None) -> bool:
    """A short, unpunctuated line followed by a longer one starts a new block."""
    stripped = line.strip()
    if not stripped or following is None or len(stripped) > HEADING_MAX_CHARS:
        return False
    if stripped.endswith(_SENTENCE_END):
        return False
    return len(following.strip()) > len(stripped)


def _paragraphs(text: str) -> Iterator[str]:
    for paragraph in _BLANK_LINES.split(text):
        lines = [line.rstrip() for line in paragraph.split("\n")]
        current: list[str] = []
        for index, line in enumerate(lines):
            following = lines[index + 1] if index + 1 < len(lines) else None
            if _is_heading(line, following):
                if current:
                    yield "\n".join(current)
                    current = []
                yield line
            else:
                current.append(line)
        if current:
            yield "\n".join(current)


def split_blocks(
    text: str,
    page_number: int,
    first_index: int = 0,
    *,
    source: TextSource = "text_layer",
) -> list[Block]:
    """Cut one page's text into ``text`` blocks at blank lines and headings."""
    blocks: list[Block] = []
    for paragraph in _paragraphs(text):
        if not paragraph.strip():
            continue
        blocks.append(
            Block(
                block_id=f"p{page_number}-b{first_index + len(blocks) + 1}",
                page_number=page_number,
                kind="text",
                source=source,
                text=paragraph.strip("\n"),
            )
        )
    return blocks
