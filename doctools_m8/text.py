"""
:class:`PlainTextParser` — the V1 text formats of D-12.

``text/plain``, ``text/csv`` and ``application/json`` are read as text, never
interpreted: a JSON file is not decoded as JSON here. The encoding is bounded
to UTF-8 (with or without a BOM), UTF-16 (BOM required) and Latin-1 as the
last resort, which decodes any byte string. The input is read through one
descriptor opened with ``O_NOFOLLOW | O_NONBLOCK``, checked to be a regular
file within ``max_input_bytes`` and never read past that cap.

Pure Python, part of the core; it runs inside the sandbox child (C-19).
"""

from __future__ import annotations

import codecs
import os
import re
import stat
from collections.abc import Iterator, Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, PositiveInt

from doctools_m8 import __version__
from doctools_m8.models import Block, Page, ParsedDocument

__all__ = [
    "TEXT_MEDIA_TYPES",
    "PlainTextParser",
    "TextError",
    "TextLimits",
    "decode_text",
]

TEXT_MEDIA_TYPES: Final = frozenset({"text/plain", "text/csv", "application/json"})
_BLANK_LINES = re.compile(r"\n[ \t]*\n+")
_READ_STEP = 64 * 1024


class TextError(ValueError):
    """
    A text file could not be parsed.

    ``code`` is one of ``unsupported_media_type``, ``not_a_file``,
    ``input_cap`` (more than ``max_input_bytes``), ``encoding`` (a UTF-16 BOM
    over an odd-length or invalid body) and ``text_cap``.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class TextLimits(BaseModel):
    """Ceilings of :class:`PlainTextParser`."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    max_input_bytes: PositiveInt = 64 * 1024 * 1024
    max_text_bytes: PositiveInt = 64 * 1024 * 1024
    max_block_bytes: PositiveInt = 64 * 1024
    """A paragraph longer than this is cut at line boundaries (or hard-cut)."""


def _read_capped(path: str | os.PathLike[str], cap: int) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise TextError(
            "not_a_file", f"cannot open the input: {exc.strerror}"
        ) from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise TextError("not_a_file", "the input is not a regular file")
        if info.st_size > cap:
            raise TextError("input_cap", f"{info.st_size} bytes > {cap}")
        pieces: list[bytes] = []
        total = 0
        while piece := os.read(fd, min(_READ_STEP, cap + 1 - total)):
            pieces.append(piece)
            total += len(piece)
            if total > cap:
                raise TextError("input_cap", f"the input grew past {cap} bytes")
        return b"".join(pieces)
    finally:
        os.close(fd)


def decode_text(data: bytes) -> tuple[str, str]:
    """Decode ``data`` as UTF-8, UTF-16 (BOM) or Latin-1; return text and codec."""
    if data.startswith(codecs.BOM_UTF8):
        try:
            return data[len(codecs.BOM_UTF8) :].decode("utf-8"), "utf-8-sig"
        except UnicodeDecodeError:
            return data.decode("latin-1"), "latin-1"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            raise TextError("encoding", "invalid UTF-16 after its BOM") from None
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _cut(paragraph: str, max_bytes: int) -> Iterator[str]:
    """Yield pieces of at most ``max_bytes`` UTF-8 bytes, at line ends when possible."""
    current: list[str] = []
    size = 0
    for line in paragraph.split("\n"):
        encoded = len(line.encode("utf-8")) + 1
        if current and size + encoded > max_bytes:
            yield "\n".join(current)
            current, size = [], 0
        while len(line.encode("utf-8")) > max_bytes:
            head = line.encode("utf-8")[:max_bytes].decode("utf-8", "ignore")
            head = head or line[0]  # a cap below one character's width
            yield head
            line = line[len(head) :]
        current.append(line)
        size += len(line.encode("utf-8")) + 1
    if current:
        yield "\n".join(current)


class PlainTextParser:
    """The V1 parser for ``text/plain``, ``text/csv`` and ``application/json``."""

    name = "plaintext"

    def __init__(self, limits: TextLimits | None = None) -> None:
        self.limits = limits or TextLimits()
        self.version = __version__
        # Only the block cut changes the output; the other limits fail instead,
        # so parse_revision stays pre-computable (C-07).
        self.config: Mapping[str, object] = {
            "blocks": "blank-lines",
            "encodings": ["utf-8", "utf-16", "latin-1"],
            "max_block_bytes": self.limits.max_block_bytes,
        }

    def parse(self, path: str | os.PathLike[str], *, media_type: str) -> ParsedDocument:
        """Parse the text file at ``path`` into one page of ``text`` blocks."""
        if media_type not in TEXT_MEDIA_TYPES:
            raise TextError("unsupported_media_type", f"{media_type!r}")
        text, codec = decode_text(_read_capped(path, self.limits.max_input_bytes))
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if len(text.encode("utf-8")) > self.limits.max_text_bytes:
            raise TextError("text_cap", f"more than {self.limits.max_text_bytes} bytes")
        blocks: list[Block] = []
        for paragraph in _BLANK_LINES.split(text):
            if not paragraph.strip():
                continue
            for piece in _cut(paragraph.strip("\n"), self.limits.max_block_bytes):
                if piece.strip():
                    blocks.append(
                        Block(
                            block_id=f"p1-b{len(blocks) + 1}",
                            page_number=1,
                            kind="text",
                            text=piece,
                        )
                    )
        return ParsedDocument(
            media_type=media_type,
            pages=(Page(page_number=1, blocks=tuple(blocks)),),
            metadata={"encoding": codec},
        )
