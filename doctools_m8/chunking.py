"""
:class:`StructuralChunker` (``T51``): heading-aware retrieval chunks.

Pure Python, part of the core; ``media-service``'s index worker runs it over a
verified envelope's :class:`~doctools_m8.models.ParsedDocument`.

**Segments.** The document's non-empty blocks are taken in reading order and
grouped into segments that a chunk never crosses. A ``heading`` block opens a
new segment, unless the block before it is also a heading, so a title and its
subtitle stay with the text below them. A structural block (``table``,
``list``, ``code``, ``caption``) never shares a segment with blocks of
another kind; ``text``, ``heading`` and ``unknown`` blocks are prose and
share one. Within a segment the blocks are joined by :data:`SEPARATOR`.

**Chunk kinds are honest (D-28).** A structural segment's chunks carry that
kind. A prose chunk is ``text`` when every block it touches is ``text`` or
``heading``, and ``unknown`` otherwise. Structural kinds come only from
parser-emitted tags (the ``[docling]`` extra), so a text-layer document such
as one :class:`~doctools_m8.pdf.PdfiumParser` produced only gives ``text``
or ``unknown`` chunks.

**Sizes.** Each chunk is packed greedily up to ``target_tokens``. It grows
past that, up to ``max_tokens_per_chunk``, only to end at the end of a block.
Otherwise the cut is the last line break, then sentence end, then
whitespace, in the second half of the chunk, and a hard cut at the target
when none exists. The next chunk repeats up to ``overlap_tokens`` from the
end of this one, starting at a word, but never reaches into the chunk
before. Each character of a block is therefore in exactly one chunk, or in
two adjacent chunks when it is in an overlap. :meth:`StructuralChunker.spans`
returns those spans.

**Bounded sizes (``T51a``).** The sizes are the caller's (defaults 400, 512
and 48), but each has a fixed maximum, so no configured value can exhaust a
worker: :data:`TARGET_TOKENS_MAX`, :data:`MAX_TOKENS_PER_CHUNK_MAX` and
:data:`OVERLAP_TOKENS_MAX`. A value above its maximum is refused when the
options are built.

**Limits fail; they never truncate.** A chunk counting more than
``max_tokens_per_chunk`` (one character over the cap, or a tokenizer that
is not monotone) and more than ``max_chunks`` chunks raise
:class:`ChunkingError`.

**Tokenizer.** Any :class:`~doctools_m8.protocols.Tokenizer`; the default
:class:`EstimatingTokenizer` is a deterministic, conservative estimate that
needs no model files.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from doctools_m8 import __version__
from doctools_m8.models import (
    Block,
    BlockKind,
    Chunk,
    ChunkKind,
    Identifier,
    ParsedDocument,
)
from doctools_m8.protocols import Tokenizer

__all__ = [
    "MAX_TOKENS_PER_CHUNK_MAX",
    "OVERLAP_TOKENS_MAX",
    "SEPARATOR",
    "TARGET_TOKENS_MAX",
    "BlockSpan",
    "ChunkingError",
    "ChunkingOptions",
    "EstimatingTokenizer",
    "StructuralChunker",
]

SEPARATOR: Final = "\n\n"
"""The text between two blocks of one chunk."""

TARGET_TOKENS_MAX: Final = 4_096
"""The largest ``ChunkingOptions.target_tokens`` a caller may set (``T51a``)."""
MAX_TOKENS_PER_CHUNK_MAX: Final = 8_192
"""The largest ``ChunkingOptions.max_tokens_per_chunk`` (``T51a``)."""
OVERLAP_TOKENS_MAX: Final = 1_024
"""The largest ``ChunkingOptions.overlap_tokens`` (``T51a``)."""

_STRUCTURAL: Final[Mapping[BlockKind, ChunkKind]] = {
    "table": "table",
    "list": "list",
    "code": "code",
    "caption": "caption",
}
"""Structural block kinds, which only parser-emitted tags produce (D-28)."""
_TEXT_KINDS: Final[frozenset[BlockKind]] = frozenset({"text", "heading"})
_ESTIMATE: Final = re.compile(r"[A-Za-z0-9_]+|\S")
_BREAKS: Final = (
    re.compile(r"\n+"),
    re.compile(r"[.!?][\"')\]]*\s+"),
    re.compile(r"\s+"),
)
"""Cut points inside a block, best first: line break, sentence end, whitespace."""
_WORD_START: Final = re.compile(r"(?<=\s)\S")
_CHARS_PER_TOKEN: Final = 4
"""The first probe of a size search; only the number of probes depends on it."""


class ChunkingError(ValueError):
    """
    A document could not be chunked within the limits.

    ``code`` is ``token_cap`` (a chunk over ``max_tokens_per_chunk``) or
    ``chunk_cap`` (more than ``max_chunks`` chunks).
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class EstimatingTokenizer:
    """
    A deterministic token estimate: no model, no files.

    A run of ASCII letters, digits and ``_`` counts one token per four
    characters, rounded up; every other non-space character counts one
    token; whitespace counts none. It errs high against common subword
    tokenizers, so a chunk within its limit is rarely over a model's. It is
    monotone over prefixes, as :class:`~doctools_m8.protocols.Tokenizer`
    requires.
    """

    version = "doctools-estimate-1"

    def count(self, text: str) -> int:
        """Return the estimated number of tokens in ``text``."""
        return sum(
            -(-len(match) // _CHARS_PER_TOKEN) for match in _ESTIMATE.findall(text)
        )


class ChunkingOptions(BaseModel):
    """
    The sizes of :class:`StructuralChunker`, in tokens.

    ``overlap_tokens < target_tokens <= max_tokens_per_chunk``, and each size
    is at most its fixed maximum: :data:`TARGET_TOKENS_MAX`,
    :data:`MAX_TOKENS_PER_CHUNK_MAX` and :data:`OVERLAP_TOKENS_MAX`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    target_tokens: Annotated[int, Field(ge=1, le=TARGET_TOKENS_MAX)] = 400
    max_tokens_per_chunk: Annotated[int, Field(ge=1, le=MAX_TOKENS_PER_CHUNK_MAX)] = 512
    overlap_tokens: Annotated[int, Field(ge=0, le=OVERLAP_TOKENS_MAX)] = 48
    max_chunks: PositiveInt = 100_000
    """A limit, not configuration: exceeding it fails instead of changing output."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.target_tokens > self.max_tokens_per_chunk:
            raise ValueError("target_tokens must not exceed max_tokens_per_chunk")
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must be less than target_tokens")
        return self


class BlockSpan(BaseModel):
    """The characters ``[start, end)`` of one block's text inside a chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    block_id: Identifier
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=1)]


@dataclass(frozen=True)
class _Segment:
    """Blocks that chunks may share, joined into one text with block offsets."""

    blocks: tuple[Block, ...]
    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    @classmethod
    def of(cls, blocks: Sequence[Block]) -> _Segment:
        starts: list[int] = []
        ends: list[int] = []
        offset = 0
        for block in blocks:
            starts.append(offset)
            offset += len(block.text)
            ends.append(offset)
            offset += len(SEPARATOR)
        return cls(
            tuple(blocks),
            SEPARATOR.join(block.text for block in blocks),
            tuple(starts),
            tuple(ends),
        )

    def is_cut(self, position: int) -> bool:
        """A chunk may end here: inside a block or at its end, never between."""
        index = bisect_left(self.ends, position)
        return index < len(self.ends) and self.starts[index] < position

    def snap_cut(self, position: int) -> int:
        """``position`` if it is a cut, else the end of the block before it."""
        if self.is_cut(position):
            return position
        return self.ends[bisect_left(self.ends, position) - 1]

    def resume(self, cut: int) -> int | None:
        """Where the next chunk starts with no overlap; ``None`` at the end."""
        index = bisect_left(self.ends, cut)
        if self.ends[index] != cut:
            return cut
        return self.starts[index + 1] if index + 1 < len(self.starts) else None

    def spans(self, start: int, end: int) -> tuple[BlockSpan, ...]:
        """The block spans of the segment's characters ``[start, end)``."""
        return tuple(
            BlockSpan(
                block_id=block.block_id,
                start=max(start, first) - first,
                end=min(end, last) - first,
            )
            for block, first, last in zip(
                self.blocks, self.starts, self.ends, strict=True
            )
            if first < end and start < last
        )


def _group(kind: BlockKind) -> BlockKind:
    return kind if kind in _STRUCTURAL else "text"


def _segments(document: ParsedDocument) -> Iterator[_Segment]:
    current: list[Block] = []
    for page in document.pages:
        for block in page.blocks:
            if not block.text:
                continue
            if current:
                previous = current[-1]
                opens = block.kind == "heading" and previous.kind != "heading"
                if opens or _group(block.kind) != _group(previous.kind):
                    yield _Segment.of(current)
                    current = []
            current.append(block)
    if current:
        yield _Segment.of(current)


def _longest(fits: Callable[[int], bool], limit: int, step: int) -> int:
    """The largest ``n`` in ``[0, limit]`` with ``fits(n)``, for a monotone ``fits``."""
    good, probe = 0, min(step, limit)
    while fits(probe):
        good = probe
        if probe == limit:
            return good
        probe = min(probe * 2, limit)
    bad = probe
    while bad - good > 1:
        middle = (good + bad) // 2
        if fits(middle):
            good = middle
        else:
            bad = middle
    return good


class StructuralChunker:
    """
    Heading-aware chunks of a target size, with overlap (C-11 ``Chunker``).

    ``name``, ``version``, ``tokenizer_version`` and ``config`` are the
    chunker inputs of ``chunk_revision`` (C-07).
    """

    name = "structural"

    def __init__(
        self,
        options: ChunkingOptions | None = None,
        *,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.options = options or ChunkingOptions()
        self.tokenizer: Tokenizer = tokenizer or EstimatingTokenizer()
        self.version = __version__
        self.tokenizer_version = self.tokenizer.version
        # max_chunks is a limit, not configuration: exceeding it fails the
        # chunking instead of changing its output (C-07).
        self.config: Mapping[str, object] = {
            "segments": "headings+structural-kinds",
            "separator": SEPARATOR,
            "breaks": ["block", "line", "sentence", "whitespace"],
            "target_tokens": self.options.target_tokens,
            "max_tokens_per_chunk": self.options.max_tokens_per_chunk,
            "overlap_tokens": self.options.overlap_tokens,
        }

    def chunk(self, document: ParsedDocument) -> tuple[Chunk, ...]:
        """Return the chunks of ``document`` in ordinal order."""
        kinds = {
            block.block_id: block.kind
            for page in document.pages
            for block in page.blocks
        }
        pages = {
            block.block_id: block.page_number
            for page in document.pages
            for block in page.blocks
        }
        return tuple(
            Chunk(
                chunk_id=f"c{ordinal}",
                ordinal=ordinal,
                kind=self._kind([kinds[span.block_id] for span in spans]),
                text=text,
                page_numbers=tuple(sorted({pages[span.block_id] for span in spans})),
                block_ids=tuple(span.block_id for span in spans),
                token_count=tokens,
            )
            for ordinal, (text, tokens, spans) in enumerate(self._plan(document))
        )

    def spans(self, document: ParsedDocument) -> tuple[tuple[BlockSpan, ...], ...]:
        """The block spans of each chunk :meth:`chunk` returns, in order."""
        return tuple(spans for _, _, spans in self._plan(document))

    @staticmethod
    def _kind(kinds: Sequence[BlockKind]) -> ChunkKind:
        structural = _STRUCTURAL.get(kinds[0])
        if structural is not None:
            return structural
        return "text" if all(kind in _TEXT_KINDS for kind in kinds) else "unknown"

    def _plan(
        self, document: ParsedDocument
    ) -> Iterator[tuple[str, int, tuple[BlockSpan, ...]]]:
        produced = 0
        for segment in _segments(document):
            for start, end in self._cuts(segment):
                produced += 1
                if produced > self.options.max_chunks:
                    raise ChunkingError(
                        "chunk_cap", f"more than max_chunks={self.options.max_chunks}"
                    )
                text = segment.text[start:end]
                tokens = self.tokenizer.count(text)
                if tokens > self.options.max_tokens_per_chunk:
                    raise ChunkingError(
                        "token_cap",
                        f"chunk {produced - 1} counts {tokens} tokens > "
                        f"max_tokens_per_chunk={self.options.max_tokens_per_chunk}",
                    )
                yield text, tokens, segment.spans(start, end)

    def _cuts(self, segment: _Segment) -> Iterator[tuple[int, int]]:
        """The ``[start, end)`` of each chunk of ``segment``."""
        start, frontier = 0, 0
        while True:
            end = self._cut(segment, start, frontier)
            if end is None:  # the overlap left no room: drop it
                start = segment.resume(frontier) or frontier
                end = self._cut(segment, start, frontier)
                assert end is not None  # nosec B101 - start >= frontier always progresses
            yield start, end
            resume = segment.resume(end)
            if resume is None:
                return
            overlap = self._overlap(segment, end, floor=max(start + 1, frontier))
            start, frontier = (overlap if overlap is not None else resume), end

    def _cut(self, segment: _Segment, start: int, frontier: int) -> int | None:
        """The end of the chunk from ``start``; past ``frontier``, or ``None``."""
        text, count = segment.text, self.tokenizer.count
        target = self.options.target_tokens
        fit = start + _longest(
            lambda n: count(text[start : start + n]) <= target,
            len(text) - start,
            target * _CHARS_PER_TOKEN,
        )
        if fit <= max(start, frontier):
            if start < frontier:
                return None
            return start + 1  # not one character fits: the token cap decides
        if fit == len(text):
            return fit
        return self._choose(segment, start, frontier, fit)

    def _choose(
        self, segment: _Segment, start: int, frontier: int, fit: int
    ) -> int | None:
        """The best cut in ``(frontier, fit]``, or the block end within the cap."""
        extended = self._extend(segment, start, fit)
        if extended is not None:
            return extended
        low = max(frontier + 1, start + (fit - start) // 2)
        index = bisect_right(segment.ends, fit) - 1
        if index >= 0 and segment.ends[index] >= low:
            return segment.ends[index]
        for pattern in _BREAKS:
            cuts = [
                match.end()
                for match in pattern.finditer(segment.text, low, fit)
                if segment.is_cut(match.end())
            ]
            if cuts:
                return cuts[-1]
        cut = segment.snap_cut(fit)
        return cut if cut > frontier else None

    def _extend(self, segment: _Segment, start: int, fit: int) -> int | None:
        """The end of the block ``fit`` is in, if the chunk to it is within the cap."""
        # fit < len(text), so a block ends at or after it.
        block_end = segment.ends[bisect_left(segment.ends, fit)]
        cap = self.options.max_tokens_per_chunk
        # Only as many more characters as the cap allows over the target.
        if (block_end - start) * self.options.target_tokens > (fit - start) * cap:
            return None
        if self.tokenizer.count(segment.text[start:block_end]) > cap:
            return None
        return block_end

    def _overlap(self, segment: _Segment, end: int, *, floor: int) -> int | None:
        """The start of the next chunk, repeating the end of this one, or ``None``."""
        budget = self.options.overlap_tokens
        if budget == 0 or floor >= end:
            return None
        text, count = segment.text, self.tokenizer.count
        size = _longest(
            lambda n: count(text[end - n : end]) <= budget,
            end - floor,
            budget * _CHARS_PER_TOKEN,
        )
        first = end - size
        if first > 0 and not text[first - 1].isspace() or text[first].isspace():
            match = _WORD_START.search(text, first, end)
            return match.start() if match else None
        return first
