"""
The structural chunker (``T51``): spans, ordinals, caps, kinds and limits.

The properties run over generated documents with both the default estimator
and a character tokenizer: every character of every block is in exactly one
chunk, or in two adjacent chunks when it is in an overlap; ordinals are
contiguous; no chunk is over ``max_tokens_per_chunk``; no overlap is over
``overlap_tokens``. A ``pypdfium2``-parsed document never yields a
``table``, ``list`` or ``code`` chunk (D-28).
"""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from doctools_m8.artifact import (
    ArtifactIdentity,
    ChunkProducer,
    ChunksHeaderFields,
    ReaderLimits,
    read_chunks,
    write_chunks,
)
from doctools_m8.chunking import (
    MAX_TOKENS_PER_CHUNK_MAX,
    OVERLAP_TOKENS_MAX,
    SEPARATOR,
    TARGET_TOKENS_MAX,
    BlockSpan,
    ChunkingError,
    ChunkingOptions,
    EstimatingTokenizer,
    StructuralChunker,
)
from doctools_m8.models import Block, BlockKind, Chunk, Page, ParsedDocument
from doctools_m8.protocols import Chunker, Tokenizer
from doctools_m8.revisions import chunk_revision, config_hash, document_sha256
from tests.pdf_factory import make_pdf, make_table_pdf

PDF = "application/pdf"
STRUCTURAL = {"table", "list", "code", "caption"}


class CharTokenizer:
    """One token per character: the exact inverse of a length."""

    version = "chars-1"

    def count(self, text: str) -> int:
        return len(text)


class DoubleTokenizer:
    """Two tokens per character: one character is over a cap of one."""

    version = "double-1"

    def count(self, text: str) -> int:
        return 2 * len(text)


def doc(*pages: list[tuple[BlockKind, str]], media_type: str = PDF) -> ParsedDocument:
    """One page per argument, each a list of ``(kind, text)`` blocks."""
    return ParsedDocument(
        media_type=media_type,
        pages=tuple(
            Page(
                page_number=number,
                blocks=tuple(
                    Block(
                        block_id=f"p{number}-b{index}",
                        page_number=number,
                        kind=kind,
                        text=text,
                    )
                    for index, (kind, text) in enumerate(blocks, start=1)
                ),
            )
            for number, blocks in enumerate(pages, start=1)
        ),
    )


def blocks_of(document: ParsedDocument) -> dict[str, Block]:
    return {block.block_id: block for page in document.pages for block in page.blocks}


def check_chunk(
    chunker: StructuralChunker,
    blocks: dict[str, Block],
    chunk: Chunk,
    pieces: tuple[BlockSpan, ...],
) -> None:
    """One chunk is its spans' text, joined, within the token cap."""
    assert pieces, "a chunk is never empty"
    assert chunk.text == SEPARATOR.join(
        blocks[p.block_id].text[p.start : p.end] for p in pieces
    )
    assert chunk.block_ids == tuple(p.block_id for p in pieces)
    assert chunk.page_numbers == tuple(
        sorted({blocks[p.block_id].page_number for p in pieces})
    )
    assert chunk.token_count == chunker.tokenizer.count(chunk.text)
    assert chunk.token_count <= chunker.options.max_tokens_per_chunk
    assert all(p.start == 0 for p in pieces[1:]), "only the first piece starts late"
    assert all(p.end == len(blocks[p.block_id].text) for p in pieces[:-1])


def check_cover(
    blocks: dict[str, Block], spans: tuple[tuple[BlockSpan, ...], ...]
) -> None:
    """Every character is in one chunk, or in two adjacent ones (an overlap)."""
    cover: dict[str, list[list[int]]] = {
        block_id: [[] for _ in block.text] for block_id, block in blocks.items()
    }
    for ordinal, pieces in enumerate(spans):
        for piece in pieces:
            for index in range(piece.start, piece.end):
                cover[piece.block_id][index].append(ordinal)
    for block_id, characters in cover.items():
        for index, owners in enumerate(characters):
            assert owners, f"{block_id}[{index}] is in no chunk"
            assert owners in ([owners[0]], [owners[0], owners[0] + 1]), (
                f"{block_id}[{index}] is in {owners}"
            )


def check_overlaps(
    chunker: StructuralChunker,
    blocks: dict[str, Block],
    chunks: tuple[Chunk, ...],
    spans: tuple[tuple[BlockSpan, ...], ...],
) -> None:
    """An overlap ends one chunk, starts the next and is within its budget."""
    for index in range(1, len(chunks)):
        shared = [
            (p, q)
            for p in spans[index - 1]
            for q in spans[index]
            if p.block_id == q.block_id and q.start < p.end
        ]
        if shared:  # the overlap may cross block boundaries
            overlap = SEPARATOR.join(
                blocks[p.block_id].text[q.start : min(p.end, q.end)] for p, q in shared
            )
            assert chunker.tokenizer.count(overlap) <= chunker.options.overlap_tokens
            assert chunks[index].text.startswith(overlap)
            assert chunks[index - 1].text.endswith(overlap)


def check_invariants(
    chunker: StructuralChunker, document: ParsedDocument
) -> tuple[Chunk, ...]:
    """Assert the T51 properties and return the chunks."""
    chunks = chunker.chunk(document)
    spans = chunker.spans(document)
    blocks = blocks_of(document)
    assert len(chunks) == len(spans) <= chunker.options.max_chunks
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.chunk_id for chunk in chunks] == [f"c{n}" for n in range(len(chunks))]
    for chunk, pieces in zip(chunks, spans, strict=True):
        check_chunk(chunker, blocks, chunk, pieces)
    check_cover(blocks, spans)
    check_overlaps(chunker, blocks, chunks, spans)
    return chunks


KINDS: list[BlockKind] = [
    "text",
    "heading",
    "table",
    "list",
    "code",
    "caption",
    "unknown",
]
TEXT = st.text(
    alphabet=st.sampled_from(list("abcdefghij XYZ0123.,!?\n\té中")), max_size=300
)


@st.composite
def documents(draw: st.DrawFn, kinds: list[BlockKind] = KINDS) -> ParsedDocument:
    pages = draw(
        st.lists(
            st.lists(st.tuples(st.sampled_from(kinds), TEXT), max_size=5), max_size=4
        )
    )
    return doc(*pages)


@st.composite
def chunkers(draw: st.DrawFn) -> StructuralChunker:
    target = draw(st.integers(1, 80))
    options = ChunkingOptions(
        target_tokens=target,
        max_tokens_per_chunk=draw(st.integers(target, target + 40)),
        overlap_tokens=draw(st.integers(0, target - 1)),
        max_chunks=1_000_000,
    )
    tokenizers: list[Tokenizer] = [EstimatingTokenizer(), CharTokenizer()]
    tokenizer = draw(st.sampled_from(tokenizers))
    return StructuralChunker(options, tokenizer=tokenizer)


@settings(max_examples=400, deadline=None)
@given(documents(), chunkers())
def test_every_character_in_one_span_or_an_overlap(
    document: ParsedDocument, chunker: StructuralChunker
) -> None:
    try:
        check_invariants(chunker, document)
    except ChunkingError as error:  # a single character over the cap
        assert error.code == "token_cap"
        assert chunker.tokenizer.count("中") > chunker.options.max_tokens_per_chunk or (
            isinstance(chunker.tokenizer, EstimatingTokenizer)
        )


@settings(max_examples=200, deadline=None)
@given(documents(), chunkers())
def test_chunks_never_cross_a_section_or_a_kind(
    document: ParsedDocument, chunker: StructuralChunker
) -> None:
    blocks = blocks_of(document)
    chunks = chunker.chunk(document)
    for chunk in chunks:
        kinds = [blocks[block_id].kind for block_id in chunk.block_ids]
        if chunk.kind in STRUCTURAL:
            assert set(kinds) == {chunk.kind}
        else:
            assert not set(kinds) & STRUCTURAL
            assert chunk.kind == (
                "text" if set(kinds) <= {"text", "heading"} else "unknown"
            )
        for position, kind in enumerate(kinds):
            if kind == "heading" and position > 0:
                assert kinds[position - 1] == "heading", "a heading opens its chunk"


@settings(max_examples=200, deadline=None)
@given(documents(kinds=["text", "unknown"]), chunkers())
def test_text_layer_documents_never_yield_structural_kinds(
    document: ParsedDocument, chunker: StructuralChunker
) -> None:
    assert {chunk.kind for chunk in chunker.chunk(document)} <= {"text", "unknown"}


@settings(max_examples=300)
@given(TEXT, st.integers(0, 300))
def test_the_estimate_is_monotone_over_prefixes(text: str, cut: int) -> None:
    tokenizer = EstimatingTokenizer()
    assert tokenizer.count(text[:cut]) <= tokenizer.count(text)


def test_the_estimate() -> None:
    count = EstimatingTokenizer().count
    assert count("") == count("  \n\t") == 0
    assert count("the") == count("word") == 1
    assert count("hello") == 2
    assert count("café, 中文!") == 1 + 1 + 1 + 2 + 1


def test_pypdfium2_parsed_input_never_yields_table_list_or_code(tmp_path: Path) -> None:
    from doctools_m8.pdf import PdfiumParser

    table = make_table_pdf(
        tmp_path / "table.pdf",
        "Quarterly results",
        [["Region", "Q1", "Q2"], ["North", "10", "12"], ["South", "7", "9"]],
        "Table 1: revenue by region",
    )
    listing = make_pdf(
        tmp_path / "list.pdf",
        [
            [
                ("Shopping list", 18),
                ("- apples and pears for the week", 11),
                ("- bread", 11),
                ("1. def main(): return 0", 11),
                ("    for x in range(10): print(x)", 11),
            ],
            [("Second page of plain prose that continues the document.", 11)],
        ],
    )
    for path in (table, listing):
        document = PdfiumParser().parse(path, media_type=PDF)
        assert {block.kind for page in document.pages for block in page.blocks} == {
            "text"
        }
        for options in (
            ChunkingOptions(),
            ChunkingOptions(target_tokens=4, max_tokens_per_chunk=6, overlap_tokens=1),
        ):
            chunks = check_invariants(StructuralChunker(options), document)
            assert chunks
            assert {chunk.kind for chunk in chunks} == {"text"}


def test_a_heading_opens_a_chunk_and_a_title_keeps_its_subtitle() -> None:
    document = doc(
        [
            ("heading", "Title"),
            ("heading", "Subtitle"),
            ("text", "Intro."),
            ("heading", "Part two"),
            ("text", "Body."),
        ]
    )
    chunks = StructuralChunker().chunk(document)
    assert [chunk.text for chunk in chunks] == [
        "Title\n\nSubtitle\n\nIntro.",
        "Part two\n\nBody.",
    ]
    assert [chunk.kind for chunk in chunks] == ["text", "text"]


def test_structural_blocks_get_their_own_chunks() -> None:
    document = doc(
        [("text", "Before."), ("table", "|a|b|"), ("caption", "Table 1")],
        [
            ("list", "one"),
            ("list", "two"),
            ("code", "x = 1"),
            ("unknown", "?"),
            ("text", "After."),
        ],
    )
    chunks = StructuralChunker().chunk(document)
    assert [(chunk.kind, chunk.text, chunk.page_numbers) for chunk in chunks] == [
        ("text", "Before.", (1,)),
        ("table", "|a|b|", (1,)),
        ("caption", "Table 1", (1,)),
        ("list", "one\n\ntwo", (2,)),
        ("code", "x = 1", (2,)),
        ("unknown", "?\n\nAfter.", (2,)),
    ]


def test_a_chunk_spans_pages_and_skips_empty_blocks() -> None:
    document = doc([("text", "End of one."), ("text", "")], [("text", "Start of two.")])
    (chunk,) = StructuralChunker().chunk(document)
    assert chunk.text == "End of one.\n\nStart of two."
    assert chunk.page_numbers == (1, 2)
    assert chunk.block_ids == ("p1-b1", "p2-b1")
    assert StructuralChunker().chunk(doc()) == ()
    assert StructuralChunker().chunk(doc([("text", "")])) == ()


def test_cuts_prefer_lines_then_sentences_then_words() -> None:
    chunker = StructuralChunker(
        ChunkingOptions(target_tokens=10, max_tokens_per_chunk=10, overlap_tokens=0),
        tokenizer=CharTokenizer(),
    )

    def texts(text: str) -> list[str]:
        return [c.text for c in chunker.chunk(doc([("text", text)]))]

    assert texts("abcdef\nghijklmnop") == ["abcdef\n", "ghijklmnop"]
    assert texts("abc. def ghijklmn") == ["abc. def ", "ghijklmn"]
    assert texts("abcdefg hijklmn") == ["abcdefg ", "hijklmn"]
    assert texts("abcdefghijklmn") == ["abcdefghij", "klmn"]
    # A break in the first half of the chunk is not taken.
    assert texts("ab\ncdefghijklm") == ["ab\ncdefghi", "jklm"]


def test_a_chunk_grows_to_its_block_end_within_the_cap() -> None:
    options = ChunkingOptions(
        target_tokens=10, max_tokens_per_chunk=14, overlap_tokens=0
    )
    chunker = StructuralChunker(options, tokenizer=CharTokenizer())
    document = doc([("text", "abcdefghijkl"), ("text", "mnop")])
    assert [c.text for c in chunker.chunk(document)] == ["abcdefghijkl", "mnop"]
    # Past the cap, it is cut at the target and the rest follows.
    document = doc([("text", "abcdefghijklmnopq"), ("text", "r")])
    assert [c.text for c in chunker.chunk(document)] == ["abcdefghij", "klmnopq\n\nr"]
    # A block that ends inside the window is a cut.
    document = doc([("text", "abcdef"), ("text", "ghijklmnopqrstuvwx")])
    assert [c.text for c in chunker.chunk(document)][0] == "abcdef"


def test_overlap_repeats_whole_words_from_the_previous_chunk() -> None:
    chunker = StructuralChunker(
        ChunkingOptions(target_tokens=20, max_tokens_per_chunk=20, overlap_tokens=8),
        tokenizer=CharTokenizer(),
    )
    text = "alpha beta gamma delta epsilon zeta eta theta"
    chunks = check_invariants(chunker, doc([("text", text)]))
    assert [c.text for c in chunks] == [
        "alpha beta gamma ",
        "gamma delta epsilon ",
        "epsilon zeta eta ",
        "eta theta",
    ]


def test_overlap_is_dropped_when_it_leaves_no_room() -> None:
    chunker = StructuralChunker(
        ChunkingOptions(target_tokens=4, max_tokens_per_chunk=4, overlap_tokens=3),
        tokenizer=CharTokenizer(),
    )
    # No word start in the overlap window: no overlap.
    chunks = check_invariants(chunker, doc([("text", "abcdefgh")]))
    assert [c.text for c in chunks] == ["abcd", "efgh"]
    # The overlap would fill the whole next chunk: it is dropped.
    chunks = check_invariants(chunker, doc([("text", "a bcdefg")]))
    assert "".join(c.text for c in chunks).replace(" ", "").startswith("a")


def test_overlap_is_dropped_when_the_next_character_jumps_past_the_target() -> None:
    class Heavy:
        version = "heavy-1"

        def count(self, text: str) -> int:
            return sum(5 if character == "Z" else 1 for character in text)

    chunker = StructuralChunker(
        ChunkingOptions(target_tokens=6, max_tokens_per_chunk=6, overlap_tokens=3),
        tokenizer=Heavy(),
    )
    chunks = check_invariants(chunker, doc([("text", "aa bb Z")]))
    assert [c.text for c in chunks] == ["aa bb ", "Z"]
    # The fit ends between two blocks, at the previous chunk's end.
    chunks = check_invariants(chunker, doc([("text", "aa bb"), ("text", "Z")]))
    assert [c.text for c in chunks] == ["aa bb", "Z"]


def test_one_character_over_the_cap_fails() -> None:
    chunker = StructuralChunker(
        ChunkingOptions(target_tokens=1, max_tokens_per_chunk=1, overlap_tokens=0),
        tokenizer=DoubleTokenizer(),
    )
    with pytest.raises(ChunkingError) as caught:
        chunker.chunk(doc([("text", "ab")]))
    assert caught.value.code == "token_cap"
    assert "max_tokens_per_chunk=1" in str(caught.value)


def test_a_non_monotone_tokenizer_cannot_exceed_the_cap() -> None:
    class Spiky:
        version = "spiky-1"

        def count(self, text: str) -> int:
            return 1000 if text.endswith(" ") else len(text)

    chunker = StructuralChunker(
        ChunkingOptions(target_tokens=6, max_tokens_per_chunk=6, overlap_tokens=0),
        tokenizer=Spiky(),
    )
    with pytest.raises(ChunkingError) as caught:
        chunker.chunk(doc([("text", "abcd efgh")]))
    assert caught.value.code == "token_cap"


def test_more_than_max_chunks_fails() -> None:
    options = ChunkingOptions(
        target_tokens=2, max_tokens_per_chunk=2, overlap_tokens=0, max_chunks=3
    )
    chunker = StructuralChunker(options, tokenizer=CharTokenizer())
    assert len(chunker.chunk(doc([("text", "abcdef")]))) == 3
    with pytest.raises(ChunkingError) as caught:
        chunker.chunk(doc([("text", "abcdefg")]))
    assert caught.value.code == "chunk_cap"


@pytest.mark.parametrize(
    "fields",
    [
        {"target_tokens": 10, "max_tokens_per_chunk": 9},
        {"target_tokens": 10, "overlap_tokens": 10},
        {"target_tokens": 0},
        {"overlap_tokens": -1},
        {"max_chunks": 0},
    ],
)
def test_options_are_validated(fields: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        ChunkingOptions(**fields)


def test_the_maxima_are_the_accepted_values() -> None:
    assert (TARGET_TOKENS_MAX, MAX_TOKENS_PER_CHUNK_MAX, OVERLAP_TOKENS_MAX) == (
        4_096,
        8_192,
        1_024,
    )


def test_the_defaults_are_unchanged() -> None:
    options = ChunkingOptions()
    assert (
        options.target_tokens,
        options.max_tokens_per_chunk,
        options.overlap_tokens,
        options.max_chunks,
    ) == (400, 512, 48, 100_000)


AT_MAXIMA = {
    "target_tokens": TARGET_TOKENS_MAX,
    "max_tokens_per_chunk": MAX_TOKENS_PER_CHUNK_MAX,
    "overlap_tokens": OVERLAP_TOKENS_MAX,
}


def test_every_size_is_accepted_at_its_maximum() -> None:
    options = ChunkingOptions(**AT_MAXIMA)
    assert options.model_dump(exclude={"max_chunks"}) == AT_MAXIMA


@pytest.mark.parametrize("field", sorted(AT_MAXIMA))
def test_each_size_is_refused_just_above_its_maximum(field: str) -> None:
    with pytest.raises(ValidationError, match="less than or equal to"):
        ChunkingOptions(**{**AT_MAXIMA, field: AT_MAXIMA[field] + 1})


WORDS = st.lists(
    st.text(
        alphabet=st.sampled_from(list("abcdefghij.,!?\n中")), min_size=1, max_size=12
    ),
    min_size=1,
    max_size=40,
)


@st.composite
def long_documents(draw: st.DrawFn) -> ParsedDocument:
    """Documents long enough that chunks at the maxima are cut and overlap."""
    pages = []
    for _ in range(draw(st.integers(1, 3))):
        blocks = []
        for _ in range(draw(st.integers(1, 3))):
            kind = draw(st.sampled_from(KINDS))
            words = draw(WORDS)
            repeat = draw(st.integers(1, 1_500))
            blocks.append((kind, " ".join(words * repeat)[:60_000]))
        pages.append(blocks)
    return doc(*pages)


@st.composite
def chunkers_at_maxima(draw: st.DrawFn) -> StructuralChunker:
    target = draw(st.integers(TARGET_TOKENS_MAX - 64, TARGET_TOKENS_MAX))
    options = ChunkingOptions(
        target_tokens=target,
        max_tokens_per_chunk=draw(st.sampled_from([target, MAX_TOKENS_PER_CHUNK_MAX])),
        overlap_tokens=draw(st.sampled_from([0, OVERLAP_TOKENS_MAX])),
        max_chunks=1_000_000,
    )
    tokenizers: list[Tokenizer] = [EstimatingTokenizer(), CharTokenizer()]
    return StructuralChunker(options, tokenizer=draw(st.sampled_from(tokenizers)))


@settings(max_examples=40, deadline=None)
@given(long_documents(), chunkers_at_maxima())
def test_the_t51_properties_hold_at_the_maxima(
    document: ParsedDocument, chunker: StructuralChunker
) -> None:
    chunks = check_invariants(chunker, document)
    longest = max(len(block.text) for page in document.pages for block in page.blocks)
    if (
        isinstance(chunker.tokenizer, CharTokenizer)
        and longest > MAX_TOKENS_PER_CHUNK_MAX
    ):
        assert len(chunks) > 1


def test_it_is_a_chunker_with_revision_inputs() -> None:
    chunker = StructuralChunker()
    assert isinstance(chunker, Chunker)
    assert isinstance(EstimatingTokenizer(), Tokenizer)
    assert chunker.name == "structural"
    assert chunker.tokenizer_version == "doctools-estimate-1"
    assert "max_chunks" not in chunker.config
    other = StructuralChunker(ChunkingOptions(max_chunks=5))
    assert config_hash(other.config) == config_hash(chunker.config)
    changed = StructuralChunker(ChunkingOptions(overlap_tokens=0))
    assert config_hash(changed.config) != config_hash(chunker.config)
    chars = StructuralChunker(tokenizer=CharTokenizer())
    assert chars.tokenizer_version == "chars-1"


def test_chunking_is_deterministic_and_round_trips_the_chunks_artifact() -> None:
    text = " ".join(f"Sentence {n} of the body." for n in range(300))
    document = doc([("heading", "Report"), ("text", text)], [("table", "|a|b|\n|1|2|")])
    chunker = StructuralChunker(
        ChunkingOptions(target_tokens=60, max_tokens_per_chunk=80)
    )
    chunks = check_invariants(chunker, document)
    assert chunks == chunker.chunk(document)
    normalization = "2" * 32
    revision = chunk_revision(
        normalization,
        chunker.name,
        chunker.version,
        chunker.tokenizer_version,
        chunker.config,
    )
    header = ChunksHeaderFields(
        object_id="obj-1",
        run_id="run-1",
        attempt=1,
        source_sha256="5" * 64,
        parse_revision="1" * 32,
        normalization_revision=normalization,
        producer=ChunkProducer(
            doctools_version=chunker.version,
            chunker=chunker.name,
            chunker_version=chunker.version,
            tokenizer_version=chunker.tokenizer_version,
            config_hash=config_hash(chunker.config),
        ),
        document_sha256=document_sha256(document),
        chunk_revision=revision,
        produced_at="2026-12-06T00:00:00Z",
    )
    out = io.BytesIO()
    write_chunks(chunks, out, header=header)
    data = out.getvalue()
    result = read_chunks(
        io.BytesIO(data),
        expected_size=len(data),
        expected_sha256=hashlib.sha256(data).hexdigest(),
        limits=ReaderLimits(),
        expected_identity=ArtifactIdentity(
            object_id="obj-1",
            run_id="run-1",
            attempt=1,
            source_sha256="5" * 64,
            parse_revision="1" * 32,
            normalization_revision=normalization,
        ),
        expected_chunk_revision=revision,
    )
    assert result.chunks == chunks
    assert Counter(chunk.kind for chunk in chunks) == {
        "text": len(chunks) - 1,
        "table": 1,
    }
