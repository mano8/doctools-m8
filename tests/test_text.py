"""T42 PlainTextParser: bounded reading, bounded encodings, honest blocks."""

from __future__ import annotations

import codecs
import os
from pathlib import Path

import pytest

import doctools_m8
from doctools_m8 import text as text_module
from doctools_m8.text import PlainTextParser, TextError, TextLimits, decode_text


def write(tmp_path: Path, data: bytes, name: str = "in.txt") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("media_type", ["text/plain", "text/csv", "application/json"])
def test_each_v1_text_format_parses(tmp_path: Path, media_type: str) -> None:
    path = write(tmp_path, b"first paragraph\nline two\r\n\r\nsecond\n\n\n")
    document = PlainTextParser().parse(path, media_type=media_type)
    assert document.media_type == media_type
    (page,) = document.pages
    assert [block.text for block in page.blocks] == [
        "first paragraph\nline two",
        "second",
    ]
    assert {block.kind for block in page.blocks} == {"text"}
    assert document.metadata == {"encoding": "utf-8"}


def test_json_is_never_interpreted(tmp_path: Path) -> None:
    raw = b'{"a": [1, 2, {"b": "not decoded"}], "a": 3}'
    document = PlainTextParser().parse(
        write(tmp_path, raw), media_type="application/json"
    )
    assert document.pages[0].blocks[0].text == raw.decode()


def test_other_media_types_are_refused(tmp_path: Path) -> None:
    with pytest.raises(TextError) as caught:
        PlainTextParser().parse(write(tmp_path, b"x"), media_type="text/html")
    assert caught.value.code == "unsupported_media_type"


@pytest.mark.parametrize(
    ("data", "text", "codec"),
    [
        (codecs.BOM_UTF8 + "é".encode(), "é", "utf-8-sig"),
        (codecs.BOM_UTF8 + b"\xff", "\xef\xbb\xbf\xff", "latin-1"),
        ("é€".encode("utf-16"), "é€", "utf-16"),
        (codecs.BOM_UTF16_BE + "z".encode("utf-16-be"), "z", "utf-16"),
        ("é".encode(), "é", "utf-8"),
        (b"caf\xe9", "café", "latin-1"),
    ],
)
def test_encoding_is_bounded_to_three_families(
    data: bytes, text: str, codec: str
) -> None:
    assert decode_text(data) == (text, codec)


def test_invalid_utf16_after_its_bom_is_refused() -> None:
    with pytest.raises(TextError) as caught:
        decode_text(codecs.BOM_UTF16_LE + b"\x00\xd8")  # a lone high surrogate
    assert caught.value.code == "encoding"


def test_input_over_the_cap_is_refused_unread(tmp_path: Path) -> None:
    with pytest.raises(TextError) as caught:
        PlainTextParser(TextLimits(max_input_bytes=4)).parse(
            write(tmp_path, b"12345"), media_type="text/plain"
        )
    assert caught.value.code == "input_cap"


def test_input_growing_past_the_cap_during_the_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(tmp_path, b"1234")
    real_read = os.read

    def growing_read(fd: int, n: int) -> bytes:
        with open(path, "ab") as fh:
            fh.write(b"more")
        return real_read(fd, n)

    monkeypatch.setattr(text_module.os, "read", growing_read)
    with pytest.raises(TextError) as caught:
        PlainTextParser(TextLimits(max_input_bytes=6)).parse(
            path, media_type="text/plain"
        )
    assert caught.value.code == "input_cap"


@pytest.mark.parametrize("kind", ["missing", "fifo", "symlink", "directory"])
def test_only_a_regular_file_is_read(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "in.txt"
    if kind == "fifo":
        os.mkfifo(target)
    elif kind == "symlink":
        target.symlink_to(write(tmp_path, b"x", "real.txt"))
    elif kind == "directory":
        target.mkdir()
    with pytest.raises(TextError) as caught:
        PlainTextParser().parse(target, media_type="text/plain")
    assert caught.value.code == "not_a_file"


def test_the_text_cap(tmp_path: Path) -> None:
    with pytest.raises(TextError) as caught:
        PlainTextParser(TextLimits(max_text_bytes=3)).parse(
            write(tmp_path, b"abcd"), media_type="text/plain"
        )
    assert caught.value.code == "text_cap"


def test_long_paragraphs_are_cut_at_lines_then_hard(tmp_path: Path) -> None:
    data = ("aaaa\nbbbb\ncccc\n" + "d" * 11 + "\n\n" + "€€").encode()
    parser = PlainTextParser(TextLimits(max_block_bytes=10))
    blocks = (
        parser.parse(write(tmp_path, data), media_type="text/plain").pages[0].blocks
    )
    texts = [block.text for block in blocks]
    assert texts == ["aaaa\nbbbb", "cccc", "dddddddddd", "d", "€€"]
    assert all(len(t.encode()) <= 10 for t in texts)
    assert [block.block_id for block in blocks] == [f"p1-b{i}" for i in range(1, 6)]


def test_a_cap_below_one_character_still_makes_progress(tmp_path: Path) -> None:
    parser = PlainTextParser(TextLimits(max_block_bytes=1))
    blocks = parser.parse(write(tmp_path, "€a".encode()), media_type="text/plain")
    assert [block.text for block in blocks.pages[0].blocks] == ["€", "a"]


def test_whitespace_only_input_has_no_blocks(tmp_path: Path) -> None:
    document = PlainTextParser().parse(
        write(tmp_path, b"  \n\n\t\n"), media_type="text/plain"
    )
    assert document.pages[0].blocks == ()


def test_parser_identity() -> None:
    parser = PlainTextParser(TextLimits(max_block_bytes=5))
    assert parser.name == "plaintext" and parser.version == doctools_m8.__version__
    assert parser.config["max_block_bytes"] == 5
