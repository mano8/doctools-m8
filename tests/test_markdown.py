"""
``render_markdown`` (``T50a``, amendment A3 rule 5): deterministic, one marker
per page, and HTML in block text escaped, never passed through.
"""

from __future__ import annotations

import re

from hypothesis import given, settings
from hypothesis import strategies as st

import doctools_m8
from doctools_m8.markdown import PAGE_MARKER, render_markdown
from doctools_m8.models import Block, Page, ParsedDocument
from doctools_m8.ocr import OcrPlanner

PDF = "application/pdf"


def doc(*pages: list[str], source: str = "text_layer") -> ParsedDocument:
    return ParsedDocument(
        media_type=PDF,
        pages=tuple(
            Page(
                page_number=number,
                blocks=tuple(
                    Block(
                        block_id=f"p{number}-b{index}",
                        page_number=number,
                        text=text,
                        source=source,  # type: ignore[arg-type]
                    )
                    for index, text in enumerate(texts, start=1)
                ),
            )
            for number, texts in enumerate(pages, start=1)
        ),
    )


def test_the_rendition_has_one_marker_per_page_and_blank_lines_between_blocks() -> None:
    rendered = render_markdown(doc(["# Title", "Body."], [], ["| a | b |\n|---|---|"]))
    assert rendered == (
        "<!-- page 1 -->\n\n# Title\n\nBody.\n\n"
        "<!-- page 2 -->\n\n"
        "<!-- page 3 -->\n\n| a | b |\n|---|---|\n"
    )


def test_an_empty_document_renders_an_empty_line() -> None:
    assert render_markdown(ParsedDocument(media_type=PDF)) == "\n"


def test_a_script_block_is_escaped_never_passed_through() -> None:
    rendered = render_markdown(
        doc(['<script>alert("x")</script> & <img src=x onerror=1>'])
    )
    assert "<script>" not in rendered and "<img" not in rendered
    assert '&lt;script&gt;alert("x")&lt;/script&gt; &amp; &lt;img' in rendered


def test_a_block_cannot_forge_a_page_marker() -> None:
    rendered = render_markdown(doc(["<!-- page 9 -->", "text"]))
    assert rendered.count("<!--") == 1
    assert "&lt;!-- page 9 --&gt;" in rendered


def test_an_ocr_page_renders_its_markdown() -> None:
    merged = OcrPlanner().merge(
        doc(["text layer"]), _Ocr((_Page(0, "# Scanned\n\nBody of the scan."),))
    )
    assert render_markdown(merged) == (
        "<!-- page 1 -->\n\n# Scanned\n\nBody of the scan.\n"
    )


def test_the_package_exposes_it() -> None:
    assert doctools_m8.render_markdown is render_markdown


class _Page:
    def __init__(self, index: int, markdown: str) -> None:
        self.index = index
        self.markdown = markdown


class _Ocr:
    def __init__(self, pages: tuple[_Page, ...]) -> None:
        self.pages = pages


TEXT = st.text(alphabet=st.sampled_from(list("ab <>&\"'/!-#|\n\té")), max_size=60)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.lists(TEXT, max_size=4), max_size=5))
def test_the_rendition_is_stable_and_never_holds_raw_html(
    pages: list[list[str]],
) -> None:
    document = doc(*pages)
    rendered = render_markdown(document)
    again = render_markdown(
        ParsedDocument.model_validate_json(document.model_dump_json())
    )
    assert rendered == again
    assert rendered.endswith("\n")
    markers = re.findall(r"<!-- page (\d+) -->", rendered)
    assert markers == [str(n) for n in range(1, len(pages) + 1)]
    without_markers = re.sub(r"<!-- page \d+ -->", "", rendered)
    assert "<" not in without_markers and ">" not in without_markers
    assert PAGE_MARKER.format(page_number=1) in rendered or not pages
