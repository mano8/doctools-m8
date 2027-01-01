"""
The OCR planner (``T50``): the plan, the merge and its determinism.

The OCR results are fakes shaped like ``ai_sdk_m8``'s ``OcrResult`` (the
fake provider): the core reads only ``pages[].index`` and
``pages[].markdown``. One test uses the real ``OcrResult`` model.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from doctools_m8._jcs import canonicalize
from doctools_m8.models import Block, Page, ParsedDocument
from doctools_m8.ocr import OcrMergeError, OcrPlan, OcrPlanner
from doctools_m8.revisions import document_sha256

PDF = "application/pdf"


@dataclass(frozen=True)
class FakePage:
    index: int
    markdown: str


@dataclass(frozen=True)
class FakeResult:
    pages: tuple[FakePage, ...]


def fake_ocr(*numbers: int) -> FakeResult:
    """A fake provider's answer for one-based ``numbers``."""
    return FakeResult(
        tuple(
            FakePage(n - 1, f"# Page {n}\n\nScanned body of page {n}.") for n in numbers
        )
    )


def document(layout: str, media_type: str = PDF) -> ParsedDocument:
    """``t`` a page with text, ``s`` a scanned page (no block)."""
    pages = []
    for number, kind in enumerate(layout, start=1):
        blocks = (
            (
                Block(
                    block_id=f"p{number}-b1", page_number=number, text=f"text {number}"
                ),
            )
            if kind == "t"
            else ()
        )
        pages.append(Page(page_number=number, width=612, height=792, blocks=blocks))
    return ParsedDocument(
        media_type=media_type, pages=tuple(pages), metadata={"k": "v"}
    )


PLANNER = OcrPlanner()


# -- plan ------------------------------------------------------------------------


def test_the_plan_is_every_pdf_page_text_layer_or_not() -> None:
    """Amendment A3: OCR converts the whole PDF, the text layer included."""
    plan = PLANNER.plan(document("tstss"))
    assert plan.pages == (1, 2, 3, 4, 5)
    assert plan.option_pages == (0, 1, 2, 3, 4)


def test_a_text_layer_pdf_is_planned_whole() -> None:
    plan = PLANNER.plan(document("ttt"))
    assert plan.pages == (1, 2, 3) and plan.option_pages == (0, 1, 2)


def test_an_empty_plan_has_no_option_pages() -> None:
    assert OcrPlan().option_pages is None
    assert PLANNER.plan(ParsedDocument(media_type=PDF)).pages == ()


def test_textless_is_the_a2_report_of_pages_without_text() -> None:
    assert PLANNER.textless(document("tstss")).pages == (2, 4, 5)
    assert PLANNER.textless(document("ttt")).pages == ()
    assert PLANNER.textless(document("s", "text/plain")).pages == ()
    merged = PLANNER.merge(document("ss"), FakeResult((FakePage(0, ""),)))
    assert PLANNER.textless(merged).pages == (2,)


@pytest.mark.parametrize("media_type", ["text/plain", "text/csv", "application/json"])
def test_a_text_format_is_never_planned(media_type: str) -> None:
    assert PLANNER.plan(document("s", media_type)).pages == ()
    assert PLANNER.plan(document("t", media_type)).pages == ()


def test_an_ocr_filled_page_is_not_planned_again() -> None:
    merged = PLANNER.merge(document("ss"), FakeResult((FakePage(0, ""),)))
    assert merged.pages[0].ocr and not merged.pages[0].blocks  # a blank scan
    assert PLANNER.plan(merged).pages == (2,)


@pytest.mark.parametrize("pages", [(0,), (2, 2), (3, 1)])
def test_a_plan_is_one_based_and_strictly_increasing(pages: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError):
        OcrPlan(pages=pages)


def test_the_plan_reports_the_pages_the_gateway_did_not_return() -> None:
    plan = PLANNER.plan(document("ssts"))
    assert plan.missing(fake_ocr(2)) == (1, 3, 4)
    assert plan.missing(fake_ocr(1, 2, 3, 4)) == ()


# -- merge -----------------------------------------------------------------------


def test_merge_fills_each_returned_page_in_place() -> None:
    partial = document("tst")
    merged = PLANNER.merge(partial, fake_ocr(2))
    assert [p.page_number for p in merged.pages] == [1, 2, 3]
    assert merged.pages[0] == partial.pages[0] and merged.pages[2] == partial.pages[2]
    page = merged.pages[1]
    assert page.ocr and (page.width, page.height) == (612, 792)
    assert [(b.block_id, b.source, b.kind) for b in page.blocks] == [
        ("p2-b1", "ocr", "text"),
        ("p2-b2", "ocr", "text"),
    ]
    assert page.blocks[0].text == "# Page 2"
    assert merged.media_type == PDF and merged.metadata == {"k": "v"}
    assert merged.ocr_pages == 1


def test_a_returned_page_replaces_its_text_layer() -> None:
    """A3 rule 2: the text layer is not kept beside the OCR blocks."""
    partial = document("tst")
    merged = PLANNER.merge(partial, fake_ocr(1, 2, 3))
    for page in merged.pages:
        assert page.ocr and [b.source for b in page.blocks] == ["ocr", "ocr"]
        assert not any(b.text.startswith("text ") for b in page.blocks)
    assert merged.ocr_pages == 3 and PLANNER.plan(merged).pages == ()


def test_a_planned_page_not_returned_keeps_its_text_layer() -> None:
    """A3 rule 3: the per-page failure keeps its text, ``ocr = false``."""
    partial = document("ts")
    merged = PLANNER.merge(partial, fake_ocr(2))
    assert merged.pages[0] == partial.pages[0]
    assert not merged.pages[0].ocr and merged.pages[0].blocks[0].text == "text 1"
    assert PLANNER.plan(merged).pages == (1,)  # its OCR failed


def test_blank_ocr_never_replaces_a_text_layer() -> None:
    """A blank OCR page keeps the text layer and stays planned: partial."""
    partial = document("ts")
    merged = PLANNER.merge(partial, FakeResult((FakePage(0, " \n\n"), FakePage(1, ""))))
    assert merged.pages[0] == partial.pages[0]  # the text layer, ocr = false
    assert merged.pages[1].ocr and merged.pages[1].blocks == ()  # a blank scan
    assert PLANNER.plan(merged).pages == (1,)


@pytest.mark.parametrize(
    "ocr",
    [
        pytest.param(FakeResult((FakePage(-1, "a"),)), id="before-the-first-page"),
        pytest.param(fake_ocr(2, 4), id="a-page-beyond-the-document"),
        pytest.param(FakeResult((FakePage(1, "a"), FakePage(1, "b"))), id="repeated"),
    ],
)
def test_an_ocr_page_outside_the_plan_is_refused(ocr: FakeResult) -> None:
    with pytest.raises(OcrMergeError) as caught:
        PLANNER.merge(document("ts"), ocr)
    assert caught.value.code == "ocr_mismatch"


def test_a_text_format_merges_no_ocr_page() -> None:
    with pytest.raises(OcrMergeError):
        PLANNER.merge(document("s", "text/plain"), fake_ocr(1))


def test_an_already_merged_page_is_refused() -> None:
    merged = PLANNER.merge(document("ss"), fake_ocr(1))
    with pytest.raises(OcrMergeError):
        PLANNER.merge(merged, fake_ocr(1))


def test_merge_takes_the_gateway_result_model() -> None:
    from ai_sdk_m8.schemas.ocr import OcrResult

    ocr = OcrResult.model_validate(
        {"pages": [{"index": 1, "width_px": 10, "height_px": 10, "markdown": "Hi"}]}
    )
    merged = PLANNER.merge(document("ts"), ocr)
    assert merged.pages[1].blocks[0].text == "Hi"


# -- properties ------------------------------------------------------------------

layouts = st.text(alphabet="ts", min_size=1, max_size=12)
markdown = st.text(alphabet="Ab é.#\n\t", max_size=80)
"""Headings, blank lines, punctuation and a non-ASCII letter: every split rule."""


@st.composite
def merges(draw: st.DrawFn) -> tuple[ParsedDocument, FakeResult]:
    partial = document(draw(layouts))
    planned = PLANNER.plan(partial).pages
    returned = draw(st.lists(st.sampled_from(planned), unique=True)) if planned else []
    pages = tuple(FakePage(n - 1, draw(markdown)) for n in sorted(returned))
    return partial, FakeResult(pages)


@settings(max_examples=200, deadline=None)
@given(merges())
def test_merge_keeps_page_order_and_every_unreturned_page(
    case: tuple[ParsedDocument, FakeResult],
) -> None:
    partial, ocr = case
    merged = PLANNER.merge(partial, ocr)
    returned = {page.index + 1 for page in ocr.pages}
    assert [p.page_number for p in merged.pages] == [
        p.page_number for p in partial.pages
    ]
    blank = {page.index + 1 for page in ocr.pages if not page.markdown.strip()}
    kept = {p.page_number for p in partial.pages if p.blocks} & blank
    for before, after in zip(partial.pages, merged.pages, strict=True):
        if before.page_number in returned - kept:
            assert after.ocr and {b.source for b in after.blocks} <= {"ocr"}
        else:
            assert after == before
    unfilled = set(PLANNER.plan(partial).missing(ocr)) | kept
    assert PLANNER.plan(merged).pages == tuple(sorted(unfilled))


@settings(max_examples=200, deadline=None)
@given(merges())
def test_merge_is_a_deterministic_function_of_its_inputs(
    case: tuple[ParsedDocument, FakeResult],
) -> None:
    partial, ocr = case
    first = PLANNER.merge(partial, ocr)
    again = OcrPlanner().merge(
        ParsedDocument.model_validate_json(partial.model_dump_json()), ocr
    )
    assert first == again
    assert canonicalize(first.model_dump(mode="json")) == canonicalize(
        again.model_dump(mode="json")
    )
    assert document_sha256(first) == document_sha256(again)
