"""
The Markdown rendition of a parsed document (``T50a``, amendment A3 rule 5).

Pure Python, part of the core; the media plan's ``T61a`` serves it.
:func:`render_markdown` is a deterministic function of the document: each
page starts with its own marker line, ``<!-- page N -->``, followed by its
blocks in reading order, separated by a blank line. An OCR page's blocks are
the provider's Markdown, so tables and headings it emitted pass through.

**HTML is escaped, never passed through.** Block text comes from a document
or a provider, so every ``&``, ``<`` and ``>`` in it is written as an HTML
entity. A block therefore cannot open a tag, a script or a comment, and it
cannot forge a page marker, which is the only markup this module writes.
Markdown syntax itself (links included) is kept: a renderer that serves the
rendition still applies its own link and URL policy.
"""

from __future__ import annotations

from html import escape
from typing import Final

from doctools_m8.models import Page, ParsedDocument

__all__ = ["PAGE_MARKER", "render_markdown"]

PAGE_MARKER: Final = "<!-- page {page_number} -->"
"""The line that opens each page; block text can never contain one."""

_BLOCK_SEPARATOR: Final = "\n\n"


def _page(page: Page) -> str:
    parts = [PAGE_MARKER.format(page_number=page.page_number)]
    parts.extend(escape(block.text, quote=False) for block in page.blocks)
    return _BLOCK_SEPARATOR.join(parts)


def render_markdown(document: ParsedDocument) -> str:
    """
    ``document`` as Markdown: one marker per page, HTML in the text escaped.

    The same document always gives the same text, which ends with a newline.
    """
    return _BLOCK_SEPARATOR.join(_page(page) for page in document.pages) + "\n"
