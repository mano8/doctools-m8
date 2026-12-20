"""doctools-m8 — media-neutral document toolkit: models, revisions, the artifact envelope, parsers, the sandbox supervisor and the provenance verifier."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from doctools_m8.markdown import render_markdown

__version__ = "0.2.0"

__all__ = ["__version__", "render_markdown"]


def __getattr__(name: str) -> object:
    """``render_markdown`` is imported on first use, so the package imports nothing."""
    if name == "render_markdown":
        from doctools_m8.markdown import render_markdown

        return render_markdown
    raise AttributeError(f"module 'doctools_m8' has no attribute {name!r}")
