"""
The argv of one invocation (C-19): the child module, or the pinned ``ffprobe``.

The supervisor builds every element from the validated manifest, the clamped
caps and its own settings. Inbox values reach argv only as fields of
:class:`~doctools_m8.sandbox._child.Spec`, which the child validates again,
or as an allowlisted input name.
"""

from __future__ import annotations

import sys

from doctools_m8.sandbox import _child
from doctools_m8.sandbox.launch import LaunchError
from doctools_m8.sandbox.manifest import FFPROBE_EXTENSIONS, JobManifest
from doctools_m8.sandbox.settings import Caps, SandboxSettings

__all__ = ["child_argv"]


def _ffprobe_argv(path: str, name: str) -> list[str]:
    demuxer = FFPROBE_EXTENSIONS[name.removeprefix("in.")]
    return [
        path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        demuxer,
        "-f",
        demuxer,
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-o",
        "ffprobe.json",
        f"file:../in/{name}",
    ]


def child_argv(
    manifest: JobManifest, caps: Caps, settings: SandboxSettings
) -> list[str]:
    """The argv that runs ``manifest``'s kind under ``caps``."""
    if manifest.kind == "ffprobe":
        if settings.ffprobe_path is None:  # the caller ended it ``unavailable``
            raise LaunchError("ffprobe has no pinned binary")
        return _ffprobe_argv(settings.ffprobe_path, manifest.inputs[0])
    spec = _child.Spec(
        kind=manifest.kind,
        inputs=manifest.inputs,
        caps=caps,
        parent=manifest.parent,
        envelope=manifest.envelope,
        produced_at=manifest.produced_at,
    )
    return [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "doctools_m8.sandbox._child",
        spec.model_dump_json(),
    ]
