"""
The pinned ``ffprobe`` under real containment (T42, media Q9).

Run by ``tests/docker/run-privileged.sh`` in the ffprobe image
(``tests/docker/sandbox-ffprobe.Dockerfile``: the test image plus Debian's
ffmpeg) as root with exactly the D-25 capabilities; skipped everywhere else,
including the default test image, which carries no ``ffprobe``. The
supervisor runs the real binary, pinned by its SHA-256, with C-19's argv and
the same attempt uid, rlimits, seccomp filter, stream policy and output
validation as ``parse``.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from doctools_m8.sandbox import startup
from doctools_m8.sandbox.__main__ import _parser_versions
from doctools_m8.sandbox.manifest import FFPROBE_EXTENSIONS
from tests.pdf_factory import make_pdf
from tests.privileged.harness import CAPS, PRIVILEGED, Deployment
from tests.sandbox_support import settings

FFPROBE = Path("/usr/bin/ffprobe")
pytestmark = pytest.mark.skipif(
    not (PRIVILEGED and FFPROBE.exists()),
    reason="needs the ffprobe image under D-25 (tests/docker/run-privileged.sh)",
)


def pinned() -> dict[str, str]:
    """The settings that enable the kind: the binary and its digest."""
    digest = hashlib.sha256(FFPROBE.read_bytes()).hexdigest()
    return {"ffprobe_path": str(FFPROBE), "ffprobe_sha256": digest}


def tone() -> bytes:
    """One second of 8 kHz mono 16-bit PCM, from the standard library."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x10" * 8000)
    return buffer.getvalue()


def clip(directory: Path, name: str) -> bytes:
    """Two seconds of a test pattern, encoded by the image's own ffmpeg."""
    encoder = {"in.mkv": ["-c:v", "mpeg4", "-f", "matroska"], "in.mp4": ["-f", "mp4"]}
    target = directory / name
    subprocess.run(  # noqa: S603 - fixed argv, the image's ffmpeg
        ["/usr/bin/ffmpeg", "-loglevel", "error", "-f", "lavfi"]
        + ["-i", "testsrc=duration=2:size=320x240:rate=10", *encoder[name]]
        + [str(target)],
        check=True,
    )
    return target.read_bytes()


def probe(d: Deployment, name: str, data: bytes, **caps: int) -> str:
    return d.submit(
        {name: data}, kind="ffprobe", inputs=(name,), caps=dict(CAPS, **caps)
    )


def test_the_pinned_binary_passes_the_start_up_check() -> None:
    config = settings(**pinned())
    assert _parser_versions(config)["ffprobe"] == f"sha256:{config.ffprobe_sha256}"
    with pytest.raises(startup.StartupError, match="differs from the pin"):
        startup.check_ffprobe(str(FFPROBE), "0" * 64)


@pytest.mark.parametrize(
    ("name", "codec_type"),
    [("in.wav", "audio"), ("in.mkv", "video"), ("in.mp4", "video")],
)
def test_ffprobe_describes_the_media(
    deploy: Callable[..., Deployment], name: str, codec_type: str
) -> None:
    d = deploy(**pinned())
    data = tone() if name == "in.wav" else clip(d.root, name)
    invocation_id = probe(d, name, data)
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert record["status"] == "done", record
    published = d.output(invocation_id, "ffprobe.json")
    (output,) = record["outputs"]
    assert output["name"] == "ffprobe.json"
    assert output["sha256"] == hashlib.sha256(published).hexdigest()
    described: dict[str, Any] = json.loads(published)
    demuxer = FFPROBE_EXTENSIONS[name.removeprefix("in.")]
    assert described["format"]["format_name"] == demuxer
    assert [s["codec_type"] for s in described["streams"]] == [codec_type]
    assert record["streams"]["truncated"] is False
    d.contained()


def test_a_foreign_container_fails_and_its_stderr_is_only_counted(
    deploy: Callable[..., Deployment],
) -> None:
    # A PDF named in.mkv: the pinned demuxer refuses it and ffprobe says so
    # on stderr, which the supervisor drains to its cap and discards.
    d = deploy(**pinned())
    pdf = make_pdf(d.root / "src.pdf", [[("Hello", 10)]]).read_bytes()
    invocation_id = probe(d, "in.mkv", pdf, max_stream_bytes=8)
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert record["status"] == "failed"
    assert record["streams"] == {
        "stdout_bytes": 0,
        "stderr_bytes": 8,
        "truncated": True,
    }
    d.contained()


def test_ffprobe_cannot_start_under_a_tiny_address_space(
    deploy: Callable[..., Deployment],
) -> None:
    d = deploy(**pinned())
    invocation_id = probe(d, "in.wav", tone(), memory_bytes=4 << 20)
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert (record["status"], record["outputs"]) == ("failed", [])
    d.contained()


def test_the_output_cap_kills_ffprobe_and_nothing_is_published(
    deploy: Callable[..., Deployment],
) -> None:
    # RLIMIT_FSIZE is the output cap: the kernel ends ffprobe with SIGXFSZ at
    # 64 bytes, an output breach, so it ends killed with its output unread.
    d = deploy(**pinned())
    invocation_id = probe(d, "in.wav", tone(), max_output_bytes=64)
    assert d.sup.turn()
    record = d.status(invocation_id)
    assert (record["status"], record["outputs"]) == ("killed", [])
    assert record["kill_reason"] == "output_bytes"
    assert not (d.alpha / ".out" / invocation_id).exists()
    d.contained()
