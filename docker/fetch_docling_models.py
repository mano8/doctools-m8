"""
Fetch the pinned Docling models into an image at **build** time (``T65``).

    python -I docker/fetch_docling_models.py /opt/doctools-m8/docling-models

The only network use of the ``[docling]`` worker image. Every file named by
``doctools_m8/docling_models.lock.json`` is downloaded from its repository at its
pinned **commit**, hashed while it is written, and kept only when its size and
SHA-256 match the pin; a mismatch removes it and fails the build. The finished
tree is then verified as the parser verifies it at run time
(:func:`doctools_m8.docling_models.verify_models`), and made read-only.

This script is not part of the package: ``doctools_m8`` holds no network code.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Final, Protocol

from doctools_m8.docling_models import (
    ModelFile,
    ModelIntegrityError,
    ModelLock,
    load_lock,
    verify_models,
)

HF_ENDPOINT: Final = "https://huggingface.co"
_STEP: Final = 1024 * 1024
_TIMEOUT_SECONDS: Final = 60
_PART_SUFFIX: Final = ".part"


class Response(Protocol):
    """The part of an HTTP response the download reads."""

    def read(self, amount: int, /) -> bytes:
        """Return at most ``amount`` bytes; ``b""`` at the end."""
        ...


type Opener = Callable[[str], AbstractContextManager[Response]]


def https_open(url: str) -> AbstractContextManager[Response]:
    """Open ``url``; anything but ``https`` is refused."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-https model URL {url!r}")
    request = urllib.request.Request(url, headers={"User-Agent": "doctools-m8"})
    # The scheme is checked above; the bytes are verified against the lock.
    return urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS)  # nosec B310


def download(opener: Opener, url: str, dest: str, expected: ModelFile) -> None:
    """Write ``url`` to ``dest`` only if its size and SHA-256 match the pin."""
    part = dest + _PART_SUFFIX
    digest = hashlib.sha256()
    total = 0
    try:
        with opener(url) as response, open(part, "xb") as out:
            while piece := response.read(min(_STEP, expected.size + 1 - total)):
                total += len(piece)
                if total > expected.size:
                    break
                digest.update(piece)
                out.write(piece)
        if total != expected.size or digest.hexdigest() != expected.sha256:
            raise ModelIntegrityError(f"{url} does not match its pin")
        os.chmod(part, 0o444)
        os.replace(part, dest)
    finally:
        if os.path.lexists(part):
            os.unlink(part)


def fetch_models(
    root: str | os.PathLike[str],
    lock: ModelLock | None = None,
    *,
    opener: Opener | None = None,
    endpoint: str = HF_ENDPOINT,
) -> None:
    """
    Download every pinned file into ``root``, then verify the whole tree.

    ``root`` must not exist yet or be empty, so nothing unpinned survives in it.
    """
    lock = lock or load_lock()
    opener = opener or https_open
    root = os.fspath(root)
    os.makedirs(root, exist_ok=True)
    if os.listdir(root):
        raise ModelIntegrityError("the models root is not empty")
    for pin in lock.models:
        for entry in pin.files:
            dest = os.path.join(root, pin.folder, *entry.path.split("/"))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            url = (
                f"{endpoint}/{pin.repo_id}/resolve/{pin.revision}/"
                f"{urllib.parse.quote(entry.path)}"
            )
            download(opener, url, dest, entry)
    verify_models(root, lock)


def main(argv: Sequence[str]) -> int:
    """``fetch_docling_models.py ROOT``."""
    if len(argv) != 2:
        print("usage: fetch_docling_models.py ROOT", file=sys.stderr)
        return 2
    try:
        fetch_models(argv[1])
    except ModelIntegrityError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - the build entry point
    sys.exit(main(sys.argv))
