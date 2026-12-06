"""
The pinned Docling model artifacts of the ``[docling]`` extra (``T65``).

Docling loads its layout and table-structure models from disk. Every file it
may load is pinned in ``docling_models.lock.json`` (shipped in the package) by
Hugging Face repository, **commit** revision, path, size and SHA-256:

* the image build fetches each pinned file at its pinned commit and keeps it
  only when size and digest match (``docker/fetch_docling_models.py``: the
  network is used at build time, never by this package);
* :func:`verify_models` runs at **parse** time, before any model is loaded. The
  tree under the models root must hold exactly the pinned files: a missing,
  altered, extra, linked or non-regular entry fails with
  :class:`ModelIntegrityError`. It walks descriptor-relatively and opens every
  file ``O_NOFOLLOW | O_NONBLOCK``;
* :func:`build_manifest` is the image's build manifest. It records the lock, the
  model digests, the installed package versions and the base image. The
  sandbox supervisor hashes that manifest into its attested ``runtime``
  (C-19).

Stdlib and pydantic only, with no network code: it imports no Docling, so the
core suite tests it.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
from collections.abc import Iterator, Mapping, Sequence
from importlib import metadata, resources
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    Strict,
    StringConstraints,
    model_validator,
)

from doctools_m8._jcs import canonicalize

__all__ = [
    "LOCK_RESOURCE",
    "ModelFile",
    "ModelIntegrityError",
    "ModelLock",
    "ModelPin",
    "build_manifest",
    "installed_packages",
    "load_lock",
    "main",
    "verify_models",
]

LOCK_RESOURCE: Final = "docling_models.lock.json"
_STEP: Final = 1024 * 1024

_PathPart = r"[A-Za-z0-9_][A-Za-z0-9._-]*"


class ModelIntegrityError(ValueError):
    """The model tree is not exactly the pinned one; nothing may load from it."""

    code: Final = "model_integrity"

    def __init__(self, detail: str) -> None:
        super().__init__(f"model_integrity: {detail}")
        self.detail = detail


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class ModelFile(_Model):
    """One pinned file, relative to its repository folder."""

    path: Annotated[
        str,
        StringConstraints(max_length=512, pattern=rf"^{_PathPart}(/{_PathPart})*$"),
    ]
    size: PositiveInt
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ModelPin(_Model):
    """One Hugging Face repository at one commit, and the files taken from it."""

    repo_id: Annotated[
        str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+$")
    ]
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    """A full commit SHA: a branch or tag can move, a commit cannot."""
    files: Annotated[tuple[ModelFile, ...], Strict(False), Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_paths(self) -> Self:
        paths = [entry.path for entry in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError(f"duplicate file path in {self.repo_id}")
        return self

    @property
    def folder(self) -> str:
        """The folder Docling resolves under its ``artifacts_path``."""
        return self.repo_id.replace("/", "--")


class ModelLock(_Model):
    """``docling_models.lock.json``: every model file Docling may load."""

    v: Literal[1]
    models: Annotated[tuple[ModelPin, ...], Strict(False), Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_folders(self) -> Self:
        folders = [pin.folder for pin in self.models]
        if len(set(folders)) != len(folders):
            raise ValueError("duplicate model repository")
        return self

    def expected(self) -> dict[str, ModelFile]:
        """Every pinned file by its path under the models root."""
        return {
            f"{pin.folder}/{entry.path}": entry
            for pin in self.models
            for entry in pin.files
        }

    def digests(self) -> list[dict[str, object]]:
        """The pins as they enter ``parser_config`` and the build manifest."""
        return [
            {
                "repo_id": pin.repo_id,
                "revision": pin.revision,
                "files": {entry.path: entry.sha256 for entry in pin.files},
            }
            for pin in self.models
        ]


def load_lock() -> ModelLock:
    """The lock shipped in the package."""
    data = resources.files("doctools_m8").joinpath(LOCK_RESOURCE).read_bytes()
    return ModelLock.model_validate_json(data)


# -- verify -----------------------------------------------------------------


def _hash_fd(fd: int, size: int) -> str:
    """SHA-256 of exactly ``size`` bytes; never reads past ``size + 1``."""
    digest = hashlib.sha256()
    total = 0
    while piece := os.read(fd, min(_STEP, size + 1 - total)):
        total += len(piece)
        if total > size:
            break
        digest.update(piece)
    if total != size:
        raise ModelIntegrityError("a model file changed size while it was read")
    return digest.hexdigest()


def _check_file(name: str, dir_fd: int, relative: str, expected: ModelFile) -> None:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    fd = os.open(name, flags, dir_fd=dir_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ModelIntegrityError(f"{relative} is not a regular file")
        if info.st_size != expected.size:
            raise ModelIntegrityError(
                f"{relative} is {info.st_size} bytes, pinned {expected.size}"
            )
        if _hash_fd(fd, expected.size) != expected.sha256:
            raise ModelIntegrityError(f"{relative} does not match its pinned SHA-256")
    finally:
        os.close(fd)


def _entries(root: str) -> Iterator[tuple[str, str, int, bool]]:
    """``(relative path, name, dir_fd, is_dir)`` below ``root``, links never followed."""
    for dirpath, dirnames, filenames, dir_fd in os.fwalk(root, follow_symlinks=False):
        prefix = os.path.relpath(dirpath, root)
        for name in sorted(dirnames) + sorted(filenames):
            relative = name if prefix == "." else f"{prefix}/{name}"
            mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                yield relative, name, dir_fd, True
            elif stat.S_ISREG(mode):
                yield relative, name, dir_fd, False
            else:
                raise ModelIntegrityError(f"{relative} is not a regular file")


def _require_directory(root: str) -> None:
    try:
        info = os.stat(root, follow_symlinks=False)
    except OSError:
        raise ModelIntegrityError("the models root does not exist") from None
    if not stat.S_ISDIR(info.st_mode):
        raise ModelIntegrityError("the models root is not a directory")


def _parents(paths: list[str]) -> set[str]:
    """Every directory a pinned file lies in, relative to the root."""
    return {
        "/".join(path.split("/")[:depth])
        for path in paths
        for depth in range(1, path.count("/") + 1)
    }


def verify_models(root: str | os.PathLike[str], lock: ModelLock | None = None) -> None:
    """
    Require the tree under ``root`` to be exactly the pinned model files.

    Raises :class:`ModelIntegrityError` on the first missing, altered, extra,
    linked or non-regular entry.
    """
    lock = lock or load_lock()
    root = os.fspath(root)
    _require_directory(root)
    expected = lock.expected()
    parents = _parents(list(expected))
    seen: set[str] = set()
    for relative, name, dir_fd, is_dir in _entries(root):
        if is_dir and relative not in parents:
            raise ModelIntegrityError(f"unexpected directory {relative}")
        if is_dir:
            continue
        if relative not in expected:
            raise ModelIntegrityError(f"unexpected file {relative}")
        _check_file(name, dir_fd, relative, expected[relative])
        seen.add(relative)
    missing = sorted(set(expected) - seen)
    if missing:
        raise ModelIntegrityError(f"missing {missing[0]}")


# -- build manifest ---------------------------------------------------------


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while piece := handle.read(_STEP):
            digest.update(piece)
    return digest.hexdigest()


def installed_packages() -> dict[str, str]:
    """Every installed distribution, by normalized name."""
    packages: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            packages[name.lower().replace("_", "-")] = dist.version
    return dict(sorted(packages.items()))


def build_manifest(
    *,
    base_image: str,
    requirements_lock: str | os.PathLike[str],
    lock: ModelLock | None = None,
    packages: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """The image's build manifest: base, package lock, packages and model digests."""
    lock = lock or load_lock()
    return {
        "v": 1,
        "base_image": base_image,
        "requirements_lock_sha256": _sha256_file(os.fspath(requirements_lock)),
        "packages": dict(packages if packages is not None else installed_packages()),
        "models": lock.digests(),
    }


# -- command line -----------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m doctools_m8.docling_models")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="require exactly the pinned models")
    verify.add_argument("root")
    manifest = commands.add_parser("manifest", help="write the build manifest")
    manifest.add_argument("--base-image", required=True)
    manifest.add_argument("--requirements-lock", required=True)
    manifest.add_argument("--out", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """``verify ROOT`` or ``manifest --base-image … --requirements-lock … --out …``."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "verify":
            verify_models(args.root)
        else:
            body = build_manifest(
                base_image=args.base_image, requirements_lock=args.requirements_lock
            )
            with open(args.out, "xb") as out:
                out.write(canonicalize(body))
    except ModelIntegrityError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - the command-line entry point
    sys.exit(main())
