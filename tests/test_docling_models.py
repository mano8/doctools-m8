"""The pinned Docling model lock, its runtime verification and build manifest,
and the image's build-time fetch script (T65). Core suite: no Docling, no
network (a fake opener serves the bytes)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from pydantic import ValidationError

from doctools_m8 import docling_models
from doctools_m8._jcs import canonicalize
from doctools_m8.docling_models import (
    ModelFile,
    ModelIntegrityError,
    ModelLock,
    ModelPin,
    build_manifest,
    load_lock,
    main,
    verify_models,
)

ROOT = Path(__file__).resolve().parent.parent


def _load_fetch_script():  # type: ignore[no-untyped-def]
    path = ROOT / "docker" / "fetch_docling_models.py"
    spec = importlib.util.spec_from_file_location("fetch_docling_models", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fetch = _load_fetch_script()
HF_ENDPOINT = fetch.HF_ENDPOINT
fetch_models = fetch.fetch_models
LAYOUT = b'{"model_type": "layout"}'
WEIGHTS = bytes(range(256)) * 9
TABLE = b'{"model": "tableformer"}'
REV_A = "a" * 40
REV_B = "b" * 40


def _file(path: str, data: bytes) -> ModelFile:
    return ModelFile(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest())


BYTES = {
    "org--layout/config.json": LAYOUT,
    "org--layout/model.safetensors": WEIGHTS,
    "org--tables/artifacts/accurate/tm_config.json": TABLE,
}
LOCK = ModelLock(
    v=1,
    models=(
        ModelPin(
            repo_id="org/layout",
            revision=REV_A,
            files=(_file("config.json", LAYOUT), _file("model.safetensors", WEIGHTS)),
        ),
        ModelPin(
            repo_id="org/tables",
            revision=REV_B,
            files=(_file("artifacts/accurate/tm_config.json", TABLE),),
        ),
    ),
)


def _tree(root: Path) -> Path:
    for relative, data in BYTES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _refused(root: Path, needle: str) -> None:
    with pytest.raises(ModelIntegrityError) as caught:
        verify_models(root, LOCK)
    assert caught.value.code == "model_integrity"
    assert needle in caught.value.detail


# -- the shipped lock --------------------------------------------------------


def test_shipped_lock_pins_commits_and_digests() -> None:
    lock = load_lock()
    raw = json.loads((ROOT / "doctools_m8" / "docling_models.lock.json").read_text())
    assert lock == ModelLock.model_validate(raw)
    folders = {pin.folder for pin in lock.models}
    # The folders Docling resolves under artifacts_path.
    assert folders == {
        "docling-project--docling-layout-heron",
        "docling-project--docling-models",
    }
    for pin in lock.models:
        assert len(pin.revision) == 40
    assert (
        "docling-project--docling-models/model_artifacts/tableformer/accurate/tableformer_accurate.safetensors"
        in lock.expected()
    )


def test_lock_digests_are_what_config_and_manifest_record() -> None:
    assert LOCK.digests() == [
        {
            "repo_id": "org/layout",
            "revision": REV_A,
            "files": {
                "config.json": hashlib.sha256(LAYOUT).hexdigest(),
                "model.safetensors": hashlib.sha256(WEIGHTS).hexdigest(),
            },
        },
        {
            "repo_id": "org/tables",
            "revision": REV_B,
            "files": {
                "artifacts/accurate/tm_config.json": hashlib.sha256(TABLE).hexdigest()
            },
        },
    ]


@pytest.mark.parametrize(
    "pin",
    [
        {"repo_id": "org/x", "revision": "main", "files": []},
        {"repo_id": "org/x", "revision": "v2.3.0", "files": []},
        {"repo_id": "org/x", "revision": "A" * 40, "files": []},
        {"repo_id": "org/x", "revision": REV_A, "files": []},
        {"repo_id": "../x", "revision": REV_A, "files": []},
    ],
)
def test_pins_need_a_commit_and_files(pin: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ModelPin.model_validate(pin)


@pytest.mark.parametrize(
    "path", ["../escape", "/abs", "a//b", "a/../b", ".hidden", "a/", "a\\b", ""]
)
def test_file_paths_stay_inside_their_folder(path: str) -> None:
    with pytest.raises(ValidationError):
        ModelFile(path=path, size=1, sha256="0" * 64)


def test_duplicate_paths_and_repositories_are_refused() -> None:
    entry = _file("config.json", LAYOUT)
    with pytest.raises(ValidationError, match="duplicate file path"):
        ModelPin(repo_id="org/x", revision=REV_A, files=(entry, entry))
    pin = ModelPin(repo_id="org/x", revision=REV_A, files=(entry,))
    with pytest.raises(ValidationError, match="duplicate model repository"):
        ModelLock(v=1, models=(pin, pin))


# -- verify ------------------------------------------------------------------


def test_verify_accepts_exactly_the_pinned_tree(tmp_path: Path) -> None:
    verify_models(_tree(tmp_path), LOCK)


def test_an_altered_byte_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    weights = root / "org--layout" / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[100] ^= 1
    weights.write_bytes(bytes(data))
    _refused(root, "org--layout/model.safetensors does not match its pinned SHA-256")


def test_a_resized_file_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "org--layout" / "config.json").write_bytes(LAYOUT + b" ")
    _refused(root, "org--layout/config.json is 25 bytes, pinned 24")


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "org--tables" / "artifacts" / "accurate" / "tm_config.json").unlink()
    _refused(root, "missing org--tables/artifacts/accurate/tm_config.json")


def test_an_extra_file_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "org--layout" / "pytorch_model.bin").write_bytes(b"pickle")
    _refused(root, "unexpected file org--layout/pytorch_model.bin")


def test_an_extra_directory_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "org--tables" / "artifacts" / "fast").mkdir()
    _refused(root, "unexpected directory org--tables/artifacts/fast")


def test_a_symlinked_file_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    config = root / "org--layout" / "config.json"
    elsewhere = tmp_path.parent / f"{tmp_path.name}-config.json"
    elsewhere.write_bytes(LAYOUT)
    config.unlink()
    config.symlink_to(elsewhere)
    _refused(root, "org--layout/config.json is not a regular file")


def test_a_symlinked_directory_is_refused(tmp_path: Path) -> None:
    source = _tree(tmp_path / "source")
    root = tmp_path / "root"
    root.mkdir()
    (root / "org--layout").symlink_to(source / "org--layout")
    (root / "org--tables").symlink_to(source / "org--tables")
    _refused(root, "org--layout is not a regular file")


def test_a_fifo_is_refused_without_blocking(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    config = root / "org--layout" / "config.json"
    config.unlink()
    os.mkfifo(config)
    _refused(root, "org--layout/config.json is not a regular file")


def test_the_root_must_be_a_directory(tmp_path: Path) -> None:
    _refused(tmp_path / "absent", "the models root does not exist")
    (tmp_path / "file").write_bytes(b"")
    _refused(tmp_path / "file", "the models root is not a directory")
    link = tmp_path / "link"
    link.symlink_to(_tree(tmp_path / "tree"))
    _refused(link, "the models root is not a directory")


def test_verify_defaults_to_the_shipped_lock(tmp_path: Path) -> None:
    with pytest.raises(ModelIntegrityError, match="missing docling-project--"):
        verify_models(tmp_path)


def _pipe(data: bytes) -> int:
    read_fd, write_fd = os.pipe()
    os.write(write_fd, data)
    os.close(write_fd)
    return read_fd


@pytest.mark.parametrize("data", [b"x" * 9, b"x" * 11])
def test_hashing_stops_at_a_size_change(data: bytes) -> None:
    fd = _pipe(data)
    try:
        with pytest.raises(ModelIntegrityError, match="changed size"):
            docling_models._hash_fd(fd, 10)
    finally:
        os.close(fd)


# -- fetch -------------------------------------------------------------------


class _Server:
    """A fake opener: the URL must be the pinned one; the body is ``served``."""

    def __init__(self, served: dict[str, bytes]) -> None:
        self.served = served
        self.urls: list[str] = []

    @contextmanager
    def __call__(self, url: str) -> Iterator[io.BytesIO]:
        self.urls.append(url)
        yield io.BytesIO(self.served[url])


def _urls() -> dict[str, bytes]:
    return {
        f"{HF_ENDPOINT}/org/layout/resolve/{REV_A}/config.json": LAYOUT,
        f"{HF_ENDPOINT}/org/layout/resolve/{REV_A}/model.safetensors": WEIGHTS,
        f"{HF_ENDPOINT}/org/tables/resolve/{REV_B}/artifacts/accurate/tm_config.json": TABLE,
    }


def test_fetch_writes_the_pinned_files_read_only(tmp_path: Path) -> None:
    server = _Server(_urls())
    root = tmp_path / "models"
    fetch_models(root, LOCK, opener=server)
    assert server.urls == list(_urls())
    verify_models(root, LOCK)
    for relative in BYTES:
        assert (root / relative).stat().st_mode & 0o777 == 0o444


@pytest.mark.parametrize("body", [WEIGHTS[:-1], WEIGHTS + b"x", WEIGHTS[:-1] + b"\x00"])
def test_fetch_keeps_nothing_that_misses_its_pin(tmp_path: Path, body: bytes) -> None:
    served = _urls()
    served[f"{HF_ENDPOINT}/org/layout/resolve/{REV_A}/model.safetensors"] = body
    root = tmp_path / "models"
    with pytest.raises(ModelIntegrityError, match="does not match its pin"):
        fetch_models(root, LOCK, opener=_Server(served))
    layout = sorted(p.name for p in (root / "org--layout").iterdir())
    assert layout == ["config.json"]  # no weights, no .part file


def test_fetch_refuses_a_non_empty_root(tmp_path: Path) -> None:
    (tmp_path / "stale").write_bytes(b"")
    with pytest.raises(ModelIntegrityError, match="not empty"):
        fetch_models(tmp_path, LOCK, opener=_Server(_urls()))


def test_the_default_opener_refuses_plain_http() -> None:
    with pytest.raises(ValueError, match="non-https"):
        fetch.https_open("http://huggingface.co/x")


def test_the_default_opener_sends_a_generic_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, str], int]] = []

    def urlopen(request: object, timeout: int) -> str:
        seen.append((request.full_url, dict(request.header_items()), timeout))  # type: ignore[attr-defined]
        return "response"

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    assert fetch.https_open("https://huggingface.co/x") == "response"
    assert seen == [("https://huggingface.co/x", {"User-agent": "doctools-m8"}, 60)]


# -- build manifest ----------------------------------------------------------


def test_build_manifest_lists_every_pinned_digest(tmp_path: Path) -> None:
    requirements = tmp_path / "docling.txt"
    requirements.write_bytes(b"docling==1 --hash=sha256:00\n")
    body = build_manifest(
        base_image="python@sha256:" + "1" * 64,
        requirements_lock=requirements,
        lock=LOCK,
        packages={"docling": "1"},
    )
    assert body == {
        "v": 1,
        "base_image": "python@sha256:" + "1" * 64,
        "requirements_lock_sha256": hashlib.sha256(
            requirements.read_bytes()
        ).hexdigest(),
        "packages": {"docling": "1"},
        "models": LOCK.digests(),
    }


def test_build_manifest_defaults_to_the_installed_packages(tmp_path: Path) -> None:
    requirements = tmp_path / "docling.txt"
    requirements.write_bytes(b"")
    body = build_manifest(base_image="base", requirements_lock=requirements)
    packages = body["packages"]
    assert isinstance(packages, dict)
    assert packages["pydantic"]
    assert list(packages) == sorted(packages)
    assert body["models"] == load_lock().digests()


# -- command line ------------------------------------------------------------


def test_cli_fetch_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(docling_models, "load_lock", lambda: LOCK)
    monkeypatch.setattr(fetch, "load_lock", lambda: LOCK)
    monkeypatch.setattr(fetch, "https_open", _Server(_urls()))
    root = tmp_path / "models"
    assert fetch.main(["fetch_docling_models.py"]) == 2
    assert fetch.main(["fetch_docling_models.py", str(root)]) == 0
    assert fetch.main(["fetch_docling_models.py", str(root)]) == 1  # not empty
    assert "the models root is not empty" in capsys.readouterr().err
    assert main(["verify", str(root)]) == 0
    (root / "org--layout" / "config.json").chmod(0o644)
    (root / "org--layout" / "config.json").write_bytes(b"{}")
    assert main(["verify", str(root)]) == 1
    assert "model_integrity: org--layout/config.json" in capsys.readouterr().err


def test_cli_manifest_writes_jcs_once(tmp_path: Path) -> None:
    requirements = tmp_path / "docling.txt"
    requirements.write_bytes(b"")
    out = tmp_path / "build-manifest.json"
    argv = [
        "manifest",
        "--base-image",
        "base",
        "--requirements-lock",
        str(requirements),
        "--out",
        str(out),
    ]
    assert main(argv) == 0
    body = json.loads(out.read_bytes())
    assert out.read_bytes() == canonicalize(body)
    assert body["models"] == load_lock().digests()
    with pytest.raises(FileExistsError):
        main(argv)


def test_cli_needs_a_command() -> None:
    with pytest.raises(SystemExit):
        main([])


def test_an_entry_swapped_after_the_walk_is_refused(tmp_path: Path) -> None:
    """The walk saw a regular file; the open finds a FIFO (O_NONBLOCK: no hang)."""
    os.mkfifo(tmp_path / "config.json")
    dir_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(ModelIntegrityError, match="is not a regular file"):
            docling_models._check_file(
                "config.json", dir_fd, "org--layout/config.json", _file("c", LAYOUT)
            )
    finally:
        os.close(dir_fd)
