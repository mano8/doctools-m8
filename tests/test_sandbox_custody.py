"""Custody: private tree, input copies, chown transitions, validation, outbox."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

from doctools_m8.sandbox import custody
from doctools_m8.sandbox.custody import (
    CustodyError,
    FileDigest,
    PrivateTree,
    copy_inputs,
    create_tree,
    discard_tree,
    hand_over,
    publish,
    take_back,
    validate_outputs,
)
from doctools_m8.sandbox.fsutil import O_DIR, StorageError
from tests.sandbox_support import ME

ALLOWED = frozenset({"result.json", "document.v1.json.gz"})
UID = os.getuid()


def mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.fixture
def exec_fd(tmp_path: Path) -> Iterator[int]:
    (tmp_path / ".exec").mkdir()
    fd = os.open(tmp_path / ".exec", O_DIR)
    yield fd
    os.close(fd)


@pytest.fixture
def tree(exec_fd: int) -> Iterator[PrivateTree]:
    created = create_tree(exec_fd, "inv", ME)
    yield created
    created.close()


def test_the_tree_is_supervisor_owned_with_c19_modes(
    tmp_path: Path, tree: PrivateTree
) -> None:
    root = tmp_path / ".exec" / "inv"
    assert (mode(root), mode(root / "in"), mode(root / "out")) == (0o700, 0o755, 0o700)
    assert root.stat().st_uid == ME.supervisor_uid


def test_an_existing_tree_is_containment_failed(
    exec_fd: int, tree: PrivateTree
) -> None:
    with pytest.raises(CustodyError) as caught:
        create_tree(exec_fd, "inv", ME)
    assert caught.value.status == "containment_failed"


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_a_full_volume_while_creating_is_storage_exhausted(
    tmp_path: Path, exec_fd: int, monkeypatch: pytest.MonkeyPatch, fail_at: int
) -> None:
    real = os.mkdir
    calls = []

    def mkdir(name: str, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        calls.append(name)
        if len(calls) == fail_at:
            raise OSError(errno.ENOSPC, "full")
        real(name, mode, dir_fd=dir_fd)

    monkeypatch.setattr(custody.os, "mkdir", mkdir)
    with pytest.raises(CustodyError) as caught:
        create_tree(exec_fd, "inv", ME)
    assert caught.value.status == "storage_exhausted"


def test_other_mkdir_errors_propagate(
    exec_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(*args: object, **kwargs: object) -> None:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(custody.os, "mkdir", denied)
    with pytest.raises(PermissionError):
        create_tree(exec_fd, "inv", ME)


@pytest.fixture
def entry_fd(tmp_path: Path) -> Iterator[int]:
    entry = tmp_path / "entry"
    entry.mkdir()
    (entry / "in.txt").write_bytes(b"hello")
    fd = os.open(entry, O_DIR)
    yield fd
    os.close(fd)


def test_inputs_are_copied_once_and_hashed(
    tmp_path: Path, entry_fd: int, tree: PrivateTree
) -> None:
    (digest,) = copy_inputs(entry_fd, tree, ["in.txt"], 100, ME)
    assert digest == FileDigest(
        name="in.txt", size_bytes=5, sha256=hashlib.sha256(b"hello").hexdigest()
    )
    copy = tmp_path / ".exec" / "inv" / "in" / "in.txt"
    assert copy.read_bytes() == b"hello" and mode(copy) == 0o444
    (tmp_path / "entry" / "in.txt").write_bytes(
        b"changed"
    )  # the inbox never matters again
    assert copy.read_bytes() == b"hello"


@pytest.mark.parametrize("problem", ["missing", "symlink", "fifo", "too_large"])
def test_bad_inputs_are_input_invalid(
    tmp_path: Path, entry_fd: int, tree: PrivateTree, problem: str
) -> None:
    entry = tmp_path / "entry"
    name = "in.pdf"
    if problem == "symlink":
        (entry / name).symlink_to(entry / "in.txt")
    elif problem == "fifo":
        os.mkfifo(entry / name)
    elif problem == "too_large":
        name = "in.txt"
    with pytest.raises(CustodyError) as caught:
        copy_inputs(entry_fd, tree, [name], 3, ME)
    assert caught.value.status == "input_invalid"


def test_a_storage_failure_while_copying(
    entry_fd: int, tree: PrivateTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*args: object, **kwargs: object) -> None:
        raise StorageError(errno.ENOSPC, "full")

    monkeypatch.setattr(custody, "copy_capped", full)
    with pytest.raises(CustodyError) as caught:
        copy_inputs(entry_fd, tree, ["in.txt"], 100, ME)
    assert caught.value.status == "storage_exhausted"


def test_another_copy_error_is_input_invalid(
    entry_fd: int, tree: PrivateTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    def odd(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EINVAL, "odd")

    monkeypatch.setattr(custody, "copy_capped", odd)
    with pytest.raises(CustodyError) as caught:
        copy_inputs(entry_fd, tree, ["in.txt"], 100, ME)
    assert caught.value.status == "input_invalid"


def test_a_failed_directory_sync_is_storage_exhausted(
    entry_fd: int, tree: PrivateTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.fsync

    def fsync(fd: int) -> None:
        if fd == tree.in_fd:
            raise OSError(errno.EIO, "io")
        real(fd)

    monkeypatch.setattr(custody.os, "fsync", fsync)
    with pytest.raises(CustodyError) as caught:
        copy_inputs(entry_fd, tree, ["in.txt"], 100, ME)
    assert caught.value.status == "storage_exhausted"


def test_hand_over_and_take_back(tmp_path: Path, tree: PrivateTree) -> None:
    root = tmp_path / ".exec" / "inv"
    hand_over(tree, UID, os.getgid())
    assert (mode(root), mode(root / "out")) == (0o710, 0o700)
    assert (root.stat().st_uid, (root / "out").stat().st_uid) == (
        ME.supervisor_uid,
        UID,
    )
    take_back(tree, ME)
    assert (mode(root), mode(root / "out")) == (0o700, 0o700)


def out(tmp_path: Path) -> Path:
    return tmp_path / ".exec" / "inv" / "out"


def validate(tree: PrivateTree, **caps: int) -> custody.Validation:
    return validate_outputs(
        tree,
        UID,
        ALLOWED,
        max_output_files=caps.get("files", 4),
        max_output_bytes=caps.get("bytes", 1000),
        me=ME,
    )


def test_valid_outputs_are_hashed(tmp_path: Path, tree: PrivateTree) -> None:
    (out(tmp_path) / "result.json").write_bytes(b"{}")
    (out(tmp_path) / "document.v1.json.gz").write_bytes(b"gz")
    result = validate(tree)
    assert result.problems == ()
    assert [o.name for o in result.outputs] == ["document.v1.json.gz", "result.json"]
    assert result.outputs[1].sha256 == hashlib.sha256(b"{}").hexdigest()


@pytest.mark.parametrize(
    "plant", ["unlisted", "symlink", "hardlink", "fifo", "subdir", "count", "bytes"]
)
def test_hostile_outputs_fail_the_set_and_are_deleted(
    tmp_path: Path, tree: PrivateTree, plant: str
) -> None:
    directory = out(tmp_path)
    (directory / "result.json").write_bytes(b"{}")
    caps = {}
    if plant == "unlisted":
        (directory / "extra.bin").write_bytes(b"x")
    elif plant == "symlink":
        (directory / "document.v1.json.gz").symlink_to("/etc/passwd")
    elif plant == "hardlink":
        os.link(directory / "result.json", tmp_path / "outside")
    elif plant == "fifo":
        os.mkfifo(directory / "document.v1.json.gz")
    elif plant == "subdir":
        (directory / "document.v1.json.gz").mkdir()
        (directory / "document.v1.json.gz" / "inner").write_bytes(b"x")
    elif plant == "count":
        (directory / "document.v1.json.gz").write_bytes(b"x")
        caps["files"] = 1
    else:
        (directory / "document.v1.json.gz").write_bytes(b"x" * 999)
        caps["bytes"] = 1000
    result = validate(tree, **caps)
    assert result.outputs == () and result.problems
    assert os.listdir(directory) == []


def test_another_owner_is_refused(tmp_path: Path, tree: PrivateTree) -> None:
    (out(tmp_path) / "result.json").write_bytes(b"{}")
    result = validate_outputs(
        tree, UID + 1, ALLOWED, max_output_files=4, max_output_bytes=100, me=ME
    )
    assert "owned by" in result.problems[0]


def test_a_file_swapped_during_hashing_is_refused(
    tmp_path: Path, tree: PrivateTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    (out(tmp_path) / "result.json").write_bytes(b"{}")
    real_fstat = os.fstat

    def fstat(fd: int) -> os.stat_result:
        info = real_fstat(fd)
        values = list(info)
        values[1] += 1  # st_ino
        return os.stat_result(values)

    monkeypatch.setattr(custody.os, "fstat", fstat)
    assert "changed during validation" in validate(tree).problems[0]


@pytest.mark.parametrize("delta", [1, -1])
def test_a_file_resized_during_hashing_is_refused(
    tmp_path: Path, tree: PrivateTree, monkeypatch: pytest.MonkeyPatch, delta: int
) -> None:
    (out(tmp_path) / "result.json").write_bytes(b"{}")
    real_stat = os.stat

    def lying_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        info = real_stat(path, *args, **kwargs)  # type: ignore[arg-type]
        values = list(info)
        values[6] += delta  # st_size
        return os.stat_result(values)

    monkeypatch.setattr(custody.os, "stat", lying_stat)
    assert validate(tree).problems


@pytest.fixture
def outbox_fd(tmp_path: Path) -> Iterator[int]:
    (tmp_path / ".out").mkdir()
    fd = os.open(tmp_path / ".out", O_DIR)
    yield fd
    os.close(fd)


def valid_outputs(tmp_path: Path, tree: PrivateTree) -> tuple[FileDigest, ...]:
    (out(tmp_path) / "result.json").write_bytes(b'{"ok":1}')
    return validate(tree).outputs


def test_publication_is_root_owned_and_read_only(
    tmp_path: Path, tree: PrivateTree, outbox_fd: int
) -> None:
    outputs = valid_outputs(tmp_path, tree)
    publish(outbox_fd, tree, outputs, os.getgid(), ME)
    entry = tmp_path / ".out" / "inv"
    assert mode(entry) == 0o550 and mode(entry / "result.json") == 0o440
    assert (entry / "result.json").read_bytes() == b'{"ok":1}'


def test_a_pre_existing_entry_is_containment_failed(
    tmp_path: Path, tree: PrivateTree, outbox_fd: int
) -> None:
    (tmp_path / ".out" / "inv").mkdir()
    with pytest.raises(CustodyError) as caught:
        publish(outbox_fd, tree, valid_outputs(tmp_path, tree), os.getgid(), ME)
    assert caught.value.status == "containment_failed"


def test_a_changed_private_output_is_never_published(
    tmp_path: Path, tree: PrivateTree, outbox_fd: int
) -> None:
    outputs = valid_outputs(tmp_path, tree)
    (out(tmp_path) / "result.json").write_bytes(b'{"no":1}')
    with pytest.raises(CustodyError) as caught:
        publish(outbox_fd, tree, outputs, os.getgid(), ME)
    assert caught.value.status == "containment_failed"
    assert not (tmp_path / ".out" / "inv").exists()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (StorageError(errno.ENOSPC, "full"), "storage_exhausted"),
        (OSError(errno.EDQUOT, "quota"), "storage_exhausted"),
        (OSError(errno.EBADF, "bad"), "containment_failed"),
    ],
)
def test_a_failed_publication_removes_the_partial_entry(
    tmp_path: Path,
    tree: PrivateTree,
    outbox_fd: int,
    monkeypatch: pytest.MonkeyPatch,
    error: OSError,
    status: str,
) -> None:
    outputs = valid_outputs(tmp_path, tree)

    def failing(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(custody, "copy_capped", failing)
    with pytest.raises(CustodyError) as caught:
        publish(outbox_fd, tree, outputs, os.getgid(), ME)
    assert caught.value.status == status
    assert not (tmp_path / ".out" / "inv").exists()


def test_an_unexpected_error_still_cleans_up(
    tmp_path: Path, tree: PrivateTree, outbox_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    outputs = valid_outputs(tmp_path, tree)

    def boom(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(custody, "copy_capped", boom)
    with pytest.raises(KeyboardInterrupt):
        publish(outbox_fd, tree, outputs, os.getgid(), ME)
    assert not (tmp_path / ".out" / "inv").exists()


def test_discard_removes_an_attempt_owned_tree(tmp_path: Path, exec_fd: int) -> None:
    created = create_tree(exec_fd, "inv", ME)
    hand_over(created, UID, os.getgid())
    (tmp_path / ".exec" / "inv" / "out" / "x").write_bytes(b"x")
    created.close()
    assert discard_tree(exec_fd, "inv", ME)
    assert not discard_tree(exec_fd, "inv", ME)
    assert os.listdir(tmp_path / ".exec") == []
