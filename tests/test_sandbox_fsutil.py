"""Descriptor-relative primitives: no symlink is followed, no FIFO blocks."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

from doctools_m8.sandbox import fsutil
from doctools_m8.sandbox.fsutil import (
    FsError,
    StorageError,
    check_name,
    copy_capped,
    list_dir,
    open_dir,
    open_regular,
    publish_record,
    read_capped,
    remove_entry,
    replace_record,
    write_new,
)
from tests.sandbox_support import ME

OWNER = (ME.supervisor_uid, ME.supervisor_gid, 0o444)


@pytest.fixture
def dir_fd(tmp_path: Path) -> Iterator[int]:
    fd = os.open(tmp_path, fsutil.O_DIR)
    yield fd
    os.close(fd)


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\x00"])
def test_bad_names(name: str) -> None:
    with pytest.raises(FsError) as caught:
        check_name(name)
    assert caught.value.code == "bad_name"


def test_open_dir_refuses_symlinks_files_and_missing(
    tmp_path: Path, dir_fd: int
) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    (tmp_path / "file").write_text("x")
    os.close(open_dir(dir_fd, "real"))
    for name, code in (
        ("link", "not_directory"),
        ("file", "not_directory"),
        ("nope", "missing"),
    ):
        with pytest.raises(FsError) as caught:
            open_dir(dir_fd, name)
        assert caught.value.code == code
    assert sorted(list_dir(dir_fd)) == ["file", "link", "real"]


def test_listing_leaks_no_descriptor_and_can_repeat(
    tmp_path: Path, dir_fd: int
) -> None:
    # The supervisor lists its inbox every turn and out/ every watch interval.
    for name in ("a", "b"):
        (tmp_path / name).touch()
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(200):
        assert sorted(list_dir(dir_fd)) == ["a", "b"]
    assert len(os.listdir("/proc/self/fd")) == before


def test_open_dir_reraises_other_errors(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(*args: object, **kwargs: object) -> int:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(fsutil.os, "open", denied)
    with pytest.raises(PermissionError):
        open_dir(dir_fd, "x")


def test_open_regular_refuses_fifos_symlinks_and_directories(
    tmp_path: Path, dir_fd: int
) -> None:
    os.mkfifo(tmp_path / "fifo")  # O_NONBLOCK: opening never blocks
    (tmp_path / "dir").mkdir()
    (tmp_path / "target").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "target")
    for name, code in (
        ("fifo", "not_regular"),
        ("dir", "not_regular"),
        ("link", "not_regular"),
        ("missing", "missing"),
    ):
        with pytest.raises(FsError) as caught:
            open_regular(dir_fd, name)
        assert caught.value.code == code


def test_open_regular_reraises_other_errors(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(*args: object, **kwargs: object) -> int:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(fsutil.os, "open", denied)
    with pytest.raises(PermissionError):
        open_regular(dir_fd, "x")


def test_read_capped(
    tmp_path: Path, dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "f").write_bytes(b"12345")
    assert read_capped(dir_fd, "f", 5) == b"12345"
    with pytest.raises(FsError, match="too_large"):
        read_capped(dir_fd, "f", 4)
    real_read = os.read

    def growing(fd: int, n: int) -> bytes:
        with open(tmp_path / "f", "ab") as fh:
            fh.write(b"6")
        return real_read(fd, n)

    monkeypatch.setattr(fsutil.os, "read", growing)
    with pytest.raises(FsError, match="grew past"):
        read_capped(dir_fd, "f", 6)


def test_copy_capped_hashes_the_copy(tmp_path: Path, dir_fd: int) -> None:
    data = b"input bytes" * 1000
    (tmp_path / "src").write_bytes(data)
    (tmp_path / "out").mkdir()
    out_fd = open_dir(dir_fd, "out")
    try:
        size, digest = copy_capped(dir_fd, "src", out_fd, "copy", len(data), OWNER)
        assert (size, digest) == (len(data), hashlib.sha256(data).hexdigest())
        copy = tmp_path / "out" / "copy"
        assert copy.read_bytes() == data and stat.S_IMODE(copy.stat().st_mode) == 0o444
        with pytest.raises(FsError, match="exists"):
            copy_capped(dir_fd, "src", out_fd, "copy", len(data), OWNER)
        with pytest.raises(FsError, match="too_large"):
            copy_capped(dir_fd, "src", out_fd, "copy2", len(data) - 1, OWNER)
    finally:
        os.close(out_fd)


def test_copy_capped_stops_at_the_cap_when_the_source_grows(
    tmp_path: Path, dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "src").write_bytes(b"abc")
    real_read = os.read

    def growing(fd: int, n: int) -> bytes:
        with open(tmp_path / "src", "ab") as fh:
            fh.write(b"more")
        return real_read(fd, n)

    monkeypatch.setattr(fsutil.os, "read", growing)
    with pytest.raises(FsError, match="grew past"):
        copy_capped(dir_fd, "src", dir_fd, "dst", 5, OWNER)


def failing(code: int):  # type: ignore[no-untyped-def]
    def raise_(*args: object, **kwargs: object) -> None:
        raise OSError(code, os.strerror(code))

    return raise_


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT, errno.EIO])
def test_storage_errors_are_typed(
    tmp_path: Path, dir_fd: int, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    (tmp_path / "src").write_bytes(b"abc")
    monkeypatch.setattr(fsutil.os, "write", failing(code))
    with pytest.raises(StorageError):
        write_new(dir_fd, "a", b"x", 0o600)
    with pytest.raises(StorageError):
        copy_capped(dir_fd, "src", dir_fd, "b", 10, OWNER)
    with pytest.raises(StorageError):
        replace_record(dir_fd, "c", b"x", ME.supervisor_uid, ME.supervisor_gid, 0o440)
    with pytest.raises(StorageError):
        publish_record(dir_fd, "d", b"x", ME.supervisor_uid, ME.supervisor_gid, 0o440)
    assert sorted(list_dir(dir_fd)) == ["a", "b", "src"]  # no temporary left behind


def test_create_failures_are_typed(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open

    def full(name: str, flags: int, *args: object, **kwargs: object) -> int:
        if flags & os.O_CREAT or flags & os.O_TMPFILE == os.O_TMPFILE:
            raise OSError(errno.ENOSPC, "full")
        return real_open(name, flags, *args, **kwargs)  # type: ignore[arg-type]

    (Path(f"/proc/self/fd/{dir_fd}") / "src").write_bytes(b"x")
    monkeypatch.setattr(fsutil.os, "open", full)
    for call in (
        lambda: write_new(dir_fd, "a", b"x", 0o600),
        lambda: copy_capped(dir_fd, "src", dir_fd, "b", 10, OWNER),
        lambda: replace_record(dir_fd, "c", b"x", 0, 0, 0o440),
        lambda: publish_record(dir_fd, "d", b"x", 0, 0, 0o440),
    ):
        with pytest.raises(StorageError):
            call()


def test_write_new_is_exclusive(tmp_path: Path, dir_fd: int) -> None:
    write_new(dir_fd, "a", b"one", 0o600)
    with pytest.raises(FsError, match="exists"):
        write_new(dir_fd, "a", b"two", 0o600)
    assert (tmp_path / "a").read_bytes() == b"one"


@pytest.mark.parametrize("tmpfile", [True, False])
def test_publish_record_never_replaces(
    tmp_path: Path, dir_fd: int, monkeypatch: pytest.MonkeyPatch, tmpfile: bool
) -> None:
    if not tmpfile:
        real_open = os.open

        def no_tmpfile(name: str, flags: int, *args: object, **kwargs: object) -> int:
            if flags & os.O_TMPFILE == os.O_TMPFILE:
                raise OSError(errno.EOPNOTSUPP, "no O_TMPFILE")
            return real_open(name, flags, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(fsutil.os, "open", no_tmpfile)
    publish_record(
        dir_fd, "claim", b"complete", ME.supervisor_uid, ME.supervisor_gid, 0o440
    )
    with pytest.raises(FileExistsError):
        publish_record(
            dir_fd, "claim", b"other", ME.supervisor_uid, ME.supervisor_gid, 0o440
        )
    record = tmp_path / "claim"
    assert record.read_bytes() == b"complete"
    assert stat.S_IMODE(record.stat().st_mode) == 0o440 and record.stat().st_nlink == 1
    assert list_dir(dir_fd) == ["claim"]


def test_publish_link_failures_are_storage_errors(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fsutil.os, "link", failing(errno.EIO))
    with pytest.raises(StorageError):
        publish_record(
            dir_fd, "claim", b"x", ME.supervisor_uid, ME.supervisor_gid, 0o440
        )
    monkeypatch.setattr(fsutil.os, "fsync", failing(errno.EIO))
    with pytest.raises(StorageError):
        fsutil._sync_dir(dir_fd)


def test_publish_reraises_unexpected_tmpfile_errors(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fsutil.os, "open", failing(errno.EACCES))
    with pytest.raises(PermissionError):
        publish_record(dir_fd, "claim", b"x", 0, 0, 0o440)


def test_publish_by_temp_link_failures(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open

    def no_tmpfile(name: str, flags: int, *args: object, **kwargs: object) -> int:
        if flags & os.O_TMPFILE == os.O_TMPFILE:
            raise OSError(errno.EISDIR, "old kernel")
        return real_open(name, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fsutil.os, "open", no_tmpfile)
    monkeypatch.setattr(fsutil.os, "link", failing(errno.ENOSPC))
    with pytest.raises(StorageError):
        publish_record(
            dir_fd, "claim", b"x", ME.supervisor_uid, ME.supervisor_gid, 0o440
        )
    assert list_dir(dir_fd) == []


def test_replace_record_replaces_atomically(tmp_path: Path, dir_fd: int) -> None:
    for body in (b"first", b"second"):
        replace_record(
            dir_fd, "state.json", body, ME.supervisor_uid, ME.supervisor_gid, 0o440
        )
    assert (tmp_path / "state.json").read_bytes() == b"second"
    assert list_dir(dir_fd) == ["state.json"]


def test_replace_record_rename_failure_cleans_up(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fsutil.os, "rename", failing(errno.EIO))
    with pytest.raises(StorageError):
        replace_record(dir_fd, "s", b"x", ME.supervisor_uid, ME.supervisor_gid, 0o440)
    assert list_dir(dir_fd) == []


def test_remove_entry_never_follows_symlinks(tmp_path: Path, dir_fd: int) -> None:
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep").write_text("keep")
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "file").write_text("x")
    (tree / "link").symlink_to(victim)
    os.mkfifo(tree / "fifo")
    os.chmod(tree / "sub", 0o500)
    os.chmod(tree, 0o500)
    assert remove_entry(dir_fd, "tree", ME.supervisor_uid, ME.supervisor_gid) is True
    assert not tree.exists()
    assert (victim / "keep").read_text() == "keep"
    assert remove_entry(dir_fd, "tree", ME.supervisor_uid, ME.supervisor_gid) is False
    (tmp_path / "plain").write_text("x")
    assert remove_entry(dir_fd, "plain", ME.supervisor_uid, ME.supervisor_gid) is True


def test_fsync_failure_is_a_storage_error(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fsutil.os, "fsync", failing(errno.EIO))
    with pytest.raises(StorageError):
        replace_record(dir_fd, "s", b"x", ME.supervisor_uid, ME.supervisor_gid, 0o440)
    assert list_dir(dir_fd) == []


def test_fallback_create_failure_is_a_storage_error(
    dir_fd: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_space(name: str, flags: int, *args: object, **kwargs: object) -> int:
        if flags & os.O_TMPFILE == os.O_TMPFILE:
            raise OSError(errno.EOPNOTSUPP, "no O_TMPFILE")
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(fsutil.os, "open", no_space)
    with pytest.raises(StorageError):
        publish_record(dir_fd, "claim", b"x", 0, 0, 0o440)


def test_unlink_quietly_ignores_a_missing_name(dir_fd: int) -> None:
    fsutil._unlink_quietly(dir_fd, "absent")
