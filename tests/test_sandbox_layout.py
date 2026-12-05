"""§5.1's canonical layout: paths, owners and modes, and nothing at /work."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from doctools_m8.sandbox import layout
from doctools_m8.sandbox.layout import (
    TREES,
    Identity,
    LayoutError,
    provision,
    volume_path,
)
from tests.sandbox_support import BROKER_GID, BROKER_UID, ME, broker


def mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def test_provisioning_creates_exactly_the_layout(tmp_path: Path) -> None:
    config = broker("alpha")
    (tmp_path / "alpha").mkdir()
    provision(str(tmp_path), config, ME)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["alpha"]  # nothing at /work
    root = tmp_path / "alpha"
    assert mode(root) == 0o711
    assert sorted(p.name for p in root.iterdir()) == sorted(t.name for t in TREES)
    for tree in TREES:
        path = root / tree.name
        uid, gid = ME.owner(tree.owner, config)
        assert (path.lstat().st_uid, path.lstat().st_gid) == (uid, gid)
        assert mode(path) == tree.mode
    lock = root / ".admission" / "lock"
    assert stat.S_ISREG(lock.lstat().st_mode) and mode(lock) == 0o600
    assert volume_path(str(tmp_path), config) == str(root)


def test_provisioning_is_idempotent_and_repairs_modes(tmp_path: Path) -> None:
    config = broker("alpha")
    (tmp_path / "alpha").mkdir()
    provision(str(tmp_path), config, ME)
    os.chmod(tmp_path / "alpha" / ".claims", 0o777)
    os.chmod(tmp_path / "alpha", 0o755)
    provision(str(tmp_path), config, ME)
    assert mode(tmp_path / "alpha" / ".claims") == 0o711
    assert mode(tmp_path / "alpha") == 0o711


def test_owners_resolve_per_broker() -> None:
    config = broker("alpha")
    me = Identity(0, 0)
    assert me.owner("broker", config) == (BROKER_UID, BROKER_GID)
    assert me.owner("supervisor:broker", config) == (0, BROKER_GID)
    assert me.owner("supervisor", config) == (0, 0)


def test_two_brokers_derive_disjoint_trees(tmp_path: Path) -> None:
    first, second = broker("alpha"), broker("beta")
    for config in (first, second):
        (tmp_path / config.name).mkdir()
        provision(str(tmp_path), config, ME)
    for config in (first, second):
        root = Path(volume_path(str(tmp_path), config))
        assert root.parent == tmp_path
        for tree in TREES:
            assert (root / tree.name).is_dir()


@pytest.mark.parametrize(
    "problem", ["missing_root", "missing_volume", "symlink", "file"]
)
def test_a_bad_volume_refuses(tmp_path: Path, problem: str) -> None:
    work = tmp_path / "work"
    if problem != "missing_root":
        work.mkdir()
    if problem == "symlink":
        (tmp_path / "elsewhere").mkdir()
        (work / "alpha").symlink_to(tmp_path / "elsewhere")
    elif problem == "file":
        (work / "alpha").write_text("")
    with pytest.raises(LayoutError):
        provision(str(work), broker("alpha"), ME)


@pytest.mark.parametrize("tree", [".claims", "inbox"])
def test_a_planted_symlink_tree_refuses(tmp_path: Path, tree: str) -> None:
    (tmp_path / "alpha").mkdir()
    (tmp_path / "target").mkdir()
    (tmp_path / "alpha" / tree).symlink_to(tmp_path / "target")
    with pytest.raises(LayoutError, match="not_directory"):
        provision(str(tmp_path), broker("alpha"), ME)


def test_a_planted_symlink_lock_refuses(tmp_path: Path) -> None:
    (tmp_path / "alpha" / ".admission").mkdir(parents=True)
    (tmp_path / "alpha" / ".admission" / "lock").symlink_to(tmp_path / "victim")
    with pytest.raises(LayoutError, match="not a directory"):
        provision(str(tmp_path), broker("alpha"), ME)
    assert not (tmp_path / "victim").exists()


def test_other_os_errors_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "alpha").mkdir()

    def denied(*args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(layout.os, "fchmod", denied)
    with pytest.raises(LayoutError, match="Permission denied"):
        provision(str(tmp_path), broker("alpha"), ME)
