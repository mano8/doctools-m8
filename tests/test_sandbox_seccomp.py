"""The per-child seccomp filter: pinned programs, regenerated through libseccomp."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import platform
import threading
from typing import Any

import pytest

from doctools_m8.sandbox import seccomp
from doctools_m8.sandbox.seccomp import (
    ARCHITECTURES,
    DENIED,
    GENERATED_WITH,
    PROGRAM_SHA256,
    Installer,
    SeccompError,
    install,
    load_program,
    native_architecture,
)
from tests import seccomp_build
from tests.seccomp_build import build_filter, describe, export_bpf, libseccomp_version

NR = {
    "x86_64": {
        "shmget": 29,
        "clone": 56,
        "setsid": 112,
        "unshare": 272,
        "mq_open": 240,
        "clone3": 435,
        "ptrace": 101,
        "io_uring_setup": 425,
    },
    "aarch64": {
        "shmget": 194,
        "clone": 220,
        "setsid": 157,
        "unshare": 97,
        "mq_open": 180,
        "clone3": 435,
        "ptrace": 117,
        "io_uring_setup": 425,
    },
}
CLONE_NEWUSER = 0x10000000
CLONE_NEWNS = 0x00020000
SIGCHLD = 17


def test_the_denied_set_names_every_d25_interface() -> None:
    required = {
        "setsid",
        "setpgid",
        "setns",
        "unshare",
        "ptrace",
        "process_vm_readv",
        "process_vm_writev",
        "mount",
        "pivot_root",
        "keyctl",
        "bpf",
        "perf_event_open",
        "userfaultfd",
        "io_uring_setup",
        "io_uring_enter",
        "io_uring_register",
        "kcmp",
        "shmget",
        "shmat",
        "shmdt",
        "shmctl",
        "msgget",
        "msgsnd",
        "msgrcv",
        "msgctl",
        "semget",
        "semop",
        "semtimedop",
        "semctl",
        "ipc",
        "mq_open",
        "mq_unlink",
        "mq_timedsend",
        "mq_timedreceive",
        "mq_notify",
        "mq_getsetattr",
    }
    assert required <= set(DENIED)
    assert list(DENIED) == sorted(DENIED)
    assert "clone" not in DENIED and "clone3" not in DENIED


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_each_architecture_exports_a_whole_program(architecture: str) -> None:
    program = export_bpf(architecture)
    assert program and len(program) % 8 == 0
    assert export_bpf(architecture) == program  # deterministic


def test_the_pseudo_code_shows_the_rules() -> None:
    text = describe("x86_64")
    assert 'syscall "clone3"' in text and "ERRNO(38)" in text
    assert "0x10000000" in text  # CLONE_NEWUSER under the masked clone rule


def test_the_pinned_programs_are_libseccomp_s_export() -> None:
    if libseccomp_version() != GENERATED_WITH:
        message = (
            f"programs are for libseccomp {GENERATED_WITH}, not {libseccomp_version()}"
        )
        if os.environ.get("DOCTOOLS_REQUIRE_GOLDENS") == "1":  # the test image
            pytest.fail(message)
        pytest.skip(message)
    for architecture in ARCHITECTURES:
        assert export_bpf(architecture) == load_program(architecture), architecture


def test_each_program_loads_against_its_pin() -> None:
    assert set(PROGRAM_SHA256) == set(ARCHITECTURES)
    for architecture in ARCHITECTURES:
        program = load_program(architecture)
        assert hashlib.sha256(program).hexdigest() == PROGRAM_SHA256[architecture]
        assert program and len(program) % 8 == 0
    assert load_program() == load_program(native_architecture())


def test_a_program_that_differs_from_its_pin_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(seccomp.PROGRAM_SHA256, "x86_64", "0" * 64)
    with pytest.raises(SeccompError, match="differs from its pin"):
        load_program("x86_64")


def test_native_architecture_names(monkeypatch: pytest.MonkeyPatch) -> None:
    for machine, name in (
        ("amd64", "x86_64"),
        ("arm64", "aarch64"),
        ("x86_64", "x86_64"),
    ):
        monkeypatch.setattr(platform, "machine", lambda m=machine: m)
        assert native_architecture() == name


def test_an_unsupported_architecture_refuses() -> None:
    with pytest.raises(SeccompError, match="unsupported"):
        load_program("riscv64")
    with pytest.raises(SeccompError, match="unsupported"):
        build_filter("riscv64")


def test_a_missing_binding_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Any:
        raise OSError("libseccomp.so.2: cannot open shared object file")

    monkeypatch.setattr(seccomp_build.importlib, "import_module", missing)
    with pytest.raises(SeccompError, match="unavailable"):
        export_bpf("x86_64")


def test_a_missing_library_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Any:
        raise OSError("not found")

    monkeypatch.setattr(seccomp_build.ctypes, "CDLL", missing)
    with pytest.raises(SeccompError, match="unavailable"):
        libseccomp_version()


def test_the_version_is_dotted() -> None:
    assert libseccomp_version().count(".") == 2


def test_an_empty_export_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        seccomp_build, "_export", lambda architecture, method: b"\0" * 7
    )
    with pytest.raises(SeccompError, match="whole"):
        export_bpf()


def test_the_installer_refuses_a_partial_program() -> None:
    with pytest.raises(SeccompError):
        Installer(b"\0" * 12)


class _FakeLibc:
    def __init__(self, failing: int) -> None:
        self.failing = failing

    def prctl(self, option: int, *args: object) -> int:
        return -1 if option == self.failing else 0


@pytest.mark.parametrize("failing", [38, 22])
def test_installer_failures_raise(failing: int) -> None:
    installer = install(load_program())
    installer._libc = _FakeLibc(failing)  # type: ignore[assignment]
    with pytest.raises(OSError):
        installer()


def _in_filtered_child(probe: str) -> int:
    """Run ``probe`` in a forked child under the pinned program; return its exit code."""
    installer = install(load_program())
    numbers = NR[native_architecture()]
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the forked child reports by exit code
        code = 99
        try:
            installer()
            libc = ctypes.CDLL(None, use_errno=True)

            def call(name: str, *args: int) -> int:
                result = libc.syscall(numbers[name], *args)
                return 0 if result != -1 else ctypes.get_errno()

            if probe == "fork":
                child = os.fork()
                if child == 0:
                    os._exit(7)
                code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
            elif probe == "thread":
                thread = threading.Thread(target=lambda: None)
                thread.start()
                thread.join()
                code = 7
            elif probe == "clone_newuser":
                code = call("clone", CLONE_NEWUSER | SIGCHLD, 0, 0, 0, 0)
            elif probe == "clone_newns":
                code = call("clone", CLONE_NEWNS | SIGCHLD, 0, 0, 0, 0)
            elif probe == "shmget":
                code = call("shmget", 0, 4096, 0o1600)
            elif probe == "unshare":
                code = call("unshare", CLONE_NEWUSER)
            else:
                code = call(probe)
        finally:
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


@pytest.mark.parametrize(
    ("probe", "expected"),
    [
        ("clone3", errno.ENOSYS),
        ("clone_newuser", errno.EPERM),
        ("clone_newns", errno.EPERM),
        ("shmget", errno.EPERM),
        ("unshare", errno.EPERM),
        ("setsid", errno.EPERM),
        ("mq_open", errno.EPERM),
        ("ptrace", errno.EPERM),
        ("io_uring_setup", errno.EPERM),
        ("fork", 7),
        ("thread", 7),
    ],
)
def test_the_loaded_filter_denies_exactly(probe: str, expected: int) -> None:
    assert _in_filtered_child(probe) == expected
