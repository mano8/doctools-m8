"""
The per-child seccomp filter (media D-25), generated through libseccomp.

The filter is built with ``pyseccomp`` (a ctypes binding to the image's
``libseccomp``), never hand-assembled. The supervisor exports it once at
start as classic BPF and loads those bytes in each child after
``PR_SET_NO_NEW_PRIVS`` and before ``exec``, so every byte that runs is the
exported filter that the per-architecture goldens pin.

Default action: allow. Denied:

* ``clone3`` entirely with ``ENOSYS``: its flags live behind a pointer that
  BPF cannot inspect, and glibc then falls back to ``clone``;
* ``clone`` whenever its flags (argument 0 on ``x86_64`` and ``aarch64``)
  carry any ``CLONE_NEW*`` bit, with ``EPERM`` (one masked rule per bit;
  ``CLONE_NEWTIME`` is ``0x80``, part of ``CSIGNAL`` for ``clone``, and is
  refused through ``unshare`` and ``clone3`` instead);
* with ``EPERM``: session and namespace changes, tracing and cross-process
  memory access, the mount family, the kernel keyring, ``bpf``,
  ``perf_event_open``, ``userfaultfd``, ``io_uring``, ``kcmp`` and every
  persistent-IPC interface (System V shared memory, message queues and
  semaphores, the ``ipc`` multiplexer, POSIX message queues), so no kernel
  object outlives an invocation.

libseccomp adds the architecture check itself: a syscall made through
another ABI (``int 0x80`` on ``x86_64``, ``x32``) never reaches the rules.
"""

from __future__ import annotations

import ctypes
import errno
import importlib
import os
import platform
from types import ModuleType
from typing import Any, Final

__all__ = [
    "ARCHITECTURES",
    "CLONE_NAMESPACE_BITS",
    "DENIED",
    "SeccompError",
    "build_filter",
    "export_bpf",
    "install",
    "libseccomp_version",
]

CLONE_NAMESPACE_BITS: Final = (
    0x00020000,  # CLONE_NEWNS
    0x02000000,  # CLONE_NEWCGROUP
    0x04000000,  # CLONE_NEWUTS
    0x08000000,  # CLONE_NEWIPC
    0x10000000,  # CLONE_NEWUSER
    0x20000000,  # CLONE_NEWPID
    0x40000000,  # CLONE_NEWNET
)

DENIED: Final = tuple(
    sorted(
        {
            # Sessions and namespaces.
            "setsid",
            "setpgid",
            "setns",
            "unshare",
            # Tracing and cross-process memory.
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
            "kcmp",
            # The mount family, old and new API.
            "mount",
            "umount2",
            "pivot_root",
            "fsopen",
            "fsconfig",
            "fsmount",
            "fspick",
            "move_mount",
            "open_tree",
            "mount_setattr",
            # Kernel keyring.
            "keyctl",
            "add_key",
            "request_key",
            # Kernel attack surface.
            "bpf",
            "perf_event_open",
            "userfaultfd",
            "io_uring_setup",
            "io_uring_enter",
            "io_uring_register",
            # Persistent IPC (EXT-01).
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
    )
)
"""Every syscall the filter refuses with ``EPERM``, in a stable order."""

ARCHITECTURES: Final = ("x86_64", "aarch64")
"""The architectures the deployment supports, each with a committed golden."""

_PR_SET_NO_NEW_PRIVS: Final = 38
_PR_SET_SECCOMP: Final = 22
_SECCOMP_MODE_FILTER: Final = 2
_SOCK_FILTER_BYTES: Final = 8


class SeccompError(RuntimeError):
    """The filter could not be built or installed; the supervisor refuses."""


def _module() -> ModuleType:
    try:
        module: ModuleType = importlib.import_module("pyseccomp")
    except (ImportError, OSError) as exc:
        raise SeccompError(f"libseccomp is unavailable: {exc}") from None
    return module


def _arch(name: str) -> int:
    seccomp = _module()
    try:
        return int(
            {"x86_64": seccomp.Arch.X86_64, "aarch64": seccomp.Arch.AARCH64}[name]
        )
    except KeyError:
        raise SeccompError(f"unsupported architecture {name!r}") from None


def native_architecture() -> str:
    """The running machine's architecture, as :data:`ARCHITECTURES` names it."""
    machine = platform.machine()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)


def build_filter(architecture: str | None = None) -> Any:
    """Build the filter for ``architecture`` (default: the running one)."""
    seccomp = _module()
    target = _arch(architecture or native_architecture())
    syscall_filter = seccomp.SyscallFilter(seccomp.ALLOW)
    if target != int(seccomp.system_arch()):
        syscall_filter.add_arch(target)
        syscall_filter.remove_arch(seccomp.Arch.NATIVE)
    syscall_filter.add_rule(seccomp.ERRNO(errno.ENOSYS), "clone3")
    for bit in CLONE_NAMESPACE_BITS:
        syscall_filter.add_rule(
            seccomp.ERRNO(errno.EPERM),
            "clone",
            seccomp.Arg(0, seccomp.MASKED_EQ, bit, bit),
        )
    for name in DENIED:
        syscall_filter.add_rule(seccomp.ERRNO(errno.EPERM), name)
    return syscall_filter


def _export(architecture: str | None, method: str) -> bytes:
    syscall_filter = build_filter(architecture)
    fd = os.memfd_create("doctools-seccomp", os.MFD_CLOEXEC)
    with os.fdopen(fd, "w+b", buffering=0) as handle:
        getattr(syscall_filter, method)(handle)
        handle.seek(0)
        return handle.read()


def export_bpf(architecture: str | None = None) -> bytes:
    """The filter for ``architecture`` as classic BPF, the bytes that are loaded."""
    program = _export(architecture, "export_bpf")
    if not program or len(program) % _SOCK_FILTER_BYTES:
        raise SeccompError("libseccomp exported no whole BPF program")
    return program


def libseccomp_version() -> str:
    """``major.minor.micro`` of the loaded libseccomp."""

    class _Version(ctypes.Structure):
        _fields_ = [
            ("major", ctypes.c_uint),
            ("minor", ctypes.c_uint),
            ("micro", ctypes.c_uint),
        ]

    try:
        library = ctypes.CDLL("libseccomp.so.2")
    except OSError as exc:
        raise SeccompError(f"libseccomp is unavailable: {exc}") from None
    function = library.seccomp_version
    function.restype = ctypes.POINTER(_Version)
    version = function().contents
    return f"{version.major}.{version.minor}.{version.micro}"


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


class Installer:
    """
    Loads one exported program; built in the supervisor, called in the child.

    Everything that allocates (the libc handle, the program buffer, the
    ``sock_fprog``) is prepared before ``fork``, so the child only makes two
    ``prctl`` calls between ``fork`` and ``exec``.
    """

    def __init__(self, program: bytes) -> None:
        if not program or len(program) % _SOCK_FILTER_BYTES:
            raise SeccompError("not a whole BPF program")
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._buffer = ctypes.create_string_buffer(program, len(program))
        self._fprog = _SockFprog(
            len(program) // _SOCK_FILTER_BYTES,
            ctypes.cast(self._buffer, ctypes.c_void_p),
        )

    def __call__(self) -> None:
        """Set ``NO_NEW_PRIVS``, then install the filter; raise on failure."""
        prctl = self._libc.prctl
        if prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
        if (
            prctl(
                _PR_SET_SECCOMP,
                _SECCOMP_MODE_FILTER,
                ctypes.byref(self._fprog),
                0,
                0,
            )
            != 0
        ):
            raise OSError(ctypes.get_errno(), "PR_SET_SECCOMP failed")


def install(program: bytes) -> Installer:
    """An :class:`Installer` for ``program``."""
    return Installer(program)


def describe(architecture: str | None = None) -> str:
    """The filter in libseccomp's pseudo-filter-code form, for review."""
    return _export(architecture, "export_pfc").decode()
