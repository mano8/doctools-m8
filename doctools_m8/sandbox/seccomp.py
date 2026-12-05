"""
The per-child seccomp filter (media D-25): pinned programs, loaded as is.

The programs in ``filters/`` were generated through libseccomp from
:data:`DENIED` and :data:`CLONE_NAMESPACE_BITS` (``tests/seccomp_build.py``,
libseccomp :data:`GENERATED_WITH`), never hand-assembled, and the test suite
regenerates them and requires equality. At start the supervisor loads the
native architecture's program, checks it against :data:`PROGRAM_SHA256` and
installs exactly those bytes in each child after ``PR_SET_NO_NEW_PRIVS`` and
before ``exec``: the filter that runs is the one that was reviewed, whatever
libseccomp or kernel the image carries, and the runtime needs no binding.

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

libseccomp added the architecture check itself: a syscall made through
another ABI (``int 0x80`` on ``x86_64``, ``x32``) never reaches the rules.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
from importlib import resources
from typing import Final

__all__ = [
    "ARCHITECTURES",
    "CLONE_NAMESPACE_BITS",
    "DENIED",
    "GENERATED_WITH",
    "PROGRAM_SHA256",
    "Installer",
    "SeccompError",
    "install",
    "load_program",
    "native_architecture",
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
"""The architectures the deployment supports, each with a committed program."""

GENERATED_WITH: Final = "2.6.0"
"""The libseccomp version the committed programs were generated with."""

PROGRAM_SHA256: Final = {
    "x86_64": "0f1e3fa63f37fc11a917995637c41fce7de941c57460c71e4c5c28c546b98104",
    "aarch64": "1780a7923bd0a41c8273eaef64878d7b1710d88d97594e41916a471c8915bc03",
}
"""The pinned SHA-256 of ``filters/seccomp-<architecture>.bpf``."""

_PR_SET_NO_NEW_PRIVS: Final = 38
_PR_SET_SECCOMP: Final = 22
_SECCOMP_MODE_FILTER: Final = 2
_SOCK_FILTER_BYTES: Final = 8


class SeccompError(RuntimeError):
    """The filter could not be loaded or installed; the supervisor refuses."""


def native_architecture() -> str:
    """The running machine's architecture, as :data:`ARCHITECTURES` names it."""
    machine = platform.machine()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)


def load_program(architecture: str | None = None) -> bytes:
    """The committed program for ``architecture``, checked against its pin."""
    name = architecture or native_architecture()
    if name not in PROGRAM_SHA256:
        raise SeccompError(f"unsupported architecture {name!r}")
    program = (
        resources.files("doctools_m8.sandbox").joinpath(
            "filters", f"seccomp-{name}.bpf"
        )
    ).read_bytes()
    if hashlib.sha256(program).hexdigest() != PROGRAM_SHA256[name]:
        raise SeccompError(f"the {name} program differs from its pin")
    return program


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
