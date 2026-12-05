"""
Generate the pinned seccomp programs through libseccomp (test and dev only).

The supervisor never builds its filter: it loads the committed programs of
``doctools_m8/sandbox/filters`` (:func:`doctools_m8.sandbox.seccomp.load_program`).
This module builds the same filter from :data:`~seccomp.DENIED` and
:data:`~seccomp.CLONE_NAMESPACE_BITS` with ``pyseccomp`` (the ``test``
extra) over the host's ``libseccomp``, so the suite can require the committed
programs to equal a fresh export under libseccomp
:data:`~seccomp.GENERATED_WITH`, and a change to the rules can regenerate
them:

    python -m tests.seccomp_build    # writes both programs, prints digests
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import importlib
import os
from pathlib import Path
from types import ModuleType
from typing import Any

from doctools_m8.sandbox import seccomp
from doctools_m8.sandbox.seccomp import (
    ARCHITECTURES,
    CLONE_NAMESPACE_BITS,
    DENIED,
    SeccompError,
    native_architecture,
)

FILTERS = Path(seccomp.__file__).parent / "filters"


def _module() -> ModuleType:
    try:
        module: ModuleType = importlib.import_module("pyseccomp")
    except (ImportError, OSError) as exc:
        raise SeccompError(f"libseccomp is unavailable: {exc}") from None
    return module


def _arch(name: str) -> int:
    binding = _module()
    try:
        return int(
            {"x86_64": binding.Arch.X86_64, "aarch64": binding.Arch.AARCH64}[name]
        )
    except KeyError:
        raise SeccompError(f"unsupported architecture {name!r}") from None


def build_filter(architecture: str | None = None) -> Any:
    """Build the filter for ``architecture`` (default: the running one)."""
    binding = _module()
    target = _arch(architecture or native_architecture())
    syscall_filter = binding.SyscallFilter(binding.ALLOW)
    if target != int(binding.system_arch()):
        syscall_filter.add_arch(target)
        syscall_filter.remove_arch(binding.Arch.NATIVE)
    syscall_filter.add_rule(binding.ERRNO(errno.ENOSYS), "clone3")
    for bit in CLONE_NAMESPACE_BITS:
        syscall_filter.add_rule(
            binding.ERRNO(errno.EPERM),
            "clone",
            binding.Arg(0, binding.MASKED_EQ, bit, bit),
        )
    for name in DENIED:
        syscall_filter.add_rule(binding.ERRNO(errno.EPERM), name)
    return syscall_filter


def _export(architecture: str | None, method: str) -> bytes:
    syscall_filter = build_filter(architecture)
    fd = os.memfd_create("doctools-seccomp", os.MFD_CLOEXEC)
    with os.fdopen(fd, "w+b", buffering=0) as handle:
        getattr(syscall_filter, method)(handle)
        handle.seek(0)
        return handle.read()


def export_bpf(architecture: str | None = None) -> bytes:
    """The filter for ``architecture`` as classic BPF."""
    program = _export(architecture, "export_bpf")
    if not program or len(program) % 8:
        raise SeccompError("libseccomp exported no whole BPF program")
    return program


def describe(architecture: str | None = None) -> str:
    """The filter in libseccomp's pseudo-filter-code form, for review."""
    return _export(architecture, "export_pfc").decode()


def libseccomp_version() -> str:
    """``major.minor.micro`` of the host's libseccomp."""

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


def main() -> None:
    """Write both programs; print their digests for ``PROGRAM_SHA256``."""
    print(f"libseccomp {libseccomp_version()}")
    for architecture in ARCHITECTURES:
        program = export_bpf(architecture)
        (FILTERS / f"seccomp-{architecture}.bpf").write_bytes(program)
        print(architecture, hashlib.sha256(program).hexdigest())


if __name__ == "__main__":  # pragma: no cover - the regeneration tool
    main()
