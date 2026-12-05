"""
``python -m doctools_m8.sandbox`` — the supervisor, and its key tool.

* ``python -m doctools_m8.sandbox`` (or ``run``) starts the supervisor:
  settings from the environment, every start-up assertion, provisioning,
  the seed read once, its ``kid`` and public key printed, then the loop;
* ``python -m doctools_m8.sandbox keygen <path>`` writes a new attestation
  seed to a new ``0600`` file and prints its ``kid`` and public key (the
  value brokers and media-service are configured with).
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from doctools_m8.sandbox.settings import SandboxSettings
    from doctools_m8.sandbox.status import Signer

__all__ = ["keygen", "main", "start"]

_USAGE = "usage: python -m doctools_m8.sandbox [run | keygen <seed-path>]"


def keygen(path: str) -> dict[str, str]:
    """Write a new seed to ``path`` (refusing an existing one); return the key."""
    from pathlib import Path

    from ai_sdk_m8.signed import (
        derive_kid,
        encode_public_key,
        generate_seed,
        public_key_from_seed,
        write_seed_file,
    )

    seed = generate_seed()
    write_seed_file(Path(path), seed)
    public_key = public_key_from_seed(seed)
    return {"kid": derive_kid(public_key), "public_key": encode_public_key(public_key)}


def _asserted(settings: SandboxSettings, work_root: str) -> Callable[[], None]:
    """Every start-up assertion (§5.1, media D-25); the self-tested filter."""
    from doctools_m8.sandbox import seccomp, startup

    startup.prepare_process()
    startup.assert_capabilities()
    startup.assert_mounts(settings, work_root)
    startup.assert_volumes(settings, work_root)
    architecture = seccomp.native_architecture()
    install = seccomp.install(seccomp.load_program(architecture))
    startup.seccomp_self_test(install, architecture)
    return install


def _parser_versions(settings: SandboxSettings) -> dict[str, str]:
    """The parser versions the status attests; a pinned ``ffprobe`` is checked."""
    from doctools_m8.pdf import pdfium_versions
    from doctools_m8.sandbox import startup

    versions = dict(pdfium_versions())
    if settings.ffprobe_path is not None and settings.ffprobe_sha256 is not None:
        startup.check_ffprobe(settings.ffprobe_path, settings.ffprobe_sha256)
        versions["ffprobe"] = f"sha256:{settings.ffprobe_sha256}"
    return versions


def _announce(signer: Signer, settings: SandboxSettings) -> None:
    """The ``started`` line: the ``kid`` and public key brokers verify with."""
    from ai_sdk_m8.signed import encode_public_key

    from doctools_m8.sandbox import seccomp

    event = {
        "event": "started",
        "kid": signer.kid,
        "public_key": encode_public_key(signer.public_key),
        "brokers": [broker.name for broker in settings.brokers],
        "seccomp": f"sha256:{seccomp.PROGRAM_SHA256[seccomp.native_architecture()]}",
    }
    print(json.dumps(event, sort_keys=True), flush=True)


def start(env: Mapping[str, str], *, work_root: str = "/work") -> int:
    """Assert, provision and serve; the process exit code."""
    from doctools_m8 import __version__
    from doctools_m8.sandbox import startup
    from doctools_m8.sandbox.layout import Identity, provision
    from doctools_m8.sandbox.settings import load_settings
    from doctools_m8.sandbox.status import Runtime, Signer, build_manifest_sha256
    from doctools_m8.sandbox.supervisor import Supervisor

    settings = load_settings(env)
    install = _asserted(settings, work_root)
    parser_versions = _parser_versions(settings)
    me = Identity(os.getuid(), os.getgid())
    held: list[int] = []
    try:
        for broker in settings.brokers:
            provision(work_root, broker, me)
            admission = os.path.join(work_root, broker.name, ".admission")
            startup.lock_self_test(os.path.join(admission, "lock"))
            held.append(startup.hold_attempt_ids(admission, settings.attempt_ids))
        signer = Signer.from_file(settings.attestation_key_file)
        runtime = Runtime(
            doctools_version=__version__,
            parser_versions=parser_versions,
            declared_image_ref=settings.declared_image_ref or None,
            build_manifest_sha256=build_manifest_sha256(settings.build_manifest_file),
        )
        _announce(signer, settings)
        supervisor = Supervisor(
            settings,
            signer=signer,
            runtime=runtime,
            me=me,
            install_filter=install,
            work_root=work_root,
        )
        try:
            return supervisor.run_forever()
        finally:
            supervisor.close()
    finally:
        for fd in held:  # the uid ranges are held exactly while start runs
            os.close(fd)


def main(argv: Sequence[str], env: Mapping[str, str]) -> int:
    """Dispatch ``argv``; print errors as one JSON line on stderr."""
    from doctools_m8.sandbox.settings import SettingsError
    from doctools_m8.sandbox.startup import StartupError

    args = list(argv[1:])
    try:
        if args[:1] == ["keygen"] and len(args) == 2:
            print(json.dumps(keygen(args[1]), sort_keys=True))
            return 0
        if args in ([], ["run"]):
            return start(env)
    except (SettingsError, StartupError, OSError, ValueError) as exc:
        print(json.dumps({"event": "refused", "detail": str(exc)}), file=sys.stderr)
        return 1
    print(_USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover - the process entry point
    sys.exit(main(sys.argv, os.environ))
