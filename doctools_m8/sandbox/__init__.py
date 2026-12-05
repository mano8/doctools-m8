"""
``doctools_m8.sandbox`` — the parser sandbox supervisor (C-19, D-25; ``T42``).

The supervisor runs as PID 1 of its container. It admits broker invocations
from per-broker volumes mounted at ``/work/<broker>``, copies their inputs
into a private execution tree, runs one child at a time under an
attempt-unique uid with rlimits and a libseccomp filter, publishes validated
outputs into a root-owned outbox and signs a status record (the D-47
attestation). Every path and mode is §5.1's canonical layout.

Brokers are configuration (``SANDBOX_BROKERS``); this package names no
deployment's brokers, uids or parent types. Start it with
``python -m doctools_m8.sandbox``; ``python -m doctools_m8.sandbox keygen``
writes an attestation seed.

Importing this package performs no I/O and needs no extra; running the
supervisor needs the ``sandbox`` extra.
"""

from doctools_m8.sandbox.statuses import KINDS, STATUSES, Kind, Status

__all__ = ["KINDS", "STATUSES", "Kind", "Status"]
