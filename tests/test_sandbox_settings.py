"""C-19 configuration: every refusal the supervisor makes before starting."""

from __future__ import annotations

import json
from typing import Any

import pytest

from doctools_m8.sandbox.settings import (
    CAP_NAMES,
    Caps,
    SettingsError,
    load_settings,
)
from tests.sandbox_support import SMALL_CAPS, broker, settings


def env(**overrides: str) -> dict[str, str]:
    brokers = [
        {
            "name": "one",
            "uid": 1000,
            "gid": 1000,
            "parent_types": ["first_type"],
            "volume_bytes": 10**9,
            "volume_inodes": 10**6,
        },
        {
            "name": "two",
            "uid": 1001,
            "gid": 1001,
            "parent_types": ["second_type"],
            "volume_bytes": 10**9,
            "volume_inodes": 10**6,
        },
    ]
    values = {"SANDBOX_BROKERS": json.dumps(brokers)}
    values.update(overrides)
    return values


def test_defaults_load() -> None:
    loaded = load_settings(env())
    assert [b.name for b in loaded.brokers] == ["one", "two"]
    assert loaded.ceilings.max_output_files == 4
    assert loaded.ffprobe_enabled is False
    assert loaded.broker("two").uid == 1001
    assert loaded.broker_for_parent_type("second_type") == loaded.broker("two")
    assert loaded.broker_for_parent_type("other") is None
    assert loaded.attempt_ids == range(200_000, 201_000)


def test_every_variable_is_read() -> None:
    loaded = load_settings(
        env(
            SANDBOX_MAX_LEASE_SECONDS="100",
            SANDBOX_TOMBSTONE_RETENTION_SECONDS="100000",
            SANDBOX_CEILING_MAX_PAGES="7",
            WORKER_SANDBOX_MAX_STREAM_BYTES="99",
            SANDBOX_DECLARED_IMAGE_REF="registry/image@sha256:" + "a" * 64,
            SANDBOX_FFPROBE_PATH="/usr/bin/ffprobe",
            SANDBOX_FFPROBE_SHA256="b" * 64,
            WORKER_SANDBOX_ATTESTATION_KEY_FILE="/run/secrets/k",
            SANDBOX_SCAN_MAX_ENTRIES="3",
        )
    )
    assert loaded.max_lease_seconds == 100
    assert loaded.ceilings.max_pages == 7
    assert loaded.ceilings.max_stream_bytes == 99
    assert loaded.ffprobe_enabled is True
    assert loaded.scan_max_entries == 3
    assert loaded.attestation_key_file == "/run/secrets/k"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"SANDBOX_MAX_LEASE_SECONDS": "-1"}, "non-negative integer"),
        ({"SANDBOX_MAX_LEASE_SECONDS": "0"}, "max_lease_seconds"),
        ({"SANDBOX_CEILING_NPROC": "x"}, "non-negative integer"),
        ({"SANDBOX_TOMBSTONE_RETENTION_SECONDS": "4560"}, "must exceed"),
        ({"SANDBOX_FFPROBE_PATH": "/usr/bin/ffprobe"}, "set together"),
        ({"SANDBOX_FFPROBE_SHA256": "c" * 64}, "set together"),
        (
            {"SANDBOX_FFPROBE_PATH": "ffprobe", "SANDBOX_FFPROBE_SHA256": "c" * 64},
            "absolute",
        ),
        ({"SANDBOX_BROKERS": "not json"}, "not JSON"),
        ({"WORKER_SANDBOX_UID_BASE": str(2**31 - 10)}, "overflows"),
    ],
)
def test_bad_values_refuse_to_start(overrides: dict[str, str], message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        load_settings(env(**overrides))


def test_brokers_are_required() -> None:
    with pytest.raises(SettingsError, match="required"):
        load_settings({})


def mutate(index: int, **changes: Any) -> str:
    brokers = json.loads(env()["SANDBOX_BROKERS"])
    brokers[index].update(changes)
    return json.dumps(brokers)


@pytest.mark.parametrize(
    ("brokers", "message"),
    [
        (mutate(1, name="one"), "names must be pairwise distinct"),
        (mutate(1, uid=1000), "uids must be pairwise distinct"),
        (mutate(1, gid=1000), "gids must be pairwise distinct"),
        (mutate(1, parent_types=["first_type"]), "share a parent type"),
        (mutate(0, parent_types=["a", "a"]), "repeats a parent type"),
        (mutate(0, uid=200_500), "attempt range"),
        (mutate(0, gid=200_000), "attempt range"),
        (mutate(0, name="Bad"), "name"),
        (mutate(0, parent_types=[]), "parent_types"),
        (mutate(0, volume_bytes=0), "volume_bytes"),
        (mutate(0, unknown=1), "unknown"),
    ],
)
def test_broker_rules(brokers: str, message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        load_settings({"SANDBOX_BROKERS": brokers})


def test_clamp_takes_the_minimum_per_cap() -> None:
    requested = Caps(**{name: 10**12 for name in CAP_NAMES})
    ceilings = Caps(**SMALL_CAPS)
    assert requested.clamp(ceilings) == ceilings
    small = Caps(**{name: 1 for name in CAP_NAMES})
    assert small.clamp(ceilings) == small


def test_test_helpers_build_valid_settings() -> None:
    assert settings(broker("x"), broker("y", uid=7, gid=7, parent_types=("other",)))
