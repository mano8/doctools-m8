"""
Gzip framing of a C-16 artifact: one member, deterministic and bounded (D-34).

**Writing** emits a single member with header ``mtime = 0``, no file name and
the caller's fixed compression level, counting and hashing the compressed
bytes as they pass, so identical text yields byte-identical output.

**Reading** checks the header (deflate, no flags, no modification time),
inflates through ``zlib.decompressobj`` with ``max_length`` per call, so no
call produces more than one bounded piece, refuses any byte after the first
member and checks the trailer's CRC-32 and length. A failure raises
:class:`GzipStreamError`, which :mod:`doctools_m8.artifact` reports as an
``ArtifactReadError`` with the same code.
"""

from __future__ import annotations

import gzip
import hashlib
import struct
import zlib
from collections.abc import Iterable, Iterator
from typing import IO

__all__ = ["CountingSink", "GzipMember", "GzipStreamError", "write_member"]

_HEADER = struct.Struct("<2sBBIBB")
_TRAILER = struct.Struct("<II")
_WRITE_BUFFER = 64 * 1024


class GzipStreamError(ValueError):
    """
    The bytes are not exactly one acceptable gzip member.

    ``code`` is one of ``gzip_invalid``, ``multiple_members``, ``truncated``
    and ``limit_exceeded``; ``limit`` names the tripped limit.
    """

    def __init__(self, code: str, detail: str, *, limit: str | None = None) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.limit = limit


class CountingSink:
    """A write-only file object that hashes and counts what passes through."""

    def __init__(self, fh: IO[bytes]) -> None:
        self._fh = fh
        self.size = 0
        self.digest = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self._fh.write(data)
        self.digest.update(data)
        self.size += len(data)
        return len(data)

    def flush(self) -> None:
        self._fh.flush()


def write_member(pieces: Iterable[str], fh: IO[bytes], *, level: int) -> CountingSink:
    """Write ``pieces``, UTF-8 encoded, into ``fh`` as one deterministic member."""
    sink = CountingSink(fh)
    with gzip.GzipFile(
        filename="",
        mode="wb",
        compresslevel=level,
        fileobj=sink,
        mtime=0,
    ) as stream:
        buffer: list[str] = []
        size = 0
        for piece in pieces:
            buffer.append(piece)
            size += len(piece)
            if size >= _WRITE_BUFFER:
                stream.write("".join(buffer).encode("utf-8"))
                buffer, size = [], 0
        stream.write("".join(buffer).encode("utf-8"))
    sink.flush()
    return sink


class GzipMember:
    """Inflate exactly one gzip member in bounded steps, checking header and trailer."""

    def __init__(self, *, chunk_bytes: int, max_decompressed_bytes: int) -> None:
        self._step = chunk_bytes
        self._max_size = max_decompressed_bytes
        self._header = b""
        self._inflater = zlib.decompressobj(wbits=-zlib.MAX_WBITS)
        self._trailer = b""
        self._crc = 0
        self.size = 0

    def feed(self, data: bytes) -> Iterator[bytes]:
        """Yield the decompressed pieces of ``data``, each at most ``chunk_bytes``."""
        if len(self._header) < _HEADER.size:
            need = _HEADER.size - len(self._header)
            self._header += data[:need]
            data = data[need:]
            if len(self._header) == _HEADER.size:
                self._check_header()
        if self._inflater.eof:
            self._add_trailer(data)
            return
        yield from self._inflate(data)

    def _check_header(self) -> None:
        magic, method, flags, mtime, _, _ = _HEADER.unpack(self._header)
        if magic != b"\x1f\x8b" or method != 8:
            raise GzipStreamError("gzip_invalid", "not a gzip deflate stream")
        if flags or mtime:
            raise GzipStreamError(
                "gzip_invalid", "gzip header carries flags or a modification time"
            )

    def _inflate(self, data: bytes) -> Iterator[bytes]:
        while True:
            try:
                out = self._inflater.decompress(data, self._step)
            except zlib.error as exc:
                raise GzipStreamError("gzip_invalid", "corrupt deflate data") from exc
            if self.size + len(out) > self._max_size:
                raise GzipStreamError(
                    "limit_exceeded",
                    "max_decompressed_bytes exceeded",
                    limit="max_decompressed_bytes",
                )
            self.size += len(out)
            self._crc = zlib.crc32(out, self._crc)
            if out:
                yield out
            data = self._inflater.unconsumed_tail
            if self._inflater.eof:
                self._add_trailer(self._inflater.unused_data)
                return
            if not data and len(out) < self._step:
                return

    def _add_trailer(self, data: bytes) -> None:
        self._trailer += data
        if len(self._trailer) > _TRAILER.size:
            raise GzipStreamError(
                "multiple_members", "data follows the first gzip member"
            )

    def finish(self) -> None:
        """Check that the member ended and its CRC-32 and length match."""
        if not self._inflater.eof or len(self._trailer) != _TRAILER.size:
            raise GzipStreamError("truncated", "the gzip member is incomplete")
        crc, size = _TRAILER.unpack(self._trailer)
        if crc != self._crc or size != self.size & 0xFFFFFFFF:
            raise GzipStreamError("gzip_invalid", "gzip trailer mismatch")
