# doctools-m8

Media-neutral document toolkit: models and protocols, revision identities,
the versioned and integrity-checked artifact envelope with a bounded
incremental reader, the PDF and plain-text parsers, the parser sandbox
supervisor (invocations, private execution tree, attestation) and the
provenance verifier for the sandbox-attestation and gateway-receipt chain.

> Status: pre-release. The pure-Python core, the PDF and plain-text parsers
> and the sandbox supervisor are in place; the provenance verifier lands next.

## Core modules

- `doctools_m8.models` — `ParsedDocument`, `Page`, `Block`, `Chunk` and
  `ExtractionResult` with per-field `Provenance`. Frozen, strict models that
  refuse unknown fields; chunk kinds are honest (`text`/`unknown` unless a
  parser emitted structural tags).
- `doctools_m8.protocols` — `DocumentParser`, `Chunker` (synchronous) and
  `OcrProvider`, `EmbeddingProvider`, `RerankProvider`, `MetadataExtractor`
  (asynchronous, implemented by the deploying service).
- `doctools_m8.revisions` — revision identities: `h(*parts)` is the first 32
  hex characters of the SHA-256 of the RFC 8785 (JCS) encoding of
  `[parts...]`; `document_sha256` is the full SHA-256 of the JCS document.
- `doctools_m8.artifact` — the versioned `document.v1.json.gz` envelope and
  `chunks.v1.jsonl.gz`. Writers are deterministic (one gzip member, `mtime`
  0, no file name, fixed level, JCS JSON, `produced_at` supplied by the
  caller). `read_envelope` / `read_chunks` verify size and SHA-256 while
  streaming, bound decompression and decoding with `ReaderLimits` (bounded
  `zlib` steps and an incremental decoder whose limits trip before the
  governed token is allocated), then check `schema_version`, the schema, the
  declared counts and the expected identity. Any failure raises
  `ArtifactReadError` with a `code`; no partial data is returned.

## Parsers

- `doctools_m8.pdf` (extra `pdf`, PDFium through `pypdfium2`) — `inspect()`
  reports per page whether a text layer exists and whether the rendered page
  carries ink, within `InspectionLimits`; `PdfiumParser` extracts the text
  layer into blocks within `PdfLimits`. A page without text yields no blocks,
  which is what marks it for OCR. Encrypted, malformed and over-cap inputs
  raise `PdfError` with a closed `code`.
- `doctools_m8.text` — `PlainTextParser` for `text/plain`, `text/csv` and
  `application/json` (UTF-8, UTF-16 with a BOM, else Latin-1), within
  `TextLimits`; failures raise `TextError`.

Limits are not part of a parser's `config`, so `parse_revision` can be
computed before parsing.

## Parser sandbox

`doctools_m8.sandbox` (extra `sandbox`) is the supervisor of the C-19
invocation protocol: brokers drop invocations (`inspect`, `parse`, `merge`,
`ffprobe`) into their own volume's inbox. The supervisor claims each one
exactly once under a serialized admission (quotas on the invocations in
flight and retained, and a capacity reservation), copies the inputs into a private tree and runs the child under a
fresh attempt uid with rlimits and a pinned seccomp program. It ends every
process of that uid (kill-by-uid convergence), validates and publishes the
outputs root-owned, and writes a status signed under the
`m8.doctools.sandbox-attestation.v1` domain. Statuses are `done`, `failed`,
`killed`, `output_invalid`, `input_invalid`, `containment_failed`,
`unavailable` and `storage_exhausted`; a `killed` status names its
`kill_reason` (`lease`, `output_bytes`, `output_files` or `cpu`).

Each `job.json` carries the broker's closed, kind-specific `params`
(amendment A2), which the status attests as received and the verifier
checks. `parse` takes `{object_id, ocr_enabled}` and writes exactly one
envelope: the partial one when OCR is enabled and some page has no text
layer, else the final one. `merge` takes the partial envelope and
`ocr.json`, with the verified OCR receipt's four fields as
`{ocr_execution}`; the receipt never enters the sandbox.

```bash
python -m doctools_m8.sandbox keygen /path/to/seed   # prints {kid, public_key}
python -m doctools_m8.sandbox                        # assert, provision, serve
```

It refuses to start unless it runs as PID 1 with exactly the capabilities
`CHOWN`, `DAC_READ_SEARCH`, `SETUID`, `SETGID` and `KILL`, and the mount table
is the allowlist: a read-only root, no `/dev/shm`, `/dev/mqueue` masked, and
each broker volume a writable ext4 or xfs mount at `/work/<broker>`, isolated
from the others. Flock must exclude and the seccomp program must deny. The
hard core-file size limit (`ulimit -Hc`) must be at least 1: every child runs
at exactly 1, where the kernel abandons a core dump piped to the host's
handler (at 0 the handler still receives the child's memory). On
every broker volume the supervisor holds its attempt-uid range
(`WORKER_SANDBOX_UID_BASE`/`WORKER_SANDBOX_UID_COUNT`) for its lifetime, and
it refuses to start while another live supervisor holds an overlapping one.
The configuration is read from the environment
(`SANDBOX_BROKERS`, `SANDBOX_CEILING_<CAP>`, `WORKER_SANDBOX_*`,
`SANDBOX_FFPROBE_PATH`/`SANDBOX_FFPROBE_SHA256`,
`SANDBOX_BUILD_MANIFEST_FILE`, …; see `doctools_m8.sandbox.settings`). The
deploying service owns the brokers, their uids and the container.

## Install

```bash
pip install doctools-m8
# PDF parsing
pip install "doctools-m8[pdf]"
# the parser sandbox supervisor
pip install "doctools-m8[sandbox]"
# the provenance verifier
pip install "doctools-m8[provenance]"
```

The core package depends on Pydantic v2 only, and `media-service-m8` installs
only the core. No network, database, credential or media dependency is
carried anywhere in this package.

## Development

```bash
pip install -e ".[test,dev,pdf,sandbox]"
ruff format --check . && ruff check .
mypy doctools_m8
bandit -r doctools_m8 --severity-level medium
pytest --cov-fail-under=100
# the sandbox under real containment (Docker; root with the D-25 capabilities)
tests/docker/run-privileged.sh
```

The unprivileged suite runs the sandbox against the runner's own uid. The
privileged suite runs it in the test image with attempt uids, kill-by-uid
convergence, hostile children and hostile brokers, two broker volumes and
the pinned seccomp programs, which it regenerates through the image's
libseccomp and compares (`python -m tests.seccomp_build` rewrites them); it
measures peak disk use on tmpfs, on the Docker
data root and, when `DOCTOOLS_XFS_VOLUME` names a mounted xfs filesystem,
on xfs. A second image adds Debian's `ffprobe`, which a suite pins and runs
as the `ffprobe` kind. The runner then starts the real entry point as PID 1,
and runs the deployment scenarios: supervisors as PID 1 of their own
containers on one volume, killed mid-job, restarted and racing. CI runs it
on x86_64 and arm64.

## License

Apache-2.0 — see [LICENSE](LICENSE).
