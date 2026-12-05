# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `doctools_m8.pdf` (extra `pdf`): `inspect()` (text layer and ink per page,
  bounded rendering), `PdfiumParser` and `split_blocks`; the input is opened
  by descriptor and must be a regular file. `doctools_m8.text`:
  `PlainTextParser` and `decode_text`.
- `doctools_m8.sandbox` (extra `sandbox`): the C-19 parser sandbox
  supervisor (`python -m doctools_m8.sandbox`, `keygen`). It covers:
  - per-broker volume layout;
  - bounded manifest decoding;
  - serialized admission with quotas and capacity reservations;
  - a private execution tree with input custody;
  - child runs under fresh attempt uids with rlimits and a libseccomp filter
    pinned by per-architecture BPF goldens;
  - an output watchdog;
  - kill-by-uid convergence and the System V IPC audit;
  - output validation and root-owned publication;
  - signed C-03 status records and the sweep;
  - start-up assertions for PID 1, the D-25 capability set, the mount
    allowlist, volume isolation and the flock and seccomp self-tests.

  The child implements `inspect`, `parse` (the final no-OCR envelope, plus
  the partial one when pages need OCR) and the A2 `merge`.
- `normalization_revision()` accepts the OCR receipt's `ocr_options_hash`
  as the OCR config.
- A privileged test suite, a pinned-`ffprobe` suite and deployment scenarios
  (`tests/docker/run-privileged.sh`), and their CI job on x86_64 and arm64.

### Changed

- **Breaking (A2):** `OcrExecution` carries exactly the gateway OCR
  receipt's signed `profile_key`, `execution_identity`, `ocr_options_hash`
  and `execution_id`.
- Parser limits are no longer part of a parser's `config`, so
  `parse_revision` can be computed before parsing.
- The `sandbox` extra adds `pyseccomp==0.1.2` (hash-pinned in
  `requirements/sandbox.txt` for images).

## [0.1.0] - 2026-10-18

### Added

- Core models and protocols: `ParsedDocument`, `Page`, `Block`, `Chunk`,
  `ExtractionResult` with per-field `Provenance`; `DocumentParser`,
  `Chunker`, `OcrProvider`, `EmbeddingProvider`, `RerankProvider` and
  `MetadataExtractor`.
- `doctools_m8.revisions`: JCS-canonical SHA-256 revision identities
  (`parse_revision`, `document_sha256`, `ocr_execution_identity`,
  `normalization_revision`, `chunk_revision`, `embedding_space_id`,
  `index_revision`) and the pinned OCR execution identity.
- `doctools_m8.artifact`: the deterministic `document.v1.json.gz` envelope
  and `chunks.v1.jsonl.gz` writers, and their bounded readers — size and
  SHA-256 verified while streaming, one gzip member only, bounded inflate
  steps, a pure-Python incremental JSON decoder whose depth, string, number,
  member, item, key, text, page, block and chunk limits trip before
  allocation, a wall-clock bound, and count and identity checks.
- Repository scaffold: hatchling packaging, empty `doctools_m8` package with
  `__version__`, ruff / mypy strict / bandit / pip-audit / pytest (100%
  coverage) CI, PyPI Trusted Publishing release workflow with an SPDX SBOM
  attached to the GitHub Release, Dependabot, Codacy and gitleaks
  configuration. Licensed Apache-2.0. Core dependencies are `pydantic` only;
  `pdf`, `sandbox`, `provenance` and `docling` extras are declared as
  placeholders for later waves.
