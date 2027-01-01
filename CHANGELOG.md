# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2027-01-01

OCR planning, structural chunking and evidence-bound extraction, and the
`[docling]` extra with its worker image. With OCR enabled, every PDF page
is planned (amendment A3), and the provenance verifier now requires it, so
a chain attested by a `0.2.0` sandbox is refused (see Security).

### Security

- `T42b`: the `sandbox` and `provenance` extras require
  `ai-sdk-m8[jobcontext]>=0.3.2`, whose `load_seed_file` refuses a symbolic
  link, a non-regular file, any group or other permission bit and any size
  but 32 bytes. The supervisor therefore refuses to start on such a seed,
  with a `refused` line naming the rule (deploy it `0400`). The verifiers and
  the README name the status file's bytes as the input for untrusted files:
  only bytes pass the strict parse that refuses a duplicate key.
- `T50b`: `verify_document_chain` requires, when the run enabled OCR and the
  input is a PDF of at least one page, that the attested OCR plan is every
  page; otherwise it raises `ProvenanceError` with the new reason
  `ocr_plan_incomplete`. **Breaking for old chains:** a chain attested by a
  `0.2.0` sandbox (the textless pages only) is refused. `ParsePlan` gains
  `format`, the attested input format.

### Added

- `doctools_m8.ocr` (core, `T50`): `OcrPlanner.plan(document) -> OcrPlan`
  (every PDF page with no text layer; `OcrPlan.option_pages` is the
  gateway's zero-based `OcrOptions.pages`) and
  `OcrPlanner.merge(partial, ocr_result) -> ParsedDocument`, a deterministic
  in-place fill of the returned pages with `source="ocr"` blocks. An OCR
  page outside the plan raises `OcrMergeError` (`ocr_mismatch`), and
  `OcrPlan.missing` lists the planned pages that were not returned.
- OCR of every page (`T50a`, amendment A3): with OCR enabled, the plan is
  every page of a PDF, text layer or not, so text, tables and pictures all
  come from the same Markdown conversion. The merge replaces a returned
  page's text-layer blocks with its OCR blocks instead of keeping both; a
  planned page that was not returned keeps its text layer (`ocr = false`)
  and leaves the envelope `partial`. `parse` therefore writes the partial
  envelope for every PDF of at least one page when OCR is enabled. Without
  OCR nothing changes: `result.json`'s `ocr_pages` still names the pages
  without a text layer (`OcrPlanner.textless`).
- `doctools_m8.render_markdown(document)` (`T50a`, in the new core module
  `doctools_m8.markdown`): a deterministic Markdown rendition with a
  `<!-- page N -->` line per page; HTML in block text is escaped, never
  passed through. The package exposes it lazily, so `import doctools_m8`
  still imports nothing else.
- `doctools_m8.chunking` (core, `T51`): `StructuralChunker`, a heading-aware
  `Chunker`. Sections start at `heading` blocks, structural kinds get their own
  chunks, and chunks have a target size with overlap (`ChunkingOptions`:
  `target_tokens`, `max_tokens_per_chunk`, `overlap_tokens`, `max_chunks`).
  Chunk kinds follow the block kinds (D-28): only `text` or `unknown` unless the
  parser emitted structural tags. `StructuralChunker.spans` returns each
  chunk's character spans (`BlockSpan`). A chunk over `max_tokens_per_chunk`,
  or more than `max_chunks` chunks, raises `ChunkingError` (`token_cap`,
  `chunk_cap`) instead of truncating. `EstimatingTokenizer` is the default
  tokenizer: deterministic, conservative and with no model files.
- `ChunkingOptions` sizes have fixed maxima (`T51a`): `target_tokens` ≤
  `TARGET_TOKENS_MAX` (4 096), `max_tokens_per_chunk` ≤
  `MAX_TOKENS_PER_CHUNK_MAX` (8 192) and `overlap_tokens` ≤
  `OVERLAP_TOKENS_MAX` (1 024), so no configured value can exhaust a worker. A
  larger value is refused when the options are built. The defaults (400, 512,
  48) and the chunker `config`, hence `chunk_revision`, are unchanged.
- `doctools_m8.extraction` (core, `T52`): `check_extraction_schema` (the D-18
  dialect, refused `schema_refused`), `plan_extraction(document, schema, *,
  profile_key, schema_name) -> ExtractionPlan` (bounded, deterministic excerpt
  selection; `request_fields()` are `ai_sdk_m8`'s `StructuredOutputRequest`
  fields; document text is only JSON data in `input`, beside the constant
  `TASK`) and `validate_extraction(result, schema, *, excerpts) ->
  ExtractionValidation` (D-17: wrong types, enum, bound, length and format
  violations raise `ExtractionError` `result_rejected`; undeclared fields are
  dropped and counted; per-field `Provenance` with source `extractor`).
  `ExtractionLimits` bounds the input, the excerpts, the schema and the output.
- Extraction amendments (`T52a`):
  - `ExtractionLimits.max_schema_bytes` defaults to 16 384, the gateway's
    `AI_MAX_SCHEMA_BYTES`, measured as the gateway measures it (compact JSON,
    `ensure_ascii=False`, UTF-8 bytes). It was 64 KiB of JCS bytes.
  - `FieldValue` is a bounded JSON value: a primitive, an array, or an object
    keyed by `Identifier`, at most `FIELD_VALUE_MAX_DEPTH` (4) containers
    deep. The schema dialect follows: `object` properties with their own
    `properties`, arrays of any primitive or of objects (not of arrays), no
    `$ref`/`$defs`, nodes at most `MAX_SCHEMA_DEPTH` (5) deep with the root
    counted 0, and at most 200 properties counted over every level.
    Validation and the dropping of undeclared fields apply at every level;
    provenance stays per top-level field, with a quote on any string leaf.
  - Excerpts are selected by relevance: the first `HEAD_EXCERPTS` block (1),
    then the blocks that best match the schema's property names,
    descriptions and string enum members (an exact, deterministic lexical
    score over accent- and case-folded words, ties in reading order). A block
    that does not fit is skipped rather than ending the selection, and the
    first one skipped is cut to the room left. The excerpts are still sent in
    reading order. `ExtractionPlan.truncated` is true when any non-empty
    block is not sent whole.
  - `T52b`: the selection is the caller's choice through
    `ExtractionOptions`, whose defaults are the selection above: `relevance`
    (`rarity`, `bm25`, or `semantic` over caller-computed vectors for
    `embedding_inputs`); `query`, the caller's own question (at most
    `QUERY_MAX_CHARS`, 4 096 characters), which every method ranks the
    blocks against in place of the schema's texts, the schema still defining
    the result; `bm25_k1` (0 to `BM25_K1_MAX`, 3; default 1.2) and `bm25_b`
    (0 to 1; default 0.75); `head_excerpts` (0 to `HEAD_EXCERPTS_MAX`, 64;
    default 1) and `overflow` (`skip`, or `stop`). `plan_extraction` takes
    `options=` and `embeddings=`; new codes `embeddings_missing` and
    `embeddings_invalid`. `plan_extraction_async(…, embedder=…,
    batch_size=EMBED_BATCH)` does both steps itself: the caller lends an
    `EmbeddingProvider` (doctools still holds no credential and opens no
    connection), the texts go to it `batch_size` (default 64, the
    gateway's `AI_MAX_EMBED_INPUTS` default) at a time, one call after the
    other, and the embedder's own errors propagate unchanged.
  - `max_string_chars`, `max_array_items` and `max_output_bytes` keep their
    defaults and accept the caller's values up to `MAX_STRING_CHARS_CEILING`
    (16 384), `MAX_ARRAY_ITEMS_CEILING` (1 000) and
    `MAX_OUTPUT_BYTES_CEILING` (256 KiB).
- `doctools_m8.protocols.Tokenizer`: the pluggable tokenizer protocol
  (`version`, `count(text)`, monotone over prefixes).
- The `[docling]` extra (`T65`): `doctools_m8.docling.DoclingParser`, an
  optional structural PDF parser over Docling's layout and TableFormer
  models, with no OCR. Its blocks carry `heading`, `list`, `table`, `code` and
  `caption` kinds. It parses `application/pdf` only: any other media type, and
  any input whose bytes are not a PDF (DOCX, XLSX and PPTX included), raise
  `DoclingError` `unsupported_format` before Docling or PDFium reads them.
  It runs offline: it refuses to start unless `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` are set, and it loads no external plugin. Its
  `config` records the model digests and the Docling and native-library
  versions. No sandbox kind selects it yet: that needs a C-19 manifest field.
  `T65a`: the image builds and is tested on `linux/arm64` as well as
  `linux/amd64`, from the same hash-lock `requirements/docling.txt` (the two
  platforms resolve to the same 108 pins and hashes, each with a wheel).
  `DoclingLimits.threads` stays 1 by default and accepts 1 to
  `DOCLING_THREADS_MAX` (4); on arm64 (`SINGLE_THREAD_MACHINES`) the parser
  applies 1 and logs it (`applied_threads`, `DoclingParser.threads`), since 4
  threads there did not always parse reproducibly. Box coordinates are
  rounded to `BBOX_DECIMALS` (2) decimals of a point. The fixtures parse
  byte-identically at 1 and twice at 4, so `threads` stays out of `config`. A Docling sandbox kind needs a
  `memory_bytes` of at least 5 GiB (the arm64 peak at 4 threads is
  4271 MiB) and an `nproc` of at least 32.
- `doctools_m8.docling_models` (core, no Docling and no network code): the
  shipped `docling_models.lock.json`, which pins every model file by commit
  revision, size and SHA-256. `verify_models` requires the model tree to be
  exactly those files before Docling loads them, and `build_manifest` writes
  the image's build manifest.
- `docker/docling.Dockerfile`: the separate `[docling]` worker image target.
  It installs the hash-locked `requirements/docling.txt` (CPU-only torch),
  fetches and verifies the pinned models at build time
  (`docker/fetch_docling_models.py`), and writes
  `/etc/doctools-m8/build-manifest.json`. A new `docling` CI job runs the
  Docling suite with networking disabled and checks that two builds yield the
  same `parser_config`.

### Changed

- The `docling` extra, an empty placeholder until now, depends on
  `docling==2.156.0` and `pypdfium2>=4`. The core and the other extras are
  unchanged.
- The sandbox `parse` and `merge` jobs run the `OcrPlanner`. Their outputs
  are unchanged, byte for byte.
- `split_blocks` moves to the core (`doctools_m8._blocks`), so the merge
  needs no `[pdf]` extra. `doctools_m8.pdf` still exports it, and it takes
  a keyword-only `source`.

### Fixed

Found by the code review before the `0.3.0` publish (issue #45).

- `plan_extraction`: the first block skipped for size was cut in after later
  blocks had filled `max_excerpts`, so a plan could carry one excerpt more
  than the cap. The cut block now respects the cap.
- `check_extraction_schema`: a `format` that is not text (a list or a
  mapping) raised `TypeError`; it is now refused with `ExtractionError`
  `schema_refused`.
- `OcrPlanner.merge`: a returned page with blank Markdown replaced its
  text-layer blocks with none, and the envelope was not marked `partial`.
  A page with a text layer now keeps it and stays planned (`missing`, so
  the envelope is `partial`); the merge job's `ocr_pages` lists only the
  pages OCR filled.
- `DoclingParser`: a table spanning pages was cut at charspans that index
  its cell text, not its Markdown, so it was dropped (Docling gives tables
  `(0, 0)`). It is now one block on its first page. Any other item spanning
  pages must have charspans that cover its text, else `malformed`.
- `DoclingParser`: `config` did not record the architecture, so a parse on
  arm64 and one on x86_64 shared a `parse_revision` although their native
  kernels may compute differently. `config` now records `machine`
  (`x86_64` or `arm64`, `parser_machine`), so each architecture has its own
  `parse_revision`. The applied `threads` stay out of it: the fixtures parse
  byte-identically at every value.
- `.dockerignore` keeps `.env*`, `*.local`, virtual environments and build
  output out of the Docling test image, whose stage copies the whole
  context.

## [0.2.0] - 2026-12-05

The first functional release: the core models, revisions and envelope, the
PDF and plain-text parsers, the C-19 parser sandbox supervisor and the
provenance verifier. `0.1.0` was the empty scaffold.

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
  - child runs under fresh attempt uids with rlimits (`RLIMIT_CPU` soft at
    the cap, hard one second later; `RLIMIT_CORE` at 1, the value at which
    the kernel abandons a core dump piped to the host's handler) and a
    pinned seccomp program per architecture, shipped in the package,
    generated through libseccomp and checked by SHA-256 at load;
  - an output watchdog;
  - kill-by-uid convergence and the System V IPC audit;
  - output validation and root-owned publication;
  - signed C-03 status records, carrying the broker's `params` as received
    and, for `killed`, a `kill_reason` (`lease`, `output_bytes`,
    `output_files` or `cpu`), and the sweep;
  - start-up assertions for PID 1, the D-25 capability set, the mount
    allowlist, volume isolation, a hard `RLIMIT_CORE` of at least 1 and the
    flock and seccomp self-tests;
  - an attempt-uid range lock: a supervisor holds
    `.admission/uids-<base>-<count>` on every broker volume and refuses to
    start while a live one holds an overlapping range.

  The child implements `inspect`, `parse` and the A2 `merge`. `job.json`
  carries closed, kind-specific `params`: `parse` takes `{object_id,
  ocr_enabled}` and writes exactly one envelope (the partial one when OCR
  is enabled and some page has no text layer, else the final no-OCR one).
  `merge` takes the partial envelope and `ocr.json`, with the verified OCR
  receipt's four fields as `{ocr_execution}`; the receipt stays outside
  the sandbox.
- `doctools_m8.provenance` (extra `provenance`): `verify_attestation`,
  `read_parse_plan` and `verify_document_chain`, the verifier of the
  sandbox-attestation and gateway-receipt chain of one document-run attempt
  (the D-47 stage graph, amendment A2's `params` links), with typed
  `ProvenanceError` reasons.
- `read_partial_envelope()` reads and verifies the unmerged partial envelope
  of one run attempt, for the OCR merge.
- `normalization_revision()` accepts the OCR receipt's `ocr_options_hash`
  as the OCR config, and `OcrExecution` carries exactly the gateway OCR
  receipt's signed `profile_key`, `execution_identity`, `ocr_options_hash`
  and `execution_id` (amendment A2).
- A privileged test suite, a pinned-`ffprobe` suite and deployment scenarios
  (`tests/docker/run-privileged.sh`), and their CI job on x86_64 and arm64.

### Changed

- The `sandbox` and `provenance` extras, unbounded in `0.1.0`, require
  `ai-sdk-m8[jobcontext]>=0.3.0,<0.4.0`.
- The `test` extra adds `pyseccomp==0.1.2` (hash-pinned in
  `requirements/sandbox.txt` for the test image), which regenerates the
  pinned seccomp programs (`python -m tests.seccomp_build`); the runtime
  needs no seccomp binding.
- The release workflow builds the SPDX SBOM from the built wheel installed
  with its `pdf`, `sandbox` and `provenance` extras, checks that it declares
  `doctools-m8` at the release version under `Apache-2.0` (the wheel's
  `License-Expression`), attaches it, and only then publishes to PyPI.

- PyPI metadata gains the project URLs (repository, changelog, issue
  tracker), and the README's links are absolute so they work on PyPI.

### Fixed

- The `0.1.0` SBOM scanned the checkout, so it listed only the workflow
  files' GitHub Actions and declared neither the package nor its licence.

## [0.1.0] - 2026-10-18

### Added

- Repository scaffold: hatchling packaging, empty `doctools_m8` package with
  `__version__`, ruff / mypy strict / bandit / pip-audit / pytest (100%
  coverage) CI, PyPI Trusted Publishing release workflow with an SPDX SBOM
  attached to the GitHub Release, Dependabot, Codacy and gitleaks
  configuration. Licensed Apache-2.0. Core dependencies are `pydantic` only;
  `pdf`, `sandbox`, `provenance` and `docling` extras are declared as
  placeholders for later waves.

[Unreleased]: https://github.com/mano8/doctools-m8/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/mano8/doctools-m8/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mano8/doctools-m8/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mano8/doctools-m8/releases/tag/v0.1.0
