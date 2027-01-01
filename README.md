# doctools-m8

[![CI/CD](https://github.com/mano8/doctools-m8/actions/workflows/CI.yaml/badge.svg?branch=main)](https://github.com/mano8/doctools-m8/actions/workflows/CI.yaml)
[![PyPI version](https://img.shields.io/pypi/v/doctools-m8)](https://pypi.org/project/doctools-m8/)
[![Python](https://img.shields.io/pypi/pyversions/doctools-m8)](https://pypi.org/project/doctools-m8/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/doctools-m8?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/doctools-m8)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/b6ee65e56dff40cfab968069026b171a)](https://app.codacy.com/gh/mano8/doctools-m8/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![codecov](https://codecov.io/gh/mano8/doctools-m8/graph/badge.svg?token=HBIV5BSHJ2)](https://codecov.io/gh/mano8/doctools-m8)

Media-neutral document toolkit: models and protocols, revision identities,
the versioned and integrity-checked artifact envelope with a bounded
incremental reader, the PDF and plain-text parsers, the parser sandbox
supervisor (invocations, private execution tree, attestation) and the
provenance verifier for the sandbox-attestation and gateway-receipt chain.

> Status: alpha (`0.3.0`). The pure-Python core, the PDF and plain-text
> parsers, the sandbox supervisor, the provenance verifier, OCR planning,
> chunking, extraction and the `[docling]` extra are released. See
> [CHANGELOG.md](https://github.com/mano8/doctools-m8/blob/main/CHANGELOG.md).

## Core modules

- `doctools_m8.models` — `ParsedDocument`, `Page`, `Block`, `Chunk` and
  `ExtractionResult` with per-field `Provenance`. Frozen, strict models that
  refuse unknown fields; chunk kinds are honest (`text`/`unknown` unless a
  parser emitted structural tags).
- `doctools_m8.protocols` — `DocumentParser`, `Chunker`, `Tokenizer`
  (synchronous) and `OcrProvider`, `EmbeddingProvider`, `RerankProvider`, `MetadataExtractor`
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
- `doctools_m8.ocr` — the OCR planner. OCR converts the whole PDF to
  Markdown (amendment A3): `OcrPlanner().plan(document)` returns the
  `OcrPlan` of a PDF, which is every page not yet filled by OCR, text layer
  or not. `OcrPlan.option_pages` is that plan zero-based, the gateway's
  `OcrOptions.pages`. `OcrPlanner().merge(partial, ocr_result)` replaces each
  returned page's text-layer blocks with blocks cut from its Markdown
  (`source="ocr"`, page `ocr = true`), keeping page order and every other
  page, so a page is never held twice. It is a pure function of its two
  inputs. An OCR page outside the plan raises `OcrMergeError`
  (`ocr_mismatch`). A planned page that was not returned is a per-page
  failure: it keeps its text-layer blocks (`ocr = false`), stays in the
  merged document's plan (`OcrPlan.missing`), and its envelope is
  `partial`. So does a returned page whose Markdown is blank when it has
  text-layer blocks: blank OCR never erases a text layer. A blank page with
  no text layer is filled with no blocks. `OcrPlanner().textless(document)` lists the pages without a
  text layer, which a run without OCR reports. One OCR call covers at most
  the gateway's `AI_MAX_OCR_PAGES`, so the deploying service refuses OCR for
  a longer PDF before any call. The OCR result is any object shaped like
  `ai_sdk_m8`'s `OcrResult`; the core makes no OCR call. The sandbox's
  `parse` and `merge` jobs run the planner.
- `doctools_m8.render_markdown(document)` (`doctools_m8.markdown`, core) —
  the document's Markdown rendition: each page opens with a
  `<!-- page N -->` line, then its blocks separated by blank lines. It is
  deterministic. Every `&`, `<` and `>` in block text is escaped as an HTML
  entity, so a document or provider can neither inject HTML nor forge a page
  marker; Markdown syntax is kept, and a renderer applies its own link
  policy.
- `doctools_m8.chunking` — `StructuralChunker`, the `Chunker` for retrieval
  chunks. A `heading` block starts a new section, unless the block before it is
  also a heading. A `table`, `list`, `code` or `caption` block never shares a
  chunk with another kind. Within a section, blocks are joined by a blank line
  and packed up to `ChunkingOptions.target_tokens`. A chunk grows up to
  `max_tokens_per_chunk` only to finish its block; otherwise it is cut at a
  line break, sentence end or whitespace. The next chunk repeats up to
  `overlap_tokens` of whole words, but never reaches back past the previous
  chunk. So every character is in exactly one chunk, or in two adjacent chunks
  when it is in an overlap; `spans(document)` returns those character spans.
  Chunk kinds follow the block kinds, so a text-layer document gives only
  `text` or `unknown` chunks. Exceeding `max_tokens_per_chunk` or `max_chunks`
  raises `ChunkingError` (`token_cap`, `chunk_cap`); nothing is truncated. The
  tokenizer is pluggable (`Tokenizer`: `version`, `count`). The default
  `EstimatingTokenizer` is a deterministic, conservative estimate that needs
  no model files. `name`, `version`, `tokenizer_version` and `config` are the
  chunker inputs of `chunk_revision`; `max_chunks` is a limit, not part of
  `config`. The sizes are the caller's, each within a fixed maximum:
  `target_tokens` ≤ 4 096, `max_tokens_per_chunk` ≤ 8 192 and
  `overlap_tokens` ≤ 1 024 (`TARGET_TOKENS_MAX`, `MAX_TOKENS_PER_CHUNK_MAX`,
  `OVERLAP_TOKENS_MAX`). A larger value is refused when `ChunkingOptions` is
  built.
- `doctools_m8.extraction` — metadata extraction planning and validation.
  `check_extraction_schema(schema)` accepts only the D-18 dialect: an object
  root whose properties are `string`, `number`, `integer`, `boolean`,
  `object` (with its own `properties`) or `array` (whose `items` is a
  primitive or an object, never another array), with `enum` (members of the
  field's type), `required`, `minimum`/`maximum`, `minLength`/`maxLength`,
  `format` (`date`, `date-time`, `uri`) and `description`; no `pattern`,
  `$ref`, `$defs` or combinator. Nodes nest at most 5 deep, the root counted
  0 as the gateway counts it; at most 200 properties counted over every
  level; at most 16 KiB (`max_schema_bytes`), measured as the gateway
  measures it: compact JSON, `ensure_ascii=False`, UTF-8 bytes. So a schema
  accepted here is never refused by a gateway on its default limits.
  `plan_extraction(document, schema, profile_key=…, schema_name=…)` returns
  an `ExtractionPlan` whose `request_fields()` build `ai_sdk_m8`'s
  `StructuredOutputRequest`. Its `input` is a JCS JSON object: the fixed
  `TASK` text and the selected blocks as `document.excerpts`, in reading
  order with their page numbers, up to `ExtractionLimits.max_input_chars`
  and `max_excerpts`. The selection is by relevance: the document's first
  block, then the blocks that best match the schema's property names,
  descriptions and string enum members (accent- and case-folded words, rarer
  words weighing more, ties in reading order). A block that does not fit
  whole is skipped, and the first one skipped is cut to the room left.
  These are the defaults of `ExtractionOptions`, which the caller may change:
  `relevance` is `rarity` (the score above), `bm25` (Okapi BM25, which also
  weighs how often a term occurs and the block's length; `bm25_k1`, 0 to 3,
  default 1.2, and `bm25_b`, 0 to 1, default 0.75, are its parameters) or
  `semantic` (cosine similarity over vectors the caller computes, see
  below); `query` is the caller's own question, up to 4 096 characters,
  which every method ranks the blocks against in place of the schema's
  texts (the schema still defines what is returned); `head_excerpts` sets
  how many first blocks are taken first (0 to 64, default 1); `overflow` is `skip` (default) or `stop`, which ends the
  selection at the first block that does not fit and cuts it. For
  `semantic`, `embedding_inputs(document, schema, options=…)` returns the
  texts to embed (the query, then the blocks after the head);
  the caller embeds them, for instance through the gateway's `embedding`
  capability, and passes the vectors in the same order as
  `plan_extraction(…, options=…, embeddings=…)`. doctools makes no call.
  Or, in one call, `await plan_extraction_async(…, embedder=…)`: the caller
  lends an `EmbeddingProvider` (built over its own gateway client, so
  doctools still holds no credential and opens no connection), and doctools
  sends it the texts 64 at a time (`batch_size`, the gateway's
  `AI_MAX_EMBED_INPUTS` default), one call after the other; the embedder's
  own errors propagate unchanged, so the caller keeps its retries. A vector
  count or dimension that does not match raises `embeddings_invalid`.
  Missing or malformed vectors raise `ExtractionError`
  (`embeddings_missing`, `embeddings_invalid`).
  Document text is only ever a JSON string value there, never part of the
  instruction. `validate_extraction(result, schema, excerpts=…)` checks the
  gateway's output again, at every level: a missing required field, a wrong
  type, an enum, bound, length or format violation, or an output over the
  limits raises `ExtractionError` (`result_rejected`); a field the schema
  does not declare, at any level, is dropped and counted
  (`ExtractionValidation.dropped_fields`). The output caps `max_string_chars`
  (4 096), `max_array_items` (100) and `max_output_bytes` (64 KiB) take the
  caller's values up to 16 384, 1 000 and 256 KiB. Each kept top-level
  field's `Provenance` (source `extractor`) names the excerpts that contain
  one of its string leaves verbatim, with that leaf as `quote`, or every
  excerpt sent when a leaf is not found verbatim. A field's value
  (`FieldValue`) is a primitive, an array or an object, nested at most four
  containers deep. The core makes no structured-output call.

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

## Docling extra

`doctools_m8.docling` (extra `docling`, optional and not deployed) provides
`DoclingParser`, a structural PDF parser behind the same `DocumentParser`
protocol. It runs Docling's layout and TableFormer models without OCR, which
stays a gateway capability. Its blocks carry the structure Docling detected
(`heading`, `list`, `table` as a Markdown table, `code`, `caption`), which
gives the chunker richer kinds than the text-layer parser's `text`. It never
drops text-layer text on a model's guess: page headers and footers, and text
inside a region the layout model called a picture, are kept as `text` blocks.
An item spanning pages becomes one block per page, cut at its provenance
charspans; charspans that leave any of its text out, or point past it, raise
`malformed`. A table spanning pages is one block on its first page, because
its Markdown is not the text its charspans index. Pages with no text keep no blocks, so the OCR planner selects them as it does
for `PdfiumParser`.

- **Format fence.** It parses `application/pdf` only. Every other declared
  media type, and any input whose bytes are not a PDF (a DOCX, XLSX or PPTX
  container included), raises `DoclingError` `unsupported_format` before
  Docling or PDFium reads it. Plain text, CSV and JSON stay with
  `PlainTextParser`. A new format needs an approved scope change that brings
  its own bounds and hostile-input tests.
- **Pinned models.** `doctools_m8/docling_models.lock.json` pins every model
  file Docling may load by Hugging Face repository, commit, size and SHA-256.
  The image fetches them at build time and verifies them. The parser verifies
  the tree again before and after loading it: a missing, altered, extra,
  linked or non-regular file raises `model_integrity` before any document is
  parsed.
- **Offline.** The parser refuses to start (`not_offline`) unless
  `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are in effect. It builds
  Docling with remote services and external plugins disabled.
- **Identity.** `config` (and so `parse_revision`) records the pipeline
  settings, every model digest, and the versions of Docling, torch, PDFium
  and the other native libraries. It never records a path.
  `python -m doctools_m8.docling config MODELS_ROOT` prints it.

No sandbox kind selects this parser yet. The C-19 `v: 1` manifest has no
parser field, and adding one needs a recorded C-19 amendment.

### Worker image target

`docker/docling.Dockerfile` builds the separate image:

```bash
docker build -f docker/docling.Dockerfile --target worker -t doctools-docling .
```

It installs `requirements/docling.txt` with `--require-hashes` (CPython 3.12,
CPU-only torch), fetches the pinned models into
`/opt/doctools-m8/docling-models` and writes
`/etc/doctools-m8/build-manifest.json`, which lists the base image, the
lock's hash, every package and every model digest.

Measured in the worker image, on CPU (x86_64), parsing a three-page PDF:

| Measure | Value |
| --- | --- |
| Image | 3.4 GB on disk, 957 MB compressed (1.9 GB of Python packages, mostly torch, and 367 MiB of models) |
| Resident memory | about 1.26 GiB at peak |
| Address space | about 2.7 GiB at peak. Loading the models fails under the sandbox's default `memory_bytes` of 2 GiB (an address-space limit) and succeeds at 4 GiB |
| Threads | 15 at peak with the image's `OMP_NUM_THREADS=1`, 26 without it. The sandbox's default `nproc` is 16 |
| Model load | 3 to 5 s, once per parser (up to 14 s with a cold page cache) |
| Parse | about 4.6 s for that document, on one torch thread |

A deployment that runs it in the sandbox needs a `memory_bytes` ceiling of at
least 5 GiB and an `nproc` ceiling of at least 32 for that kind, and keeps
`OMP_NUM_THREADS=1` (the 5 GiB floor covers every `threads` value on both
platforms; see the peaks below).

**Platforms (`T65a`).** The image builds for `linux/amd64` and
`linux/arm64` (the Raspberry Pi), each natively in CI. One lock serves both:
resolving `requirements/docling/pyproject.toml` for either platform gives the
same 108 pins and hashes, and every pin has a wheel for both (the check is in
that file). The model lock is shared. The native libraries' versions and the
architecture (`machine`: `x86_64` or `arm64`) are in `config`, so a document
gets a different `parse_revision` on each platform: their native kernels may
compute differently, and a revision never covers a parse from the other one.

**Threads (`T65a`).** `DoclingLimits.threads` is torch's intra-op thread
count: 1 by default, configurable from 1 to `DOCLING_THREADS_MAX` (4).
Docling's own threads come on top. On arm64 the parser applies 1 whatever
is asked, and logs `docling threads: 4 requested, 1 applied on aarch64`, so
one setting serves both platforms (`applied_threads`, `DoclingParser.threads`):
there, 4 threads did not always parse byte-identically to 1 (2 CI runs in
about 8 differed in the last digits of a table's box) and gained only about
1 s in 15. Every box coordinate is rounded to a hundredth of a point
(`BBOX_DECIMALS`, about 0.0035 mm), since the models compute in single
precision and the split across threads can move the last digits (both
decided 2026-12-29). Like every limit, `threads` is not part of `config`,
which holds because the fixtures parse byte-identically at 1 and twice at
4, each in a fresh process (`tests/test_docling.py`). The CI job `docling`
prints the peaks at 1 and at 4 threads on both platforms
(`tests/docker/docling_child.py peaks`): address space (`VmPeak`, what
`memory_bytes` bounds), resident memory and the most threads at once.
Measured in CI (GitHub-hosted runners, PR #32) on the four-page corpus, with
`OMP_NUM_THREADS=1`:

| Platform | `threads` | Address space | Resident | Threads at peak | Load | Parse |
| --- | --- | --- | --- | --- | --- | --- |
| x86_64 | 1 | 3039 MiB | 1301 MiB | 15 | 4.6 s | 8.6 s |
| x86_64 | 4 | 3516 MiB | 1304 MiB | 24 | 4.6 s | 5.2 s |
| arm64 | 1 | 3701 MiB | 1381 MiB | 13 | 3.9 s | 15.7 s |
| arm64 | 4 | 4271 MiB | 1373 MiB | 24 | 3.9 s | 14.7 s |

The arm64 row at 4 threads was measured before arm64 was held to one
thread; it now runs as the row at 1. Every count stays under an `nproc` of
32. A Docling sandbox kind requires a `memory_bytes` of at least 5 GiB,
whatever its `threads` (decided 2026-12-21, with `DOCLING_THREADS_MAX` kept
at 4, when the arm64 peak at 4 threads was 4271 MiB); with arm64 on one
thread, the highest peak is now 3701 MiB, which leaves more room under it.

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
envelope: the partial one when OCR is enabled and the input is a PDF of at
least one page (amendment A3), else the final one. `merge` takes the partial envelope and
`ocr.json`, with the verified OCR receipt's four fields as
`{ocr_execution}`; the receipt never enters the sandbox. `parse` records the
OCR plan as `result.json`'s `ocr_pages`: every page with OCR enabled, and
the pages without a text layer, as a report, without it. `merge` accepts `ocr.json` only as
exactly `JCS(OcrResult)` and lists the planned pages the gateway did not
return as `missing_pages`.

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
The attestation seed (`WORKER_SANDBOX_ATTESTATION_KEY_FILE`, default
`/run/secrets/sandbox_attestation_key`) is read once, through
`ai_sdk_m8.signed.load_seed_file` (`ai-sdk-m8>=0.3.2`): the supervisor
refuses to start, with a `refused` line naming the rule, on a symbolic link,
anything but a regular file, any group or other permission bit, or any size
but 32 bytes. Deploy it as `0400`, owned by the uid that reads it (media
D-25: `0400 root`); `keygen` writes `0600`.
The configuration is read from the environment
(`SANDBOX_BROKERS`, `SANDBOX_CEILING_<CAP>`, `WORKER_SANDBOX_*`,
`SANDBOX_FFPROBE_PATH`/`SANDBOX_FFPROBE_SHA256`,
`SANDBOX_BUILD_MANIFEST_FILE`, …; see `doctools_m8.sandbox.settings`). The
deploying service owns the brokers, their uids and the container.

## Provenance verifier

`doctools_m8.provenance` (extra `provenance`) verifies what the sandbox and
the AI gateway signed. It needs no seed, reads no file and never compares a
time; signatures go through `ai_sdk_m8.signed`.

- `verify_attestation(record, *, public_keys, expected_parent)` verifies one
  status record under the `m8.doctools.sandbox-attestation.v1` domain,
  requires the expected parent and `done`, and returns an `Attestation`.
- `read_parse_plan(parse, result)` checks a `parse`'s `result.json` bytes
  against their attested digest, decodes them within fixed limits and
  returns the OCR plan, from which the caller recomputes `ocr_options_hash`
  (`OcrOptions.pages` = each planned page minus one).
- `verify_document_chain(attestations, receipts, *, expected, parse_result,
  sandbox_keys, gateway_receipt_keys)` enforces the stage graph of one
  document-run attempt. That is at most one `inspect` and exactly one `parse`
  of the source with the run's `object_id` and `ocr_enabled`. When that
  `parse` published the partial envelope, it also takes one gateway receipt
  (`m8.ai.ocr-receipt.v1`) for this run, source, issuer, profile and options
  hash, and one `merge` that links the partial envelope's digest, the
  receipt's `result_sha256` and its four `ocr_execution` fields. Only `done`
  records are linked; every record must name the expected parent; invocation
  ids and ordinals are distinct and ordinals increase along the graph. When
  the run enabled OCR and the input is a PDF of at least one page, the
  attested plan must be every page (amendment A3), else `ocr_plan_incomplete`:
  a chain attested by a `0.2.0` sandbox, which planned only the pages without
  a text layer, is refused.
  `expected` is a `ChainExpectations`. The returned `VerifiedChain` carries
  the final attested output, the chain identity (invocation ids, `kid`s,
  the receipt's `execution_id`), the receipt's `ocr_execution` and each
  stage's `runtime`.

Pass each status file as its **bytes**, read as published. Only bytes go
through the size cap and the strict parse, which refuses a duplicate key, a
float or a non-finite constant (`malformed`). A mapping decoded with
`json.loads` has already kept the last of two equal keys, so a file with a
forged duplicate could pass: the decoded `{record, kid, sig}` form is for
records the caller has already verified.

Every refusal is a `ProvenanceError` whose `reason` is one of a closed set
(`REASONS`).

## Install

```bash
pip install doctools-m8
# PDF parsing
pip install "doctools-m8[pdf]"
# the parser sandbox supervisor
pip install "doctools-m8[sandbox]"
# the provenance verifier
pip install "doctools-m8[provenance]"
# the optional Docling parser (use the worker image: see "Docling extra")
pip install "doctools-m8[docling]"
```

The core package depends on Pydantic v2 only, and `media-service-m8` installs
only the core. No network, database, credential or media dependency is
carried anywhere in this package. The Docling models are fetched by the
image build script, not by the package.

## Development

```bash
pip install -e ".[test,dev,pdf,sandbox]"
ruff format --check . && ruff check .
mypy doctools_m8
bandit -r doctools_m8 --severity-level medium
pytest --cov-fail-under=100
# the sandbox under real containment (Docker; root with the D-25 capabilities)
tests/docker/run-privileged.sh
# the Docling suite in its image, with networking disabled
docker build -f docker/docling.Dockerfile --target test -t doctools-docling:test .
docker run --rm --network none doctools-docling:test pytest -o addopts= \
  tests/test_docling.py --cov --cov-config=tests/docker/docling.coveragerc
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

Apache-2.0 — see [LICENSE](https://github.com/mano8/doctools-m8/blob/main/LICENSE).
