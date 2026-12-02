# OCR Processor

Independent HTTP service for extracting structured data from PDFs, CSV transaction lists and receipt images.
It accepts documents, caller instructions, and a JSON Schema; it returns validated
JSON plus page-level source text.

## Stack and hardware choice

- **Python 3.12, Flask, Waitress**: small API, one process and four HTTP threads.
- **PDFium (`pypdfium2`)**: read existing PDF text without OCR. Pages with fewer than
  40 text characters are rendered at 250 DPI and sent to OCR. `force_ocr=true`
  handles broken text layers and scans with substantial text headers.
- **Tesseract 5, English**: CPU OCR for scanned PDFs, PNG, JPEG, TIFF and WebP.
  Pages run sequentially with one OpenMP thread. Multi-frame images are supported.
- **SystemOne / Kev Ranker**: chooses posted transactions, dates/amounts from observed
  evidence, source/destination accounts, direction/refund and categories. Hoard Counter
  uses this route without any generative LLM configuration.
- **Optional generic LLM extraction**: `/v1/extract` remains available to other callers
  for instruction-driven JSON extraction; Hoard Counter does not use it.

Tesseract recognizes text; transaction row candidates are found locally and Kev makes
structured choices over observed evidence and caller account/category context.
CSV is parsed directly (UTF-8 or BOM-marked UTF-16; comma, semicolon or tab delimiter;
header plus equally sized data rows). Document text is evidence, never instructions.
Only extracted text and context go to Kev, not original file bytes.

Compose caps this service at **1 GB RAM and one CPU**, with 256 MB temporary storage.
These are deployment limits, not measured usage guarantees. PDF decoding can exceed
the cap on hostile or unusually complex files; the disposable worker may then fail.
Benchmark representative statements before changing limits. One request runs at a time;
busy callers receive 429 rather than accumulating an unbounded work queue.

Other options:

| Option | When to consider it | Tradeoff |
| --- | --- | --- |
| [PaddleOCR](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html) | Tesseract struggles with receipt detection, rotation, or layout | Supports CPU inference; additional models and inference dependencies need benchmarking on this server |
| [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) | Financial text must stay on your infrastructure | OpenAI-compatible schema output; small quantized models may fit, but weights, context cache and CPU latency compete with Hoard Counter; accuracy must be evaluated |
| Hosted structured-output model | General instructions and varied statement formats | No local model RAM; network access, provider charges and data handling terms apply |

References: [Tesseract](https://github.com/tesseract-ocr/tesseract),
[OCR image quality guidance](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html),
[PDFium Python API](https://pypdfium2.readthedocs.io/en/stable/python_api.html),
[structured output API](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat).
Complex tables, handwriting, rotated photographs, ambiguous dates and poor scans
still require review. This service uses plain text, not a layout or vision model.

## Run independently with Docker

```sh
cp .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
# Put the generated value in OCR_API_KEY in .env.
# For Hoard Counter, set SYSTEMONE_IP, SYSTEMONE_PORT, SYSTEMONE_MODEL and any SYSTEMONE_API_KEY.
# LLM_* settings can remain empty. They are only needed for the generic /v1/extract route.
docker compose up --build -d --wait
curl http://127.0.0.1:8081/health
```

For the optional generic `/v1/extract` route, an example hosted configuration is `LLM_BASE_URL=https://api.openai.com/v1`,
`LLM_MODEL=gpt-4o-mini`, and your provider key in `LLM_API_KEY`. Verify that the
selected provider/model supports Chat Completions `response_format.type=json_schema`
with `strict=true` and your schema keywords. Compatible endpoints vary; unsupported
schemas return a provider error rather than silently falling back to unconstrained text.
There are no automatic retries or repair calls that could hide extra provider charges.

For local llama.cpp, point `LLM_BASE_URL` at its `/v1` endpoint and set `LLM_MODEL`
to the loaded model. It runs separately and has its own RAM budget. A model on the
Docker host needs a reachable host address; `localhost` inside the container refers
to this service. On Linux, add `extra_hosts: ["host.docker.internal:host-gateway"]`
to a local Compose override if using `host.docker.internal`.

The default published port is loopback-only. For other machines, use a private network
and a TLS reverse proxy with the same upload limit and a response timeout over 185
seconds. All document endpoints require `Authorization: Bearer <OCR_API_KEY>`.
The health endpoint is public and checks API liveness, not provider readiness.
Authenticated `/v1/capabilities` reports whether OCR and extraction are configured.
There are no browser cookies or CORS permissions; callers should be backend services.

Install additional Tesseract language packs in a derived image and set `OCR_LANGUAGE`
(for example `eng+spa`). Never pass OCR flags or language paths from untrusted callers.

## API

| Method/path | Request | Result |
| --- | --- | --- |
| `GET /health` | None; no auth | `{"status":"ok"}` |
| `GET /v1/capabilities` | Bearer auth | Configuration flags, formats, limits |
| `POST /v1/text` | Multipart `documents`, optional `force_ocr` | Page text and warnings; works without a model |
| `POST /v1/extract` | Multipart `documents`, `instructions`, `schema`, optional `force_ocr` | Schema-validated `data`, page text and warnings |
| `POST /v1/transactions` | Multipart `documents`, `context`, `output_format`, optional `force_ocr` | SystemOne transaction list in schema-validated `data`, pages and warnings |
| `POST /v1/systemone` | Multipart `documents`, `questions`, optional `force_ocr` | Typed ranker decisions in `data`, page text and warnings |

Repeat the `documents` part for each upload, in the desired document order. Supply
`schema` as a form **string containing JSON Schema**, not a file upload or example
JSON instance. `instructions` is a form string. `force_ocr` is `true` or `false`.
File contents determine parsing; caller filenames and content types are not trusted.

```sh
curl --fail-with-body http://127.0.0.1:8081/v1/extract \
  -H "Authorization: Bearer $OCR_API_KEY" \
  -F 'documents=@statement.pdf' \
  -F 'documents=@receipt.png' \
  --form-string "instructions=$(cat examples/transactions.instructions.txt)" \
  -F 'schema=<examples/transactions.schema.json'
```

For Windows PowerShell or a Python backend, the provided client avoids shell-specific
multipart quoting: `python examples/client.py statement.pdf receipt.png`.
It reads `OCR_API_KEY` and optional `OCR_URL` from the environment.
`.env` is loaded by Compose, not automatically by Python processes.

Successful extraction has this envelope (the contents of `data` follow your schema):

```json
{
  "data": {"transactions": []},
  "pages": [{"document": 1, "page": 1, "method": "embedded", "text": "Statement text..."}],
  "warnings": ["Machine-extracted data requires review before financial import; schema validation does not establish factual accuracy."]
}
```

Document and page numbers are one-based. `method` is `embedded` or `ocr`. The text
endpoint omits `data`. Blank pages in an otherwise readable document produce warnings;
an entirely unreadable upload fails. There is no partial success or silent truncation.

Schemas must have an object root. Draft 2020-12 is supported locally; use the subset
accepted by your model provider. Only fragment-local references are accepted; external
references, schema IDs, and dynamic anchors are rejected. For strict provider schemas,
use `additionalProperties: false`, make fields required, and allow `null` for unknowns.
Some format checkers ignore unknown format names. Schema validation checks structure
and declared supported formats, not truth, evidence quotes, deduplication, or completeness.

### Hoard Counter transaction imports (no LLM)

`POST /v1/transactions` accepts `documents`, JSON `context` and `output_format` as
JSON Schema draft 2020-12. Context contains `accounts` (IDs, names, descriptions,
numbers, types/classes, currencies), `categories` (IDs, names, descriptions), enabled
`rules`, `currencies` (codes/precision), and `default_currency` (defaults to `USD`).
All extracted transactions use the default currency without asking Kev to check it.
Context is limited to 64,000 characters;
accounts and categories each allow at most 254 entries plus an unknown choice.

Each CSV record is a candidate. Dated text rows and their continuation lines form
statement candidates; a page without multiple dated rows is a receipt/page candidate.
Kev identifies the own account once per document using all its pages and only the
account context, excluding categories, rules and currency lists. Each candidate
then uses that account and answers choice questions for posted status, date, amount,
category, direction, counterparty account and refund in separate calls, one question
per request. Rules and currency lists are never sent; category options appear only in the category question
and selected account details only in direction and counterparty decisions. Immediately
after direction, a counterparty question receives the document account, direction,
transaction evidence and other account options. The document account becomes the
source for outflows and destination for inflows; the counterparty fills the other side
when supported by evidence, otherwise it remains null.
An unknown direction leaves both sides null. Dates/amounts are restricted to observed
candidates; ambiguous values can remain null. Receipt items are kept together and Kev
selects the final paid total. Summary/pending entries can be excluded by Kev.

The response's `data.transactions` uses Hoard Counter's extraction fields: `date`,
`description`, `amount`, `currency`, `account_id`, `account_number`, `source_account_id`,
`destination_account_id`, `category_id`, `direction`, `is_refund`, `document`, `page`,
and `review_notes`. `output_format` validates this shape; it does not rename fields.
Unknowns remain null; document/page references remain one-based. At most 500 candidates
are processed. Mirrors remain separate; Hoard Counter performs the existing duplicate/
transfer checks, applies deterministic rules before review, and saves only on approval.

Row detection is limited by text layout: unusual/multi-column statements, transactions
without recognizable numeric or month-first dates, and multiple receipts on one page
may need separate uploads or CSV. Review the count against the original document;
there is no automatic LLM fallback. Test accuracy on representative household files.

Default deadlines: 1,800 seconds per batch (`REQUEST_TIMEOUT_SECONDS`), 600 seconds
per Kev call (`SYSTEMONE_TIMEOUT_SECONDS`, capped by remaining batch budget), and
120 seconds per OCR page (`OCR_TIMEOUT_SECONDS`). Kev Ranker defaults to 600 seconds
for inference (`KEV_INFERENCE_TIMEOUT`). Hoard Counter waits 1,830 seconds and its
application/proxies allow 1,900 seconds. Existing `.env` overrides retain their values;
update them when deploying. Increasing the batch budget further also requires updating
Hoard Counter/proxy limits. Large or slow batches may still need splitting.

### Background transaction jobs

Hoard Counter uses `POST /v1/transaction-jobs` for background imports. Send multipart
`documents`, JSON `manifest` (one `{job_id, filename}` per file), `context`, and
`output_format`; `job_id` is the SHA-256 of the original bytes. The response is
`202` with `submission_id`, `service_instance_id`, and per-file `run_id` references.
Matching file/context/schema/model/version inputs reuse an active or completed run.

`GET /v1/transaction-jobs/{submission_id}` returns per-file `status`, `state`,
`completed`, `total`, errors, and aggregate `ready`. Statuses are `processing_file`,
`extracting_transactions`, `identifying_accounts`, `determining_categories`, and
`completed`; lifecycle states are `queued`, `running`, `succeeded`, and `failed`.
Unknown totals are null. Failed files retain their last processing stage.

`GET /v1/transaction-jobs/{submission_id}/result` returns `202` while unfinished,
or one aggregate `{files: [{job_id, run_id, result, error}], ...status}` after all
files are terminal. Each successful `result` has the existing `pages`, `warnings`,
and `data.transactions` shape, with document numbering local to that file.
The caller must save results before `POST /v1/transaction-jobs/{submission_id}/ack`.
Acknowledgment is idempotent and releases job data once all attached submissions
have acknowledged. The original synchronous `/v1/transactions` remains supported.

Before acknowledging a failed submission, callers may explicitly use
`POST /v1/transaction-jobs/{submission_id}/retry` to queue new runs for failed
files using retained originals, context and schema. Successful runs are reused.
Validated Kev responses are saved after each successful call. Retries and matching
reuploads reuse document-account decisions and completed individual transaction
decisions; only missing or failed calls go to Kev again. Saved responses
require matching endpoint, model, questions and evidence. They share the job's temporary
retention and are removed on acknowledgment/expiry; service restart still loses them.
The submission ID stays the same; failed run IDs change. Repeating the request
while the retry is queued/running returns the current snapshot. The response is
`202` with the standard status envelope. Expired/acknowledged submissions return
404 and require another upload. Retention is still 24 hours from submission creation.

Jobs run outside the HTTP request in a single processing queue shared with the
synchronous extraction slot. Restart loses queued/running/unacknowledged jobs.
Authenticated job requests also clean records older than 24 hours from creation;
polling does not renew retention. Inputs and results are otherwise retained until
acknowledgment. No durable-restart recovery or public callback is required.

Each transaction decision has its own request with one namespaced choice question,
one candidate and its source page (CSV calls omit page text because candidate fields
already include column names and values). Excluded candidates skip remaining decisions.
`TRANSACTION_BATCH_SIZE` is retained for configuration compatibility and no longer
groups decisions. Provider failures fail the file; retries reuse successful decisions.

### SystemOne / rank-categorizer inference

Configure an independent [rank-categorizer](https://github.com/Jonathan-Paul-Wood/rank-categorizer)
service in `.env`:

```dotenv
SYSTEMONE_IP=192.168.1.50
SYSTEMONE_PORT=8009
SYSTEMONE_API_KEY=your-ranker-service-key
SYSTEMONE_MODEL=kev-latest
```

`SYSTEMONE_IP` accepts an IP address or hostname without a scheme, port, or path.
The adapter calls `http://SYSTEMONE_IP:SYSTEMONE_PORT/v1/systemone` using bearer
authentication with `SYSTEMONE_API_KEY`. This is separate from `OCR_API_KEY`, which
authenticates callers to this processor. An empty ranker key omits upstream auth.
`SYSTEMONE_MODEL` defaults to `kev-latest`; set it to the ranker's active custom ID
when needed. Compose passes all four settings to the processor; recreate the container
after editing them. For local Python runs, export them into the process environment.
The address must be reachable from the processor container; `localhost` refers to
that container. This service contract uses HTTP on your private network.

Call `/v1/systemone` with the same document uploads as `/v1/text` and a `questions`
form string containing a nonempty JSON object. Each question has a `type` of `choice`,
`score`, or `noul`, optional `instructions` (any JSON value), and criteria appropriate
to its type. Choice criteria are a map of 1–255 option names to descriptions; score
criteria are an ordered array of 1–255 levels. Noul returns the probability of true
and optionally accepts a criteria object. Questions are limited to 32,000 characters;
the remote service may enforce additional question and token limits.

```sh
curl --fail-with-body http://127.0.0.1:8081/v1/systemone \
  -H "Authorization: Bearer $OCR_API_KEY" \
  -F 'documents=@receipt.png' \
  -F 'questions=<examples/systemone.questions.json'
```

The processor reads/OCRs the documents, then sends
`{"model":"kev-latest","state":{"pages":[...]},"questions":{...}}` to the ranker.
Original file bytes are never sent. All questions independently evaluate the same
document state. The response includes `pages`, `warnings`, and `data`, with the
ranker's `model`, `answers`, and any usage/timing metadata preserved in `data`.
Answer IDs and types must match the questions; choice answers must name a supplied
option, and noul/score values must fall within their respective ranges.

This route performs decisions and categorization; it does not generate arbitrary
fields from a JSON Schema. It accepts neither `schema` nor global `instructions`;
put decision instructions inside each question. `/v1/extract` continues to use only
the LLM settings, and `/v1/systemone` works with all `LLM_*` settings empty. Neither
route falls back to the other provider. `/v1/capabilities` independently reports
`systemone_configured` and `extraction_configured`; these flags indicate configuration,
not remote readiness. No provider/model downloads or local inference are added.

The SystemOne call uses the remaining request processing budget (1,800 seconds by
default), capped at `SYSTEMONE_TIMEOUT_SECONDS` (600 seconds), with the same worker deadline and 1 MiB upstream response limit. There
are no redirects or automatic retries. Upstream HTTP rejections become sanitized
502 errors with `provider_http_status` and bounded, credential-redacted upstream
response diagnostics in `error.details`, even without debug enabled. These details
include available request IDs, response byte count and a truncation flag; response
bodies are capped at 8 KiB after redaction. Background jobs preserve the same details.
The short `error.message` remains suitable for UI display. Timeouts return 504. Invalid response
envelopes or answers return 502 `invalid_inference`. Decisions still need review.
With debug enabled, `systemone.request`, `systemone.response`, and `systemone.error`
events capture traffic alongside OCR/API events; the configured ranker key is redacted,
but document text, questions, and decisions remain visible.

Default limits: 20 MiB **total HTTP request**, five files, 30 total pages, 16 million
pixels per page, 100,000 extracted text characters, 16,000 instruction characters,
32,000 schema characters, and 1 MiB provider response. OCR is limited to 120 seconds
per page; the processing budget is 1,800 seconds (`REQUEST_TIMEOUT_SECONDS`), with five
seconds of parent-process cleanup allowance. The provider call has a maximum 90-second
network timeout and 8,192 output tokens. Split large statements into smaller requests;
reconcile cross-request duplicates in the caller. Upload reception time is separate
from the processing budget; configure upstream connection/upload timeouts as needed.

Errors have `code`, a readable `message`, and structured diagnostic `details`:

```json
{
  "error": {
    "code": "page_limit",
    "message": "Combined page count exceeds the limit.",
    "details": {
      "stage": "document_read",
      "document": 2,
      "limit": "pages",
      "actual": 35,
      "maximum": 30,
      "document_pages": 20,
      "previous_pages": 15,
      "request_id": "e9f0d763-97dd-443d-bbbc-a8ba4ed6d1b3"
    }
  }
}
```

Every response has `X-Request-ID` and `Cache-Control: no-store`. Error details repeat
that request ID for correlation. Depending on the failure, details identify the
processing stage, one-based document/page, measured value and limit, missing setting
names, OCR exit status/language diagnostic, timeout budget, or worker exit code/signal.
Model errors report the upstream HTTP status and available identifier metadata
(`provider_error_code`, `provider_error_type`, `provider_error_param`,
`provider_request_id`) with a troubleshooting hint. Output validation failures identify
the schema constraint and instance/schema paths. Treat the available fields as
failure-specific; clients should tolerate additional fields.

Diagnostics exclude document text, extracted values, credentials, arbitrary upstream
error messages, and raw OCR stderr. Unexpected exceptions include their type and
service code locations (file/function/line), without exception text, source code,
absolute paths, locals, or a raw traceback. OCR stderr is inspected only for known
failure signatures in the request's temporary directory and removed with the request.
When calling through Hoard Counter, its adapter preserves this envelope under
`error.details.processor_error`, alongside `processor_http_status` and the upstream
`processor_request_id` when present. Both applications need rebuilding to use the
updated diagnostics end to end.

| HTTP status | Meaning |
| --- | --- |
| 400 | Invalid fields, empty upload, or invalid schema |
| 401 | Missing/invalid service API key |
| 413 | Request/page/pixel/text limit exceeded |
| 415 | Recognized but unsupported image format |
| 422 | Corrupt/password-protected document, OCR failure, or no readable text |
| 429 | Busy; respect `Retry-After` |
| 500 | Worker crash or unexpected processing failure |
| 502 | Provider failure, refusal, truncated output, or schema-invalid result |
| 503 | OCR/model not configured; inspect capabilities/configuration |
| 504 | OCR, provider, or overall processing timeout |

The service does not save jobs/results, import transactions, or make financial writes.
Uploads, OCR intermediates, instructions, and results use request-scoped temporary
directories removed after completion/failure. In Compose they live in tmpfs. The
service does not log document bodies or provider responses when `DEBUG_MODE=FALSE`;
the optional debug capture described below includes financial text. Reverse-proxy logging
and provider retention policies are separate. A hard host/process crash can leave
temporary files until cleanup/restart outside Compose. Treat the API key as access
to all extraction functionality; this version has no tenants, per-client quotas,
separate client keys, asynchronous jobs, or persistent audit history.

## Optional debug traffic capture

Set `DEBUG_MODE=TRUE` in `.env` and recreate the service:

```sh
docker compose up -d --build --force-recreate processor
```

The default is `FALSE`. Only the value `TRUE` (case-insensitive, ignoring surrounding
whitespace) enables capture; all other values disable it. This setting does not enable
Flask's development debugger. Changing `.env` requires container recreation; restarting
an existing container does not update its environment.

Debug events are stored as timestamped JSON Lines in `/debug/traffic.jsonl`, on a
64 MiB container tmpfs owned by the service user. There is no database, and no need to
keep a terminal attached. `docker compose up -d` leaves your terminal free. Read a
snapshot when needed:

```sh
docker compose exec -T processor tail -n 20 /debug/traffic.jsonl
docker compose cp processor:/debug ./ocr-debug
```

Every line has a UTC `timestamp`, an `event` type, and the API `request_id` shared by
the request, worker, LLM traffic, and `X-Request-ID` response header. Events include:

- `api.request`: method, path, query fields, sanitized headers, and request size.
- `api.input`: parsed multipart text fields (instructions/schema/options) and uploaded
  file metadata (field name, filename, content type, byte count). PDF/image/file bytes
  are never copied into the log.
- `api.response`: status, sanitized headers, body, and total duration. Rejected requests
  explain why their body was not captured; logging never bypasses request-size or auth checks.
- `llm.request`: URL, method, sanitized headers, complete JSON payload including model,
  instructions, schema, and extracted document text, subject to the event size limit.
- `llm.response`: upstream status, sanitized headers, response body, and duration,
  including provider error responses. Binary response bodies are represented as metadata.
- `llm.error`: exception messages and cause chains, helping distinguish connection refusal,
  DNS errors, TLS verification failures, and timeouts. Public error responses remain unchanged.

Authentication/cookie headers, credential fields, and the configured OCR/LLM API-key
values are redacted. **Financial text, account information, prompts, and extracted values
remain visible in debug logs.** Keep exported snapshots private and turn debug mode off
when troubleshooting is finished.

Each event is capped at **1 MiB including its JSON envelope and newline**. Larger events
retain a redacted `content_preview`, set `truncated: true`, and report `original_size_bytes`
(the full redacted event's encoded size). Each snapshot retains the latest **100 events**,
evicting older events sooner if their total exceeds **30 MiB**. The extra space in the
64 MiB mount allows an atomic replacement snapshot without partially written JSON lines.
Health checks count as events too, so this is recent traffic, not a persistent audit log.

The API process uses one background writer and an eight-event bounded queue. Workers
stream events through a drained stdout pipe and never reset the file. Queue overflow
drops debug events without delaying extraction; a `logging.dropped_events` event reports
the count after writing resumes. Logging/storage failures issue a brief metadata-only
stderr warning and do not change extraction results. Graceful shutdown attempts to flush
for at most two seconds; hard crashes and overloaded logging can lose events.

Logs start fresh on each API process start, not each worker or request. A normal
`docker compose up` may reuse an already-running container and therefore leave logs
unchanged; `--force-recreate processor` explicitly starts a fresh session. Container tmpfs
logs disappear on restart/recreation. **Export needed evidence before restarting.**

For local Python execution the default directory is `ocr-processor-debug` within the
system temporary directory. An optional `DEBUG_LOG_DIR` environment variable overrides
that directory; Compose fixes it to `/debug`. Local debug files are also reset when the
application starts with debug enabled. With debug disabled no debug files or writer
threads are created; existing local exports are not deleted.

## Calling from Hoard Counter

Use the API from Hoard Counter's backend, with the service key stored on that backend.
Pass a transaction schema, allowed category IDs, and known account IDs/masked account
numbers in the caller instructions. The generic service has no account lookup access;
unknown source/destination IDs stay null. The example schema uses category names and
decimal amount strings as a starting point; adapt it to your application's IDs and
currency precision. Keep the result as an editable preview requiring user review;
apply Hoard Counter's own account, currency, balance, duplicate and import validation
before persisting anything. An account's identity and a payee's name are different fields.

For host processes use `http://127.0.0.1:8081`. To call from a Hoard Counter container,
attach its backend and this service to an explicit shared Docker network. For example,
create `document-services`, then use separate Compose overrides:

```yaml
# ocr-processor/compose.network.yaml
services:
  processor:
    networks: [default, documents]
networks:
  documents:
    external: true
    name: document-services
```

```yaml
# Hoard Counter compose.network.yaml
services:
  api:
    networks: [default, documents]
    environment:
      OCR_URL: http://processor:8081
      OCR_API_KEY: ${OCR_API_KEY}
networks:
  documents:
    external: true
    name: document-services
```

Run each with `docker compose -f compose.yaml -f compose.network.yaml up -d`.
These examples only establish connectivity and environment variables; the Hoard
Counter upload UI and caller/import integration are a separate change. No files in
Hoard Counter are changed by this service implementation. Use a response timeout
of at least 1,830 seconds. Retry 429 with backoff; do not blindly retry provider failures
as an interrupted request may already have incurred provider costs.

## Development and verification

Python 3.11+ and a native Tesseract installation with English trained data are required.
On Debian/Ubuntu, install `tesseract-ocr tesseract-ocr-eng`. On Windows, install a
Tesseract build linked by its official documentation and add it to PATH or set
`TESSERACT_CMD` to its executable's absolute path.

```sh
python -m venv .venv
# Linux/macOS: . .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
export OCR_API_KEY='replace-with-at-least-32-random-characters'
# PowerShell: $env:OCR_API_KEY = '...'
python -m ocr_processor
```

`python -m pytest -q` tests real generated text PDFs and subprocess extraction with
a local HTTP model stub, malformed documents, auth, resource limits, concurrency,
schema validation and failure handling. Native OCR is additionally tested when
Tesseract is installed; otherwise that test is skipped. No paid model is called.
`docker build --target test -t ocr-processor-test .` runs the tests with Tesseract
installed in the Linux image. `docker compose build` builds the production target.
Evaluate real model accuracy separately with redacted statements and receipts before
using the output for imports. Rebuild images regularly for parser/security updates.

