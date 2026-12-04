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
- **SystemOne / Ranker**: chooses posted transactions, dates/amounts from observed
  evidence, source/destination accounts, direction/refund and categories. Hoard Counter
  uses this route without any generative LLM configuration.
- **Optional generic LLM extraction**: `/v1/extract` remains available to other callers
  for instruction-driven JSON extraction; Hoard Counter does not use it.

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
# Set LLM_* and / or SYSTEMONE_* env variables to enable extended analysis of extracted text
docker compose up --build -d --wait
curl http://127.0.0.1:8081/health
```

## API

| Method/path | Request | Result |
| --- | --- | --- |
| `GET /health` | None; no auth | `{"status":"ok"}` |
| `GET /v1/capabilities` | Bearer auth | Configuration flags, formats, limits |
| `POST /v1/text` | Multipart `documents`, optional `force_ocr` | Page text and warnings; works without a model |
| `POST /v1/extract-candidates` | Multipart `documents`, optional `force_ocr` | Debug JSON of local candidates, source pages and warnings; works without a model |
| `POST /v1/extract` | Multipart `documents`, `instructions`, `schema`, optional `force_ocr` | Schema-validated `data`, page text and warnings |
| `POST /v1/transactions` | Multipart `documents`, `context`, `output_format`, optional `force_ocr` | SystemOne transaction list in schema-validated `data`, pages and warnings |
| `POST /v1/systemone` | Multipart `documents`, `questions`, optional `force_ocr` | Typed ranker decisions in `data`, page text and warnings |

Repeat the `documents` part for each upload, in the desired document order. Supply
`schema` as a form **string containing JSON Schema**, not a file upload or example
JSON instance. `instructions` is a form string. `force_ocr` is `true` or `false`.
File contents determine parsing; caller filenames and content types are not trusted.

`/v1/extract-candidates` runs the same local row detection used by transaction
extraction, without calling Kev or the LLM. It requires bearer authentication and
returns `{candidates: [...], pages: [...], warnings: [...]}`. Each candidate contains
`id`, `text`, `fields` (CSV columns, otherwise `{}`), `document`, `page`, and `line`.
Candidate IDs start at `candidate_0001` per document, so use `(document, id)` as the
identity. Document/page/line references are one-based; text lines count nonempty
trimmed lines, while CSV lines count records including the header. Receipts remain
one page candidate; candidates include summaries/pending rows until Kev classifies
them. The same 500-candidate limit and document processing limits apply.

PDF/image candidates must also contain a possible numeric transaction amount.
Standalone integers and decimal amounts qualify; dates, recognizable phone numbers,
street addresses, labeled identifiers, and digits embedded in words or identifiers
do not. This filter runs after row/page splitting and preserves the original source
text and line references. It is a text heuristic; ambiguous standalone numbers may
still require review. CSV rows are exempt and remain one candidate per data row.

For CSV documents whose filename contains `sanitized` (case insensitive) and whose
header includes exactly named `Date`, `Description`, and `Amount` columns, transaction
extraction reads these fields directly. Unambiguous dates are normalized to ISO
dates and amounts to positive decimal strings. Invalid or ambiguous date/amount
cells use the usual SystemOne question for that field. Description already uses CSV
text without a model question. Other transaction decisions still use SystemOne.

```sh
curl --fail-with-body http://127.0.0.1:8081/v1/extract-candidates \
  -H "Authorization: Bearer $OCR_API_KEY" \
  -F 'documents=@statement.pdf'
```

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

Transaction extraction sends Kev `POST http://SYSTEMONE_IP:SYSTEMONE_PORT/v1/systemone`
with JSON `{model, state, questions}` and optional bearer `SYSTEMONE_API_KEY`.
Complete request examples (including the exact question instructions) are in
[`examples/kev-account.request.json`](examples/kev-account.request.json) for the
once-per-document account choice and
[`examples/kev-candidate.request.json`](examples/kev-candidate.request.json) for
classifying one candidate. Candidate batches repeat the six questions using each
candidate's ID prefix and share only the source pages for candidates in that batch,
plus context and the chosen account. Source pages are included once per batch;
smaller retry batches include only their own candidates' pages. Account identification
uses all document pages and only account context (no categories, rules, or currency
lists). Local date choices can use the document's statement year.

Provider failures include bounded diagnostics in `error.details`, independent of
`DEBUG_MODE`: HTTP status, request IDs when available, response body, byte count,
and a truncation flag. Response bodies are capped at 8 KiB after credential
redaction. Binary bodies are omitted. The human-readable `error.message` stays
concise. Account/candidate failures also identify the document and decision stage.
Background job status and result responses preserve these per-file details, so
Hoard Counter exposes them in the browser Network tab under `files[].error.details`
in its import review response; the UI displays only the short message.

## Development and verification

Failed background submissions can be retried with
`POST /v1/transaction-jobs/{submission_id}/retry` before acknowledgment. It returns
202 with the status envelope, queues failed files from retained originals and
reuses successful runs. Failed run IDs change; the submission ID stays the same.
Expired, acknowledged or restart-lost submissions need a fresh upload. Retention
remains 24 hours from submission creation.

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

Document imports can optionally select one financial account for every file in an upload.
The selected account is sent as context.account_id and OCR Processor skips the Kev
account-identification question. Without a selected account, Kev receives the original
document filename alongside account choices and document text. Update both Hoard Counter
and OCR Processor together for this behavior.
