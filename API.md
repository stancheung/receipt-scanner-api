# receipt-ocr-api — HTTP API reference

Base URL: `http://127.0.0.1:8020` (the port is a `--port` flag; `--host 0.0.0.0`
exposes it on the LAN/Tailscale).

Two endpoints: `POST /extract` (the product) and `GET /health` (a probe).
Interactive docs are served at **`/docs`** (Swagger UI), **`/redoc`**, and the
raw schema at **`/openapi.json`** — the schema documents the dual request body
described below, so code generators work from it.

| | |
|---|---|
| Transport | HTTP/1.1, JSON responses (`application/json`, UTF-8) |
| Auth | **none** — the network is the access control (do not expose to the open internet) |
| Concurrency | one extraction at a time; a second concurrent request gets `409` |
| Max upload | 20 MB |
| Startup | the OCR engine is loaded and warmed before the first request; readiness = `/health` returning `200` |

---

## `POST /extract`

Read a receipt image and return `shop_name`, `subtotal` and `total`.

### Request

The body may be **either** shape:

**1. Multipart form (`multipart/form-data`)**

| Part | Type | Required | Notes |
|---|---|---|---|
| `image` | file | **yes** | The receipt image. It must be a *file* part (i.e. carry a filename); a plain text field named `image` is rejected. Weakness — see below. |
| `fields` | text | no | Comma/space separated subset of `shop_name,subtotal,total`. Default: all three. **Lowercase only.** |

**2. Raw image bytes (no multipart)**

Send the file as the whole body with any content type — `image/png`,
`image/jpeg`, `image/webp`, `application/octet-stream`, etc. The content type is
not validated (the bytes are); use the query parameter for field selection.

| Query | Type | Required | Notes |
|---|---|---|---|
| `fields` | string | no | Same grammar as above, e.g. `?fields=total`. Applies to raw-body requests only. |

Supported image formats: `.png .jpg .jpeg .webp .bmp .tif .tiff` (validated by
filename suffix on multipart uploads, by content for raw bodies). EXIF
orientation is honoured.

```bash
# 1. multipart — the usual upload
curl -s -F "image=@receipt.png" http://127.0.0.1:8020/extract

# 2. raw body
curl -s -H "Content-Type: image/png" --data-binary @receipt.png \
     http://127.0.0.1:8020/extract

# 3. only one field
curl -s -F "image=@receipt.png" -F "fields=total" http://127.0.0.1:8020/extract

# 4. a subset via query (raw body)
curl -s -H "Content-Type: image/jpeg" --data-binary @receipt.jpg \
     "http://127.0.0.1:8020/extract?fields=subtotal,total"
```

### Response `200`

```json
{
  "image": "receipt.png",
  "fields": {
    "shop_name": {"value": "ZARA",   "confidence": 0.9,   "resolver": "heuristic"},
    "subtotal":  {"value": "284.20", "confidence": 0.842, "resolver": "heuristic"},
    "total":     {"value": "284.20", "confidence": 0.98,  "resolver": "heuristic"}
  },
  "warnings": [
    "subtotal '284.20' supported by arithmetic: sum of items: 199.00 + 85.00 + 0.20 = 284.20; value repeated 4x on the receipt"
  ],
  "timings_ms": {
    "image_load_ms": 32.3, "ocr_ms": 1662.3, "line_grouping_ms": 1.6,
    "markdown_ms": 0.2, "arithmetic_ms": 0.9, "candidate_extraction_ms": 4.6,
    "total_ms": 1702.0
  },
  "engine": "rapidocr_onnx"
}
```

*(The example above is the real response for the bundled ZARA photo.)*

| Field | Type | Meaning |
|---|---|---|
| `image` | string \| null | Filename echoed from the multipart upload; `null` for a raw-body request. |
| `fields` | object | One entry per **requested** field, in the requested order. Unknown names are rejected, never silently ignored. |
| `fields.<name>.value` | string \| null | The chosen value. Money is normalised to plain decimals (`"284.20"`, no currency symbol or thousands separator). `null` when no candidate existed at all. |
| `fields.<name>.confidence` | number | `0..1`. **Read this against the field's gate** — see below. |
| `fields.<name>.resolver` | string | Which rung answered: `heuristic` \| `llm` \| `vlm` \| `unresolved`. |
| `warnings` | string[] | Pipeline notes: arithmetic support (or its absence), label/semantics mismatches, skipped or failed escalation rungs, rejected values. Not errors — the request still succeeded. |
| `timings_ms` | object | Per-stage wall time; `total_ms` is their sum. `llm_ms`/`vlm_ms` appear only when those rungs ran. |
| `engine` | string | OCR backend that read the image (`rapidocr_onnx`). |

### The confidence gates — how to read `value`

A value is **always** returned with its confidence; the gate is the contract for
trusting it (same thresholds as the parent project, validated on its corpus):

| Field | Gate | Above the gate | Below the gate |
|---|---|---|---|
| `shop_name` | **0.70** | answered locally, no model | uncertain |
| `subtotal` | **0.55** | answered locally, no model | uncertain |
| `total` | **0.55** | answered locally, no model | uncertain |

- **Above the gate** → the pipeline answered from OCR + arithmetic alone
  (`resolver: "heuristic"`), which is the fast path (~0.75 s).
- **Below the gate** → the value is the *best candidate*, not a confident
  answer. It is still returned so you can see what the pipeline saw, with a
  `warning` explaining why. Treat it as "uncertain".

```json
"subtotal": {"value": "164.12", "confidence": 0.105, "resolver": "heuristic"}
```
```json
"warnings": [
  "subtotal: best heuristic candidate came from a different label (total) with confidence 0.10",
  "subtotal '164.12' has no arithmetic support (no item sum matches it)"
]
```

- **No candidate at all** (a blank page, or OCR found nothing) → `value: null`,
  `confidence: 0.0`, `resolver: "unresolved"`, and usually no warning.
- `resolver: "llm"` / `"vlm"` only appear if those rungs are enabled
  (`RECEIPT_LLM_ENABLED` / `RECEIPT_VLM_ENABLED`); both are **off** in the
  shipped `.env`, so a stock deployment answers `heuristic` or `unresolved`.

### Errors

All errors are `{"detail": "<human readable message>"}`.

| Status | `detail` (observed) | Cause |
|---|---|---|
| `400` | `empty upload` | Zero-byte body. |
| `400` | `multipart body needs an 'image' file part` | No `image` part, or the bytes were sent as a plain form field instead of a file. |
| `400` | `unsupported image type .txt; expected one of .bmp, .jpeg, .jpg, .png, .tif, .tiff, .webp` | Filename suffix not in the allow-list (multipart only). |
| `400` | `unreadable image: UnidentifiedImageError` | Body is not a decodable image (also: `application/x-www-form-urlencoded` bodies fall in the raw branch and land here). |
| `400` | `unreadable image: image file is truncated` | Valid header, corrupt/truncated pixel data. |
| `400` | `unsupported field: 'tax' (supported: shop_name, subtotal, total)` | Unknown or wrongly-cased field name. |
| `409` | `another extraction is running` | A concurrent extraction holds the engine. Retry after it finishes. |
| `413` | `image exceeds 20 MB` | Body larger than the cap. |
| `405` | `Method Not Allowed` | e.g. `GET /extract`. |
| `500` | `<ExceptionType>: <message>` | Genuine server-side failure (logged with a traceback). |

### Serialisation (`409`)

The OCR engine is CPU-bound and not concurrency-safe, so extractions are
serialised with a non-blocking lock. Three simultaneous requests against the
same server produced:

```
(0, 409, 'another extraction is running')
(1, 409, 'another extraction is running')
(2, 200, 'ok')
```

Clients should treat `409` as *retryable* (back off ~1 s; a receipt takes
~0.7–1.7 s). If you need throughput, run several server processes on different
ports rather than expecting this one to parallelise.

### Timing

Measured on the reference host (i7-9750H, CPU-only, engine already warm):

| Input | End-to-end |
|---|---|
| 24-image synthetic corpus (mean) | ~0.70 s |
| full-size phone photo (2400×3201) | ~1.7 s |
| small synthetic page | ~0.4–0.75 s |

---

## `GET /health`

Liveness and configuration summary. `200` means the process is answering; check
`warm` to know whether the OCR engine has been loaded and exercised (the server
warms itself at startup, so this is normally `true` within a few seconds).

```json
{"status": "ok", "engine": "rapidocr_onnx", "warm": true,
 "llm_enabled": false, "vlm_enabled": false}
```

| Field | Type | Meaning |
|---|---|---|
| `status` | string | Always `"ok"` when the process answers. |
| `engine` | string | Configured OCR backend. |
| `warm` | boolean | `false` until the model has been loaded and run once; the first request is slower while `false`. |
| `llm_enabled` | boolean | Is the LLM resolver rung in rotation? |
| `vlm_enabled` | boolean | Is the VLM fallback rung in rotation? |

Any other path or method returns the FastAPI defaults (`404 Not Found`,
`405 Method Not Allowed`) in the same `{"detail": ...}` shape.

---

## Client examples

**Python (httpx)**

```python
import httpx

with open("receipt.png", "rb") as fh:
    r = httpx.post("http://127.0.0.1:8020/extract",
                   files={"image": ("receipt.png", fh, "image/png")},
                   timeout=120)
r.raise_for_status()
data = r.json()

GATES = {"shop_name": 0.70, "subtotal": 0.55, "total": 0.55}
for name, field in data["fields"].items():
    if field["value"] is None:
        print(f"{name}: not found")
    elif field["confidence"] >= GATES[name]:
        print(f"{name}: {field['value']}  (confident)")
    else:
        print(f"{name}: {field['value']}? (uncertain, {field['confidence']:.2f})")
```

**PowerShell**

```powershell
$form = @{ image = Get-Item .\receipt.png }
Invoke-RestMethod -Uri http://127.0.0.1:8020/extract -Method Post -Form $form
```

**Node (fetch, raw body)**

```js
const fs = require("node:fs");
const res = await fetch("http://127.0.0.1:8020/extract?fields=total", {
  method: "POST",
  headers: { "Content-Type": "image/png" },
  body: fs.readFileSync("receipt.png"),
});
const { fields } = await res.json();   // fields.total.value / .confidence
```

---

## Configuration that changes responses

Environment variables (or a `.env` in the repo root; real shell variables win).
Full list in `examples/env.sample`.

| Variable | Default | Effect on the API |
|---|---|---|
| `RECEIPT_LLM_ENABLED` | `0` in this service | `1` puts the token-id resolver in rotation; uncertain fields may come back with `resolver: "llm"`. Needs a reachable `RECEIPT_LLM_BASE_URL`. |
| `RECEIPT_VLM_ENABLED` | `0` in this service | `1` adds the vision fallback; answers survive only if they are found in the OCR text. |
| `RECEIPT_TIME_BUDGET` | `10` | Seconds per extraction; escalation rungs are skipped (with a warning) once it is spent. |
| `RECEIPT_RAPID_MAX_EDGE` | `1200` | Pre-scale cap; boxes are mapped back to original coordinates, so the schema does not change — only accuracy/speed. |
| `RECEIPT_RAPID_INTRA_THREADS` | `6` | ONNX Runtime intra-op threads (the host's physical cores). |
| `RECEIPT_PREPROCESS_RETRY` | `1` | Contrast retry on washed-out frames (a second local read; never calls a model). |

Host caveat: this machine's `PYTHONPATH` points at another virtualenv — start
the service through `run_api.sh` / `run_api.bat`, or clear it when calling
`uv run` directly.

---

## Limits and non-goals

- **Fields are fixed for now** at `shop_name`, `subtotal`, `total` (adding one
  is a data change: label terms in `vocabulary/labels.json`, then the name in
  `DEFAULT_FIELDS`; see the README).
- **No authentication, no rate limiting, no TLS** — network-level access control
  only.
- **One image per request**; no batching and no async/job API. `409` is the
  backpressure signal.
- **JSON only**; no markdown/table variant of the page. The pipeline can produce
  one (`ocr_markdown`) but this API does not expose it.
- **RapidOCR is the only backend**, by design — the indra/paddle engines live in
  `D:\receipt-ocr-indra`.
