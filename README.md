# receipt-ocr-api

The receipt-extraction pipeline as a **standalone HTTP service**: POST an
image, get `shop_name` / `subtotal` / `total` back.  No web UI, no capture
log, no camera - just the API.

This branch (`main`) keeps exactly one OCR backend: **RapidOCR on ONNX
Runtime** (CPU-only, models bundled in the wheel).  The extraction ladder is
document/lines, heuristics, arithmetic, a local contrast retry, an optional
LLM resolver, and an optional VLM fallback.

The sibling branch `remove-vlm-llm` drops the LLM and VLM rungs and answers
from traditional OCR only.  Clone this repository from:

```bash
git clone http://192.168.1.102:3000/stancheung/receipt-ocr-api.git
cd receipt-ocr-api
```

## Requirements

* Python 3.12 or newer
* [uv](https://docs.astral.sh/uv/)

## Run it

```bash
uv sync                       # creates/aligns .venv from uv.lock
./run_api.sh                  # http://127.0.0.1:8020
./run_api.sh --host 0.0.0.0   # reachable from the LAN/Tailscale
./run_api.sh --port 9000
```

On Windows use `run_api.bat` with the same flags.  Both wrappers launch
through `uv run --no-sync`, so starting the server never mutates the
environment - `uv sync` is the only step that touches it.  Direct equivalent:

```bash
uv run python -m receipt_extractor.api
```

Port **8020** so it can run beside sibling receipt services on 8000 and
8010.  The engine is preloaded and warmed at startup; the first request does
not pay the model load.  There is no authentication - the network is the
access control.

If `PYTHONPATH` is set in the shell, it can override this project's
virtualenv.  The wrappers clear it; when calling `uv run` directly, clear it
too (`env -u PYTHONPATH uv run ...` on Unix, `$env:PYTHONPATH = $null` in
PowerShell).

## Endpoints

Full reference: **[API.md](API.md)** (request shapes, response schema, gates,
every status code, client examples).  Interactive docs: `/docs`, `/redoc`,
`/openapi.json` on the running server.

| | |
|---|---|
| `GET /health` | liveness + configuration summary (`llm_enabled`, `vlm_enabled`) |
| `POST /extract` | an image -> `{fields, warnings, timings_ms}` |

`POST /extract` accepts **either**:

* multipart/form-data with an `image` file part (the usual upload), **or**
* the raw image bytes as the request body (`Content-Type: image/*` or
  `application/octet-stream`) - handy from scripts that already hold bytes.

Optional `fields` argument (multipart form field or query parameter) narrows
the extraction to a comma/space separated subset of
`shop_name, subtotal, total`; omitted means all three.

```bash
# multipart
curl -s -F "image=@receipt.png" http://127.0.0.1:8020/extract
# raw bytes
curl -s -H "Content-Type: image/png" --data-binary @receipt.png http://127.0.0.1:8020/extract
# one field only
curl -s -F "image=@receipt.png" -F "fields=total" http://127.0.0.1:8020/extract
```

Response:

```json
{
  "image": "receipt.png",
  "fields": {
    "shop_name":  {"value": "ZARA",   "confidence": 0.9,  "resolver": "heuristic"},
    "subtotal":   {"value": "284.20", "confidence": 0.84, "resolver": "heuristic"},
    "total":      {"value": "284.20", "confidence": 0.84, "resolver": "heuristic"}
  },
  "warnings": ["subtotal '284.20' supported by arithmetic: ..."],
  "timings_ms": {"image_load_ms": 15.4, "ocr_ms": 683.2, "...": 0, "total_ms": 700.1},
  "engine": "rapidocr_onnx"
}
```

Every field always carries the pipeline's best candidate **and** its
confidence; the gates (`shop_name` 0.70, money fields 0.55) are the contract
for trusting it.  A below-gate answer (e.g. `subtotal "164.12"` at `0.105`,
with a warning) is the pipeline saying *uncertain*: read the confidence, not
just the value.  A field with no candidate at all is
`"value": null, "resolver": "unresolved"`.  When the model rungs are enabled,
a recovered field may report `resolver` as `llm` or `vlm`.  Extractions are
serialised (HTTP 409 while one is running): the OCR engine is CPU-bound and
not concurrent-safe.  Uploads are capped at 20 MB.

## Configuration

Everything tunable lives in `receipt_extractor/config.py` behind
`RECEIPT_*` environment variables.  Copy `examples/env.sample` to `.env` for
session defaults (real shell variables win).  `.env` is gitignored.

Built-in defaults enable the LLM resolver (`RECEIPT_LLM_BASE_URL` defaults to
`http://fedora:8731/v1`) and the VLM fallback (`RECEIPT_VLM_BASE_URL`
defaults to `http://127.0.0.1:8900`).  To keep extraction on the local
heuristic+arithmetic path, set `RECEIPT_LLM_ENABLED=0` and
`RECEIPT_VLM_ENABLED=0` in `.env`.  `/health` reports whether each rung is
in rotation.

Measured on the reference host (i7-9750H, CPU-only): ~0.75 s per synthetic
receipt, ~1.7 s for a full-size phone photo (OCR-bound; the engine is warmed
at startup, so no request pays the model load).  The 24-image synthetic corpus
answers `shop_name` 100 % exact and `subtotal` 70.8 % exact with 100 % gate
precision (`--eval tests/receipts --no-llm --no-vlm`, 2026-11-18).

## Tests

```bash
uv run pytest tests -q
```

Fully offline: fake engines and protocol doubles, never a model.
`tests/test_api.py` covers this service's HTTP surface.  The corpus under
`tests/receipts/` is the 24-image synthetic set, for `--eval` and calibration:

```bash
uv run python -m receipt_extractor.main --eval tests/receipts --no-llm --no-vlm --report results/evaluation.json
```

## Adding a field

A data change, not a code change: list its label terms in
`receipt_extractor/vocabulary/labels.json`, then add the name to
`DEFAULT_FIELDS` in `receipt_extractor/api.py` (and its gate in
`config.ConfidenceConfig.accept_by_field` if it needs a non-default one).
