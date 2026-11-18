"""HTTP API: POST a receipt image, get the extracted fields back.

    ./run_api.sh                       # http://127.0.0.1:8020
    ./run_api.sh --host 0.0.0.0        # reachable from the LAN/Tailscale
    ./run_api.sh --port 9000

Endpoints:

    GET  /health     liveness + configuration summary
    POST /extract    an image -> {fields, warnings, timings_ms}

``POST /extract`` accepts either

* multipart/form-data with an ``image`` file part (the usual upload), or
* the raw image bytes as the request body (``Content-Type: image/*`` or
  ``application/octet-stream``), for clients that already hold the bytes.

The optional ``fields`` argument narrows the extraction to a comma/space
separated subset of the service's fields (a multipart form field or a query
parameter).  Extraction runs are serialised with a non-blocking lock
(HTTP 409 while busy): the OCR engine is CPU-bound and not concurrent-safe.

The escalation ladder (contrast retry -> LLM resolver -> VLM fallback) is part
of the shared pipeline and stays available through the usual env switches.
This service's ``.env`` ships with the model rungs off, so a response is fast,
deterministic and needs no other service; flip ``RECEIPT_LLM_ENABLED`` /
``RECEIPT_VLM_ENABLED`` to add them back.

The engine is preloaded and warmed on a generated page at startup, so the
first real request does not pay the model load.
"""

from __future__ import annotations

import argparse
import logging
import re
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.openapi.utils import get_openapi
from PIL import Image, ImageDraw, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

# starlette's UploadFile is what request.form() actually hands back; fastapi's
# re-export drifted from it in newer versions, so import the real class.
from starlette.datastructures import UploadFile

from .config import PipelineConfig
from .pipeline import ReceiptPipeline

logger = logging.getLogger("receipt_extractor.api")

# The fields this service extracts "for now".  The pipeline itself supports
# more (they are data, in vocabulary/labels.json) - widening this tuple is the
# whole change needed to expose another one.
DEFAULT_FIELDS = ("shop_name", "subtotal", "total")
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


# ---------------------------------------------------------------------------
# documented schemas (the response shapes are also what the handlers return)
# ---------------------------------------------------------------------------

class FieldValue(BaseModel):
    """One extracted field, with the evidence needed to trust it."""

    value: str | None = Field(
        None,
        description="The chosen value, normalised (money as plain decimals, e.g. "
        "\"284.20\"). null when no candidate was found at all.",
        examples=["284.20"],
    )
    confidence: float = Field(
        ...,
        description="0..1. Compare against the field's gate (shop_name 0.70, "
        "subtotal/total 0.55): below the gate the pipeline is saying *uncertain*.",
        examples=[0.842],
    )
    resolver: str = Field(
        ...,
        description="Which rung produced the answer: `heuristic` (OCR + arithmetic, "
        "no model), `llm` (resolver picked a token id), `vlm` (vision fallback, "
        "only if the answer was found in the OCR text), or `unresolved` (no candidate).",
        examples=["heuristic"],
    )


class ExtractResponse(BaseModel):
    image: str | None = Field(
        None,
        description="Filename echoed from the upload; null for a raw-body request.",
        examples=["receipt.png"],
    )
    fields: dict[str, FieldValue] = Field(
        ...,
        description="One entry per requested field, in the order requested.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Human-readable notes from the pipeline: arithmetic support or its "
        "absence, label mismatches, skipped escalation rungs, rejected values.",
    )
    timings_ms: dict[str, float] = Field(
        default_factory=dict,
        description="Per-stage wall time (image_load_ms, ocr_ms, line_grouping_ms, "
        "markdown_ms, arithmetic_ms, candidate_extraction_ms, total_ms, plus llm_ms / "
        "vlm_ms when those rungs ran).",
    )
    engine: str = Field(..., description="OCR backend that read the image.", examples=["rapidocr_onnx"])


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    engine: str = Field(..., examples=["rapidocr_onnx"])
    warm: bool = Field(
        ...,
        description="True once the OCR engine has been loaded and exercised. The "
        "server warms itself at startup, so this is normally true.",
    )
    llm_enabled: bool = Field(..., description="Is the LLM resolver rung in rotation?")
    vlm_enabled: bool = Field(..., description="Is the VLM fallback rung in rotation?")


class ErrorResponse(BaseModel):
    detail: str = Field(..., examples=["empty upload"])


_EXTRACT_DESCRIPTION = """\
Read a receipt image and return `shop_name`, `subtotal` and `total`.

**Two request shapes are accepted:**

1. `multipart/form-data` with an `image` **file** part (it needs a filename;
   the optional `fields` form field narrows the extraction).
2. The raw image bytes as the body (`Content-Type: image/*` or
   `application/octet-stream`; use the `fields` query parameter instead).

Extractions are serialised: a request that arrives while another is running
gets `409`. Uploads are capped at 20 MB.
"""


def _install_openapi(app: FastAPI) -> None:
    """Describe the dual-shape ``/extract`` body that FastAPI cannot infer.

    The handler takes a raw ``Request`` because it accepts either multipart or
    raw image bytes; FastAPI therefore generates *no* request body at all.
    Patching the schema keeps ``/docs`` and code generators accurate without
    changing runtime behaviour.
    """

    def openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        # ErrorResponse is only referenced from patched responses, so FastAPI
        # has not emitted it; register it or every $ref above would dangle.
        schema.setdefault("components", {}).setdefault("schemas", {})[
            "ErrorResponse"
        ] = ErrorResponse.model_json_schema()
        extract = schema["paths"]["/extract"]["post"]
        extract["summary"] = "Extract receipt fields from an image"
        extract["description"] = _EXTRACT_DESCRIPTION
        extract["operationId"] = "extractReceipt"
        extract["parameters"] = [
            {
                "name": "fields",
                "in": "query",
                "required": False,
                "description": "Raw-body requests only: comma/space separated subset of "
                "`shop_name,subtotal,total` (default: all three). Lowercase.",
                "schema": {
                    "type": "string",
                    "default": ",".join(DEFAULT_FIELDS),
                    "examples": ["total", "subtotal,total"],
                },
            }
        ]
        extract["requestBody"] = {
            "required": True,
            "description": "The receipt image, as a multipart file part or as raw bytes.",
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["image"],
                        "properties": {
                            "image": {
                                "type": "string",
                                "format": "binary",
                                "description": "The receipt image file "
                                f"({', '.join(sorted(ALLOWED_SUFFIXES))}).",
                            },
                            "fields": {
                                "type": "string",
                                "description": "Comma/space separated subset of "
                                "`shop_name,subtotal,total` (default: all three). Lowercase.",
                            },
                        },
                    }
                },
                "image/png": {"schema": {"type": "string", "format": "binary"}},
                "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                "image/webp": {"schema": {"type": "string", "format": "binary"}},
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
            },
        }
        extract["responses"] = {
            "200": {
                "description": "The extracted fields",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ExtractResponse"}}
                },
            },
            "400": {
                "description": "Bad request: empty upload, unsupported image type or "
                "field, unreadable image.",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
            "409": {
                "description": "Another extraction is already running (the engine is "
                "CPU-bound and serialised). Retry shortly.",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
            "413": {
                "description": "Image exceeds 20 MB.",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
            "500": {
                "description": "Unexpected extraction failure (details in `detail`).",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
        }
        app.openapi_schema = schema
        return schema

    app.openapi = openapi  # type: ignore[method-assign]


def _parse_fields(raw: str) -> tuple[str, ...]:
    """A comma/space separated subset of DEFAULT_FIELDS; empty means all of them."""
    names = [n for n in re.split(r"[,\s]+", (raw or "").strip()) if n]
    if not names:
        return DEFAULT_FIELDS
    ordered: list[str] = []
    for name in names:
        if name not in DEFAULT_FIELDS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported field: {name!r} (supported: "
                + ", ".join(DEFAULT_FIELDS) + ")",
            )
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def _warmup_image() -> Image.Image:
    """A generated page with text on it: warms detection *and* recognition."""
    image = Image.new("RGB", (320, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 24), "SUBTOTAL", fill="black")
    draw.text((200, 24), "284.20", fill="black")
    draw.text((24, 60), "TOTAL", fill="black")
    draw.text((200, 60), "284.20", fill="black")
    return image


def create_app(pipeline: ReceiptPipeline | None = None) -> FastAPI:
    """Build the API app.

    ``pipeline`` is injectable so tests can drive the HTTP surface offline
    with a fake engine; production leaves it out and gets the real,
    env-configured pipeline with a lazily built RapidOCR engine.
    """
    shared = pipeline or ReceiptPipeline(config=PipelineConfig.from_env())
    extraction_lock = threading.Lock()
    state = {"warm": False}

    def _warm_engine() -> None:
        try:
            engine = shared.engine
            load = getattr(engine, "load", None)
            if callable(load):
                load()
            engine.recognize(_warmup_image())
            state["warm"] = True
            logger.info("engine warmed: %s", getattr(engine, "name", "engine"))
        except Exception:  # noqa: BLE001 - the service still starts
            logger.exception("engine warmup failed; the first request pays the load")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # a real server warms the engine; a test double stays untouched
        if pipeline is None:
            await run_in_threadpool(_warm_engine)
        yield

    app = FastAPI(
        title="receipt-ocr-api",
        version="0.1.0",
        description="Receipt OCR as an HTTP service: POST an image, get "
        "shop_name / subtotal / total back. RapidOCR on ONNX Runtime, CPU-only.",
        lifespan=lifespan,
    )
    _install_openapi(app)

    @app.get("/health", response_model=HealthResponse)
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": shared.config.ocr.engine,
            "warm": state["warm"],
            "llm_enabled": shared.config.llm.enabled,
            "vlm_enabled": shared.config.vlm.enabled,
        }

    @app.post("/extract", response_model=ExtractResponse)
    async def extract(request: Request) -> dict[str, Any]:
        content_type = (request.headers.get("content-type") or "").lower()
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("image")
            if not isinstance(upload, UploadFile):
                raise HTTPException(
                    status_code=400,
                    detail="multipart body needs an 'image' file part",
                )
            fields_value = form.get("fields")
            fields_raw = fields_value if isinstance(fields_value, str) else ""
            filename = Path(upload.filename or "").name
            content = await upload.read(MAX_UPLOAD_BYTES + 1)
        else:
            fields_raw = request.query_params.get("fields", "")
            filename = ""
            content = await request.body()
        requested = _parse_fields(fields_raw)
        if not content:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
            )
        if filename:
            suffix = Path(filename).suffix.lower()
            if suffix and suffix not in ALLOWED_SUFFIXES:
                raise HTTPException(
                    status_code=400,
                    detail=f"unsupported image type {suffix}; expected one of "
                    + ", ".join(sorted(ALLOWED_SUFFIXES)),
                )
        if not extraction_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="another extraction is running")
        try:
            return await run_in_threadpool(_run, content, filename, requested)
        finally:
            extraction_lock.release()

    def _run(content: bytes, filename: str, fields: tuple[str, ...]) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower() if filename else ".img"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            tmp.write(content)
            tmp.close()
            result = shared.run(Path(tmp.name), fields=fields)
            return {
                "image": filename or None,
                "fields": {
                    name: {
                        "value": result.fields.get(name),
                        "confidence": round(result.confidence.get(name, 0.0), 3),
                        "resolver": result.resolver.get(name, "unresolved"),
                    }
                    for name in fields
                },
                "warnings": list(result.warnings),
                "timings_ms": {k: round(v, 1) for k, v in result.timings.items()},
                "engine": result.ocr.engine if result.ocr else shared.config.ocr.engine,
            }
        except UnidentifiedImageError as exc:
            # the reason is the same for every unreadable file; the exception's
            # str() carries the temp path, which a client has no use for
            raise HTTPException(
                status_code=400, detail=f"unreadable image: {exc.__class__.__name__}"
            ) from exc
        except (ValueError, OSError) as exc:
            # OSError: truncated / corrupt image data that PIL only rejects while
            # decoding (a 500 would blame the server for a client's bad upload)
            raise HTTPException(status_code=400, detail=f"unreadable image: {exc}") from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced to clients on purpose
            logger.exception("extraction failed")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            try:
                Path(tmp.name).unlink(missing_ok=True)
            except OSError:
                pass

    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="receipt_extractor.api",
        description="Receipt OCR API: POST an image, get shop_name/subtotal/total.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="0.0.0.0 to expose on the LAN/Tailscale (default 127.0.0.1)",
    )
    # 8020, not 8000/8010: this service runs beside receipt-ocr-rapid and
    # receipt-ocr-indra on the same box.
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args(argv)
    import uvicorn

    uvicorn.run("receipt_extractor.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
