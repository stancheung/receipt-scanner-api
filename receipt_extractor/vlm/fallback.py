"""Final fallback: the vision-language model service.

Kept deliberately outside the main pipeline (``fallback_vlm/`` at the project
root plus this thin client) so that the expensive VLM is only reachable as a
last resort, exactly as in the plan's escalation diagram.

Two service styles are supported (``RECEIPT_VLM_STYLE``):

* ``xiaomi`` - the Xiaomi-OCR protocol (default ``http://127.0.0.1:8900``, and
  what ``fallback_vlm/glm_server.py` also speaks): ``POST /ocr`` multipart
  ``image`` -> {"json"/"raw": {...}}, health via ``GET /health``.
* ``openai`` - any OpenAI-compatible chat endpoint with a vision model, e.g.
  llama-server serving GLM-OCR directly (``RECEIPT_VLM_BASE_URL=http://...:8732/v1``).
  We build our own extraction prompt (same field list), send the image base64
  as an ``image_url`` data part and parse JSON out of the reply; structured
  output is requested when supported and degrades gracefully.

Whatever the style, answers stay gated by ``verified_against_ocr`` upstream -
the demotion rule lives in the pipeline, not here, so it cannot be bypassed by
choosing a different backend.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..config import VLMConfig

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

# Fields whose answer must be a bare decimal amount.  The VLM is a chat model
# reading a receipt in its own language: without an explicit contract it will
# happily return the *label* it sees (a Chinese receipt yields "小计"/"总计")
# or a currency-decorated string.  ``_coerce_value`` is the hard guard; the
# prompt is the soft one.
MONEY_KINDS = {"money", "amount"}

# A number, optionally with thousands separators and a currency symbol/prefix.
# Deliberately conservative: it must contain at least one digit and must not
# contain CJK or letters once the currency decoration is stripped.
_CURRENCY_STRIP_RE = re.compile(
    r"(?i)(rmb|cny|usd|eur|gbp|jpy|hkd|rp|idr|thb|vnd|inr|sgd|aud|cad|chf|krw|"
    r"[$€£¥₩₹₽]|元|人民币|美元|欧元|日元)"
)
_AMOUNT_RE = re.compile(r"^-?\d{1,3}(?:[,\s]\d{3})*(?:\.\d+)?$|^-?\d+(?:\.\d+)?$")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _coerce_value(value: Any, kind: str) -> str | None:
    """Return a usable string for ``value``, or ``None`` to reject it.

    For money fields the answer must parse as a plain amount: a label ("小计"),
    a sentence, or any other non-numeric text is rejected outright rather than
    being passed downstream where ``verified_against_ocr`` could mistake the
    label *being on the receipt* for the value being correct.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        text = f"{value:.2f}" if isinstance(value, float) else str(value)
        return text if kind not in MONEY_KINDS else _normalise_amount(text)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if kind not in MONEY_KINDS:
        return text
    return _normalise_amount(text)


def _normalise_amount(text: str) -> str | None:
    """Validate/decorate-free a money answer.  ``None`` == reject."""
    cleaned = text.strip()
    if _CJK_RE.search(cleaned):
        # "小计", "总计" ... a label, not an amount.  Never accept CJK in a
        # money value even if digits appear inside it.
        return None
    cleaned = _CURRENCY_STRIP_RE.sub("", cleaned).strip()
    cleaned = cleaned.rstrip("元").strip()
    cleaned = cleaned.replace(",", "").replace(" ", "")
    # strip a trailing label-ish tail only if what remains is a clean number
    if not _AMOUNT_RE.match(cleaned):
        return None
    try:
        return f"{float(cleaned):.2f}"
    except ValueError:
        return None


@dataclass
class VLMResult:
    fields: dict[str, str] = field(default_factory=dict)
    raw: str = ""
    parsed: dict[str, Any] | None = None
    latency_ms: float = 0.0
    error: str | None = None
    verified: dict[str, bool] = field(default_factory=dict)
    # answers dropped by kind validation (e.g. a Chinese label returned for a
    # money field) - surfaced for diagnostics, never used as a value
    rejected: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fields": self.fields,
            "verified_against_ocr": self.verified,
            "rejected": self.rejected,
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
            "raw": self.raw,
        }


def _multipart(field_name: str, filename: str, content: bytes, content_type: str) -> tuple[bytes, str]:
    boundary = f"----receipt{uuid.uuid4().hex}"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + content + tail, boundary


class VLMFallback:
    """HTTP client for a VLM OCR service (``xiaomi`` or ``openai`` style)."""

    name = "vlm"

    def __init__(self, config: VLMConfig | None = None) -> None:
        self.config = config or VLMConfig()
        self._availability: bool | None = None

    # -- availability --------------------------------------------------------
    def available(self, force: bool = False) -> bool:
        if self._availability is not None and not force:
            return self._availability
        if not self.config.enabled:
            self._availability = False
            return False
        try:
            if self.config.style == "openai":
                request = urllib.request.Request(
                    f"{self.config.base_url}/models", headers=self._auth_headers()
                )
            else:
                request = urllib.request.Request(f"{self.config.base_url}/health")
            with urllib.request.urlopen(request, timeout=5) as response:
                self._availability = response.status == 200
        except Exception:
            self._availability = False
        return self._availability

    # -- main entry ----------------------------------------------------------
    def extract(
        self,
        image_path: str | Path,
        fields: Iterable[str],
        timeout_s: float | None = None,
        field_kinds: dict[str, str] | None = None,
    ) -> VLMResult:
        path = Path(image_path)
        if self.config.style in ("openai", "openai_chat"):
            return self._extract_openai(path, list(fields), timeout_s, field_kinds or {})
        return self._extract_xiaomi(path, list(fields), timeout_s, field_kinds or {})

    # -- xiaomi protocol (/health + POST /ocr multipart) --------------------
    def _extract_xiaomi(
        self,
        path: Path,
        fields: list[str],
        timeout_s: float | None,
        field_kinds: dict[str, str] | None = None,
    ) -> VLMResult:
        kinds = field_kinds or {}
        started = time.perf_counter()
        result = VLMResult()
        try:
            content = path.read_bytes()
        except OSError as exc:
            result.error = f"cannot read image: {exc}"
            return result
        content_type = mimetypes.guess_type(path.name)[0] or "image/png"
        body, boundary = _multipart("image", path.name, content, content_type)
        request = urllib.request.Request(
            f"{self.config.base_url}{self.config.endpoint}",
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        try:
            effective_timeout = timeout_s if timeout_s and timeout_s > 0 else self.config.timeout_s
            with urllib.request.urlopen(request, timeout=effective_timeout) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            result.error = f"HTTP {exc.code}: {exc.read()[:300]!r}"
            result.latency_ms = (time.perf_counter() - started) * 1000.0
            return result
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            result.latency_ms = (time.perf_counter() - started) * 1000.0
            return result

        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.raw = json.dumps(payload, ensure_ascii=False)[:4000]
        parsed = payload.get("json")
        if not isinstance(parsed, dict):
            # the service sometimes returns the JSON as a string
            candidate = payload.get("raw") or payload.get("pretty") or ""
            try:
                parsed = json.loads(candidate)
            except Exception:
                parsed = None
        result.parsed = parsed if isinstance(parsed, dict) else None
        if result.parsed is None:
            result.error = "VLM response was not JSON"
            return result
        for name in fields:
            value = result.parsed.get(name)
            if value is None:
                continue
            coerced = _coerce_value(value, kinds.get(name, ""))
            if coerced is None:
                result.rejected[name] = str(value)[:80]
                continue
            result.fields[name] = coerced
        return result

    # -- openai-compatible chat vision ---------------------------------------
    PROMPT_TEMPLATE = (
        "Extract key information from this receipt image.\n"
        "Answer ONLY with a JSON object containing these keys "
        "(empty string when absent): {keys}.\n"
        "Rules for every key listed as MONEY: return the numeric amount only - "
        "digits and a decimal point, no currency symbol, no thousands separator, "
        "no label or word, no explanation. Copy the amount as printed, in the "
        "receipt's own currency.\n"
        "Example shape: {example}"
    )

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _extract_openai(
        self,
        path: Path,
        fields: list[str],
        timeout_s: float | None,
        field_kinds: dict[str, str] | None = None,
    ) -> VLMResult:
        kinds = field_kinds or {}
        started = time.perf_counter()
        result = VLMResult()
        try:
            content = path.read_bytes()
        except OSError as exc:
            result.error = f"cannot read image: {exc}"
            return result
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        data_url = f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"
        # Show a *real* amount in the example for money fields: an example of
        # "" taught the model that any string (including a label) was fine.
        prompt = self.PROMPT_TEMPLATE.format(
            keys=", ".join(
                f'"{f}"' + (" (MONEY)" if kinds.get(f) in MONEY_KINDS else "")
                for f in fields
            ),
            example=json.dumps(
                {
                    f: ("12.34" if kinds.get(f) in MONEY_KINDS else "STORE NAME")
                    for f in fields
                },
                ensure_ascii=False,
            ),
        )
        schema_fields = {f: {"type": "string"} for f in fields}
        attempts: list[tuple[str, dict[str, Any] | None]] = [
            ("none", None),
        ]
        if self.config.use_json_schema:
            attempts.insert(0, ("json_schema", {
                "type": "json_schema",
                "json_schema": {
                    "name": "receipt_fields",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": schema_fields,
                        "required": fields,
                        "additionalProperties": False,
                    },
                },
            }))
            attempts.insert(1, ("json_object", {"type": "json_object"}))

        last_error: str | None = None
        text: str | None = None
        effective_timeout = timeout_s if timeout_s and timeout_s > 0 else self.config.timeout_s
        for label, response_format in attempts:
            body: dict[str, Any] = {
                "model": self.config.model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "stream": False,
            }
            if response_format is not None:
                body["response_format"] = response_format
            request = urllib.request.Request(
                f"{self.config.base_url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers=self._auth_headers(),
                method="POST",
            )
            attempt_started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=effective_timeout) as response:
                    data = json.loads(response.read().decode("utf-8", "replace"))
                choices = data.get("choices") or []
                message = (choices[0].get("message") or {}) if choices else {}
                text = (message.get("content") or "")
                finish_reason = choices[0].get("finish_reason") if choices else None
                attempt_ms = (time.perf_counter() - attempt_started) * 1000.0
                if not text.strip():
                    # An empty completion means "this format/server combo failed".
                    # Retry the simpler mode only when it came back fast; a slow
                    # one already burned budget - re-trying would triple the cost
                    # (same policy the LLM resolver documents).
                    last_error = (
                        f"empty completion (finish_reason={finish_reason}, "
                        f"attempt_ms={round(attempt_ms)})"
                    )
                    if attempt_ms < 3000:
                        continue
                    break
                result.raw = text[:4000]
                parsed = _parse_reply_json(text)
                if parsed is None:
                    last_error = "reply contained no JSON object"
                    if attempt_ms < 3000:
                        continue
                    break
                result.parsed = parsed
                for name in fields:
                    value = parsed.get(name)
                    if value is None:
                        continue
                    coerced = _coerce_value(value, kinds.get(name, ""))
                    if coerced is None:
                        result.rejected[name] = str(value)[:80]
                        continue
                    result.fields[name] = coerced
                result.latency_ms = (time.perf_counter() - started) * 1000.0
                return result
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300]
                last_error = f"HTTP {exc.code}: {detail!r}"
                # only format rejections justify degrading to the next attempt
                if b"response_format" not in detail and b"json_schema" not in detail:
                    break
                continue
            except Exception as exc:  # timeout, reset...
                last_error = f"{type(exc).__name__}: {exc}"
                break

        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.error = last_error or "VLM call failed"
        return result


def _parse_reply_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    # strip markdown fences some chat models wrap JSON in
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    match = _JSON_BLOCK_RE.search(text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None
