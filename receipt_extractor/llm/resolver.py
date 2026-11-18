"""LLM resolver.

The LLM is a *resolver*, never a source of truth:

    LLM answer: {"subtotal_token_ids": [38]}
    application: value = tokens[38].value_text

so it cannot hallucinate a value that is not on the receipt.  Structured
output is requested via ``response_format`` (llama.cpp / OpenAI-compatible
``json_schema``), with graceful degradation to ``json_object`` and finally to
plain-text JSON extraction for servers that support neither.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..config import LLMConfig
from ..document.lines import Document
from . import schema as schema_mod


class ResolverError(RuntimeError):
    pass


@dataclass
class FieldResolution:
    field: str
    value: str | None
    token_ids: list[int]
    confidence: float
    declared_confidence: float | None = None
    value_kind: str = "money"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "value": self.value,
            "token_ids": list(self.token_ids),
            "confidence": round(self.confidence, 4),
            "declared_confidence": self.declared_confidence,
            "value_kind": self.value_kind,
            "note": self.note,
        }


@dataclass
class LLMResolution:
    fields: dict[str, FieldResolution] = field(default_factory=dict)
    raw_response: str = ""
    model: str = ""
    latency_ms: float = 0.0
    response_format: str = "none"
    error: str | None = None
    prompt_chars: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "latency_ms": round(self.latency_ms, 1),
            "response_format": self.response_format,
            "prompt_chars": self.prompt_chars,
            "error": self.error,
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "raw_response": self.raw_response,
        }


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ResolverError("empty response")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(text)
    if not match:
        raise ResolverError(f"no JSON object in response: {text[:200]}")
    return json.loads(match.group(0))


class LLMResolver:
    """OpenAI-compatible chat client used as a token-id resolver."""

    name = "llm"

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._availability: bool | None = None
        self._consecutive_failures = 0
        self.disabled_reason: str | None = None
        self.last_failure: str | None = None

    # -- availability --------------------------------------------------------
    def available(self, force: bool = False) -> bool:
        if self._availability is not None and not force:
            return self._availability
        if not self.config.enabled:
            self._availability = False
            self.disabled_reason = "disabled by configuration"
            return False
        if self._consecutive_failures >= self.config.max_consecutive_failures:
            # circuit breaker: a slow/dead server must not stall every receipt
            self._availability = False
            if self.disabled_reason is None:
                self.disabled_reason = (
                    f"{self._consecutive_failures} consecutive failures, last: "
                    f"{self.last_failure}"
                )
            return False
        try:
            request = urllib.request.Request(
                f"{self.config.base_url}/models",
                headers=self._headers(),
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                self._availability = response.status == 200
        except Exception:
            self._availability = False
        return self._availability

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    # -- main entry ---------------------------------------------------------
    def resolve(
        self,
        document: Document,
        fields: Iterable[str],
        *,
        candidates: dict[str, list[Any]] | None = None,
        analysis: Any | None = None,
        field_kinds: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> LLMResolution:
        fields = list(fields)
        user_prompt = schema_mod.build_user_prompt(
            document,
            fields,
            candidates=candidates,
            analysis=analysis,
            max_lines=self.config.max_lines,
        )
        started = time.perf_counter()
        resolution = LLMResolution(model=self.config.model, prompt_chars=len(user_prompt))

        payload: dict[str, Any] | None = None
        last_error: str | None = None
        attempts = (
            [("json_schema", "json_schema"), ("json_object", "json_object"), ("none", None)]
            if self.config.use_json_schema
            else [("none", None)]
        )
        for label, response_format in attempts:
            try:
                raw = self._chat(user_prompt, fields, response_format, timeout_s=timeout_s)
                resolution.response_format = label
                resolution.raw_response = raw
                payload = _extract_json(raw)
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300]
                last_error = f"HTTP {exc.code}: {detail!r}"
                # Only a rejection of the response_format is worth retrying in a
                # simpler mode.  A timeout means the server is slow, not that the
                # format is unsupported - retrying would just burn 3x the budget.
                if b"response_format" not in detail and b"json_schema" not in detail:
                    break
                continue
            except Exception as exc:  # timeout, connection reset, bad JSON
                last_error = f"{type(exc).__name__}: {exc}"
                break

        resolution.latency_ms = (time.perf_counter() - started) * 1000.0
        if payload is None:
            resolution.error = last_error or "resolver failed"
            self._consecutive_failures += 1
            self.last_failure = resolution.error
            return resolution
        self._consecutive_failures = 0
        self.disabled_reason = None

        parsed = schema_mod.parse_token_id_payload(payload, fields)
        field_kinds = field_kinds or {}
        known_ids = set(document.tokens_by_id)
        for name in fields:
            entry = parsed.get(name, {})
            token_ids = [tid for tid in entry.get("token_ids", []) if tid in known_ids]
            dropped = [tid for tid in entry.get("token_ids", []) if tid not in known_ids]
            note_parts = []
            if dropped:
                note_parts.append(f"dropped unknown token ids {dropped}")
            value: str | None = None
            confidence = 0.0
            if token_ids:
                value, confidence = self._value_from_tokens(document, token_ids, field_kinds.get(name, "money"))
                if value is None:
                    note_parts.append("selected tokens did not yield a value")
            else:
                note_parts.append("no tokens selected")
            declared = entry.get("declared_confidence")
            if declared is not None:
                confidence = min(confidence, max(0.0, min(1.0, declared))) if value else 0.0
            resolution.fields[name] = FieldResolution(
                field=name,
                value=value,
                token_ids=token_ids,
                confidence=confidence,
                declared_confidence=declared,
                value_kind=field_kinds.get(name, "money"),
                note="; ".join(note_parts),
            )
        return resolution

    # -- internals ----------------------------------------------------------
    def _value_from_tokens(
        self,
        document: Document,
        token_ids: list[int],
        kind: str,
    ) -> tuple[str | None, float]:
        """Look the value up in the OCR result - never take it from the model."""
        tokens = [document.token(tid) for tid in token_ids]
        tokens = [t for t in tokens if t is not None]
        if not tokens:
            return None, 0.0
        mean_ocr_confidence = sum(t.confidence for t in tokens) / len(tokens)
        ordered = sorted(tokens, key=lambda t: (t.line_index, t.x1))
        if kind == "merchant":
            value = " ".join(t.normalized for t in ordered).strip()
            return (value or None), min(0.95, mean_ocr_confidence)
        # money-ish: the value must actually parse as money
        for token in ordered:
            if token.money is not None:
                return token.value_text, min(0.98, mean_ocr_confidence)
        return None, 0.0

    def _chat(
        self,
        user_prompt: str,
        fields: list[str],
        response_format: str | None,
        timeout_s: float | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": schema_mod.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "stream": False,
        }
        if self.config.disable_thinking:
            # Qwen-style chat templates honour this; servers that do not know the
            # key ignore it.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "receipt_resolution",
                    "strict": True,
                    "schema": schema_mod.build_response_schema(fields),
                },
            }
        elif response_format == "json_object":
            body["response_format"] = {"type": "json_object"}

        request = urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        effective_timeout = timeout_s if timeout_s and timeout_s > 0 else self.config.timeout_s
        with urllib.request.urlopen(request, timeout=effective_timeout) as response:
            raw_bytes = response.read()
        data = json.loads(raw_bytes.decode("utf-8", "replace"))
        choices = data.get("choices") or []
        if not choices:
            raise ResolverError(f"no choices in response: {str(data)[:200]}")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        finish_reason = choices[0].get("finish_reason")
        if not content.strip():
            reasoning = message.get("reasoning_content") or ""
            raise ResolverError(
                "empty content"
                f" (finish_reason={finish_reason}, reasoning_chars={len(reasoning)}, "
                f"max_tokens={self.config.max_tokens})"
            )
        return content
