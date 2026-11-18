"""The pipeline: OCR -> document -> heuristics -> (retry) -> (LLM) -> (VLM) -> JSON.

Escalation ladder (plan sections 13/14), cheapest rung first:

                  OCR
                   |
                document  (lines / geometry)
                   |
              heuristics + arithmetic
                   |
          +--------+---------+
     confident            uncertain
          |                  |
        result          contrast retry (CLAHE on washed-out frames)
                             |
                        gates cleared?
                      +------+------+
                 cleared      still uncertain
                      |             |
                    result    small LLM (token-id resolver)
                                    |
                            +-------+--------+
                       confident          uncertain
                            |                |
                          result         VLM fallback

The retry rung is local, deterministic and cheaper than the LLM leg, and unlike
the token-id resolver it can recover text the first read never produced.

Everything is instrumented: timings, tokens, candidates, per-field resolver and
confidence all end up in the result JSON, plus ``attempts`` (which reads ran and
which one answered).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable

from .config import PipelineConfig, load_vocabulary
from .document.lines import Document, build_document
from .document.markdown import render_markdown
from .extraction import arithmetic as arith
from .extraction.candidates import (
    Candidate,
    FieldSpec,
    default_field_specs,
    generate_candidates,
    semantic_mismatch,
)
from .extraction.money import LabelIndex
from .llm.resolver import LLMResolver
from .ocr.engine import OCREngineError, get_engine, load_image
from .ocr.types import OCRResult
from .vlm.fallback import VLMFallback


@dataclass
class ExtractionResult:
    image: str
    fields: dict[str, str | None] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    resolver: dict[str, str] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    candidates: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    document: Document | None = None
    ocr: OCRResult | None = None
    analysis: arith.Analysis | None = None
    llm: dict[str, Any] | None = None
    vlm: dict[str, Any] | None = None
    config: dict[str, Any] = field(default_factory=dict)
    floor_confidence: float = 0.0
    # which reads ran and which one answered, e.g.
    # {"contrast_retry": {"fired": True, "reason": "low_contrast", "winner": "contrast"}}
    attempts: dict[str, Any] = field(default_factory=dict)

    # -- serialisation -------------------------------------------------------
    def to_dict(self, verbose: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "image": self.image,
            "selected": {k: self.fields.get(k) for k in self.fields},
            "confidence": {k: round(v, 4) for k, v in self.confidence.items()},
            "resolver": dict(self.resolver),
            "timings": {k: round(v, 2) for k, v in self.timings.items()},
            "warnings": list(self.warnings),
            "floor_confidence": round(self.floor_confidence, 4),
        }
        if verbose:
            payload["attempts"] = self.attempts
            # the engine's structured rendering, or the geometry renderer's
            # reconstruction when the backend has no layout model.
            # Display/debug aid: nothing downstream scores it.
            payload["ocr_markdown"] = self.ocr.markdown if self.ocr else None
            payload["ocr_markdown_source"] = (
                (self.ocr.engine_meta or {}).get("markdown_source") if self.ocr else None
            )
            payload["candidates"] = self.candidates
            payload["ocr_tokens"] = [t.to_dict() for t in self.ocr.tokens] if self.ocr else []
            payload["lines"] = (
                [line.to_dict(self.document.tokens_by_id) for line in self.document.lines]
                if self.document
                else []
            )
            payload["arithmetic"] = self.analysis.to_dict() if self.analysis else {}
            payload["llm"] = self.llm
            payload["vlm"] = self.vlm
            payload["config"] = self.config
        return payload

    def to_json(self, verbose: bool = True, indent: int = 2) -> str:
        return json.dumps(self.to_dict(verbose=verbose), ensure_ascii=False, indent=indent)

    def compact(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "selected": {k: self.fields.get(k) for k in self.fields},
            "confidence": {k: round(v, 3) for k, v in self.confidence.items()},
            "resolver": dict(self.resolver),
            "timings_ms": {k: round(v, 1) for k, v in self.timings.items()},
        }


@dataclass
class _Attempt:
    """One complete read of the image, scored but not yet accepted.

    ``run()`` builds one of these per OCR pass (plain, then optionally the
    contrast-equalised retry) and keeps the better one.  Keeping each attempt
    self-consistent - tokens, lines, candidates and confidences from the same
    read - is what lets the LLM prompt, the arithmetic evidence and the archived
    capture describe one image rather than a blend of two.
    """

    ocr: OCRResult
    document: Document
    analysis: arith.Analysis
    candidates: dict[str, list[Candidate]]
    selected: dict[str, Candidate | None]
    fields: dict[str, str | None]
    confidence: dict[str, float]
    resolver: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    enhanced: bool = False


class ReceiptPipeline:
    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        engine: Any | None = None,
        resolver: LLMResolver | None = None,
        vlm: VLMFallback | None = None,
        vocabulary: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or PipelineConfig.from_env()
        self._engine = engine
        self._resolver = resolver
        self._vlm = vlm
        self._vocabulary = vocabulary

    # -- lazily built collaborators ----------------------------------------
    @property
    def engine(self):
        if self._engine is None:
            self._engine = self._build_engine()
        return self._engine

    def _build_engine(self):
        """Build the OCR engine named by config.

        RapidOCR is the only backend this service ships; it takes its own knobs
        (ONNX Runtime threads / pre-scale cap) and must not receive anyone
        else's.  It exposes the same ``recognize() -> OCRResult`` contract as
        every engine.
        """
        ocr = self.config.ocr
        name = (ocr.engine or "rapidocr_onnx").strip().lower()
        if name in ("rapid", "rapidocr", "rapid-ocr", "rapidocr_onnx", "rapidocr-onnx"):
            return get_engine(
                name,
                intra_op_threads=ocr.rapid_intra_op_threads,
                max_side_edge=ocr.rapid_max_side_edge,
            )
        raise OCREngineError(
            f"unsupported OCR engine: {ocr.engine!r} (this service runs RapidOCR; "
            "set RECEIPT_OCR_ENGINE=rapidocr_onnx)"
        )

    @property
    def resolver(self) -> LLMResolver:
        if self._resolver is None:
            self._resolver = LLMResolver(self.config.llm)
        return self._resolver

    @property
    def vlm(self) -> VLMFallback:
        if self._vlm is None:
            self._vlm = VLMFallback(self.config.vlm)
        return self._vlm

    @property
    def vocabulary(self) -> dict[str, Any]:
        if self._vocabulary is None:
            self._vocabulary = load_vocabulary(self.config.vocabulary_path)
        return self._vocabulary

    # -- stages (usable standalone: the OCR/document representation is the
    #    product of milestone 1, the escalation is layered on top) ----------
    def preprocess(self, image_path: str | Path) -> tuple[OCRResult, Document, arith.Analysis, dict[str, float]]:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        image = load_image(image_path)
        timings["image_load_ms"] = (time.perf_counter() - started) * 1000.0
        ocr, document, analysis = self._read(image, timings)
        return ocr, document, analysis, timings

    def _read(
        self,
        image: Any,
        timings: dict[str, float],
        *,
        enhanced: bool = False,
    ) -> tuple[OCRResult, Document, arith.Analysis]:
        """OCR -> document -> arithmetic, timed into ``timings``."""
        started = time.perf_counter()
        ocr = self._recognise(image, enhanced)
        timings["ocr_ms"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        document = build_document(ocr, tolerance_ratio=self.config.lines.tolerance_ratio)
        timings["line_grouping_ms"] = (time.perf_counter() - started) * 1000.0

        # Engines with a layout model (indra) render their own page; the others
        # (rapid, paddle) leave ``markdown`` None and the boxes are all we have.
        # Display/archive only - extraction below reads tokens, never this.
        if ocr.markdown is None:
            started = time.perf_counter()
            ocr.markdown = render_markdown(document)
            ocr.engine_meta["markdown_source"] = "geometry"
            timings["markdown_ms"] = (time.perf_counter() - started) * 1000.0
        else:
            ocr.engine_meta.setdefault("markdown_source", "engine")

        started = time.perf_counter()
        analysis = arith.analyse(document, self.config.arithmetic)
        timings["arithmetic_ms"] = (time.perf_counter() - started) * 1000.0
        return ocr, document, analysis

    def _recognise(self, image: Any, enhanced: bool) -> OCRResult:
        """Ask the engine for a read; ``enhanced`` is the contrast-retry leg."""
        if not enhanced:
            return self.engine.recognize(image)
        enhanced_read = getattr(self.engine, "recognize_enhanced", None)
        if enhanced_read is None:  # pragma: no cover - guarded by the retry trigger
            raise RuntimeError(
                f"{getattr(self.engine, 'name', 'engine')} offers no "
                "recognize_enhanced(); the retry must not be attempted"
            )
        return enhanced_read(image)

    def _attempt(
        self,
        image: Any,
        specs: list[FieldSpec],
        requested: tuple[str, ...],
        timings: dict[str, float],
        *,
        enhanced: bool = False,
    ) -> _Attempt:
        """One fully scored read: OCR -> document -> candidates -> per-field pick."""
        ocr, document, analysis = self._read(image, timings, enhanced=enhanced)

        started = time.perf_counter()
        labels = LabelIndex.from_vocabulary(self.vocabulary)
        candidates = generate_candidates(
            document,
            specs,
            self.vocabulary,
            config=self.config.candidates,
            analysis=analysis,
            labels=labels,
        )
        timings["candidate_extraction_ms"] = (time.perf_counter() - started) * 1000.0

        selected: dict[str, Candidate | None] = {}
        fields: dict[str, str | None] = {}
        confidence: dict[str, float] = {}
        resolver: dict[str, str] = {}
        for name in requested:
            ranked = candidates.get(name) or []
            selected[name] = ranked[0] if ranked else None
            if selected[name] is not None:
                fields[name] = selected[name].value
                confidence[name] = selected[name].confidence
            else:
                fields[name] = None
                confidence[name] = 0.0
            resolver[name] = "heuristic" if selected[name] else "unresolved"

        warnings: list[str] = []
        for name, candidate in selected.items():
            if candidate is not None and semantic_mismatch(candidate):
                warnings.append(
                    f"{name}: best heuristic candidate came from a different label "
                    f"({candidate.meta.get('label_field')}) with confidence "
                    f"{candidate.confidence:.2f}"
                )
        warnings.extend(self._arithmetic_warnings(selected, analysis))

        return _Attempt(
            ocr=ocr,
            document=document,
            analysis=analysis,
            candidates=candidates,
            selected=selected,
            fields=fields,
            confidence=confidence,
            resolver=resolver,
            warnings=warnings,
            enhanced=enhanced,
        )

    def _gate_count(self, attempt: _Attempt, requested: tuple[str, ...]) -> int:
        """How many requested fields clear their gate on this read."""
        gates = self.config.confidence
        return sum(
            1
            for name in requested
            if attempt.confidence.get(name, 0.0) >= gates.gate_for(name)
        )

    def _maybe_contrast_retry(
        self,
        attempt: _Attempt,
        image: Any,
        specs: list[FieldSpec],
        requested: tuple[str, ...],
        timings: dict[str, float],
        warnings: list[str],
        remaining: Any,
    ) -> tuple[_Attempt, dict[str, Any]]:
        """Re-read a washed-out frame with CLAHE before spending a model call.

        The ladder is: heuristics -> contrast retry -> LLM -> VLM.  The retry is
        local, deterministic and cheaper than the LLM leg, and unlike the token-id
        resolver it can recover text the first read never produced.

        Fire only when (a) a gate failed, (b) the engine reports low contrast and
        (c) the budget can afford a second OCR pass - so well-lit receipts pay
        nothing.  The retry replaces the first read only if it clears *more*
        gates; a tie keeps the first read (no churn on ambiguous frames).
        """
        contrast = (attempt.ocr.engine_meta or {}).get("contrast")
        info: dict[str, Any] = {
            "fired": False,
            "reason": None,
            "winner": None,
            "contrast": contrast,
            "min_contrast": self.config.preprocess_min_contrast,
        }
        if not self.config.preprocess_retry:
            info["reason"] = "disabled"
            return attempt, info
        uncertain = [
            name
            for name in requested
            if attempt.confidence.get(name, 0.0) < self.config.confidence.gate_for(name)
        ]
        if not uncertain:
            info["reason"] = "all_gates_cleared"
            return attempt, info
        if not callable(getattr(self.engine, "recognize_enhanced", None)):
            info["reason"] = "engine_unsupported"
            return attempt, info
        if contrast is None:
            info["reason"] = "no_contrast_reported"
            return attempt, info
        if float(contrast) >= self.config.preprocess_min_contrast:
            info["reason"] = "contrast_ok"
            return attempt, info
        if remaining() <= 1.0:
            info["reason"] = "budget"
            warnings.append(
                f"contrast retry skipped: {self.config.time_budget_s - remaining():.1f} s of the "
                f"{self.config.time_budget_s:.0f} s budget already spent"
            )
            return attempt, info

        info["fired"] = True
        info["reason"] = "low_contrast"
        started = time.perf_counter()
        retry_timings: dict[str, float] = {}
        retry = self._attempt(image, specs, requested, retry_timings, enhanced=True)
        timings["contrast_retry_ms"] = (time.perf_counter() - started) * 1000.0
        first_gates = self._gate_count(attempt, requested)
        retry_gates = self._gate_count(retry, requested)
        info["first_gates"] = first_gates
        info["retry_gates"] = retry_gates
        if retry_gates > first_gates:
            info["winner"] = "contrast"
            warnings.append(
                f"contrast retry (CLAHE) cleared {retry_gates}/{len(requested)} gates "
                f"vs {first_gates} on the first read - using the contrast-equalised read"
            )
            return retry, info
        info["winner"] = "first"
        warnings.append(
            f"contrast retry (CLAHE) cleared {retry_gates}/{len(requested)} gates "
            f"vs {first_gates} - keeping the first read"
        )
        return attempt, info

    def run(
        self,
        image_path: str | Path,
        fields: Iterable[str] | None = None,
        *,
        allow_llm: bool = True,
        allow_vlm: bool = True,
    ) -> ExtractionResult:
        deadline = time.perf_counter() + self.config.time_budget_s

        def remaining() -> float:
            return deadline - time.perf_counter()

        image_path = Path(image_path)
        requested = tuple(fields) if fields else tuple(self.config.fields)
        specs = default_field_specs(requested)
        field_kinds = {s.name: s.kind for s in specs}
        result = ExtractionResult(
            image=str(image_path),
            fields={name: None for name in requested},
            config=self.config.to_dict(),
        )

        # -- first read ----------------------------------------------------
        timings = result.timings
        started = time.perf_counter()
        image = load_image(image_path)
        timings["image_load_ms"] = (time.perf_counter() - started) * 1000.0
        attempt = self._attempt(image, specs, requested, timings)
        if timings.get("ocr_ms", 0.0) / 1000.0 > self.config.time_budget_s:
            result.warnings.append(
                f"OCR alone took {timings['ocr_ms'] / 1000.0:.1f} s, over the "
                f"{self.config.time_budget_s:.0f} s budget - all escalation is skipped"
            )

        # -- contrast retry (local; cheaper than the model rungs) ----------
        attempt, retry_info = self._maybe_contrast_retry(
            attempt, image, specs, requested, timings, result.warnings, remaining
        )
        result.attempts["contrast_retry"] = retry_info

        # the winning read supplies the whole result, so tokens, candidates,
        # arithmetic evidence, the LLM prompt and the archived capture agree
        result.ocr = attempt.ocr
        result.document = attempt.document
        result.analysis = attempt.analysis
        result.candidates = {
            k: [c.to_dict() for c in v] for k, v in attempt.candidates.items()
        }
        result.fields.update(attempt.fields)
        result.confidence.update(attempt.confidence)
        result.resolver.update(attempt.resolver)
        result.warnings.extend(attempt.warnings)
        document, analysis, candidates = attempt.document, attempt.analysis, attempt.candidates

        # -- gate ----------------------------------------------------------
        uncertain = [
            name
            for name in requested
            if result.confidence.get(name, 0.0) < self.config.confidence.gate_for(name)
        ]
        result.floor_confidence = min(
            [result.confidence.get(n, 0.0) for n in requested] or [0.0]
        )

        if uncertain and allow_llm and self.config.llm.enabled:
            llm_budget = remaining()
            if llm_budget <= 0.5:
                result.warnings.append(
                    f"LLM resolver skipped: {self.config.time_budget_s - llm_budget:.1f} s of the "
                    f"{self.config.time_budget_s:.0f} s budget already spent"
                )
            elif self.resolver.available():
                resolution = self.resolver.resolve(
                    document,
                    uncertain,
                    candidates={k: candidates.get(k, []) for k in uncertain},
                    analysis=analysis,
                    field_kinds=field_kinds,
                    timeout_s=llm_budget,
                )
                result.llm = resolution.to_dict()
                timings["llm_ms"] = resolution.latency_ms
                if resolution.ok:
                    for name in uncertain:
                        field_resolution = resolution.fields.get(name)
                        if field_resolution is None or not field_resolution.value:
                            continue
                        heuristic_confidence = result.confidence.get(name, 0.0)
                        if field_resolution.confidence >= heuristic_confidence:
                            result.fields[name] = field_resolution.value
                            result.confidence[name] = field_resolution.confidence
                            result.resolver[name] = "llm"
                        else:
                            result.warnings.append(
                                f"{name}: LLM answer '{field_resolution.value}' "
                                f"(conf {field_resolution.confidence:.2f}) kept behind heuristic "
                                f"'{result.fields.get(name)}' (conf {heuristic_confidence:.2f})"
                            )
                else:
                    result.warnings.append(f"LLM resolver failed: {resolution.error}")
            else:
                reason = getattr(self.resolver, "disabled_reason", None)
                result.warnings.append(
                    f"LLM resolver unavailable at {self.config.llm.base_url}"
                    + (f" ({reason})" if reason else "")
                )

        # -- VLM fallback ---------------------------------------------------
        still_uncertain = [
            name
            for name in requested
            if result.confidence.get(name, 0.0) < self.config.confidence.vlm_trigger
        ]
        if still_uncertain and allow_vlm and self.config.vlm.enabled:
            vlm_budget = remaining()
            if vlm_budget <= 2.0:
                result.warnings.append(
                    f"VLM fallback skipped: {self.config.time_budget_s - vlm_budget:.1f} s of the "
                    f"{self.config.time_budget_s:.0f} s budget already spent"
                )
            elif self.vlm.available():
                vlm_result = self.vlm.extract(
                    image_path,
                    still_uncertain,
                    timeout_s=vlm_budget,
                    field_kinds=field_kinds,
                )
                result.vlm = vlm_result.to_dict()
                timings["vlm_ms"] = vlm_result.latency_ms
                for name, bad in (vlm_result.rejected or {}).items():
                    result.warnings.append(
                        f"{name}: VLM answer {bad!r} rejected (not a valid "
                        f"{field_kinds.get(name, 'value')} value)"
                    )
                if vlm_result.ok:
                    for name in still_uncertain:
                        value = vlm_result.fields.get(name)
                        if not value:
                            continue
                        confidence, verified = self._score_vlm_value(name, value, document)
                        vlm_result.verified[name] = verified
                        if confidence >= result.confidence.get(name, 0.0):
                            result.fields[name] = value
                            result.confidence[name] = confidence
                            result.resolver[name] = "vlm"
                else:
                    result.warnings.append(f"VLM fallback failed: {vlm_result.error}")
            else:
                result.warnings.append(
                    f"VLM fallback unavailable at {self.config.vlm.base_url}"
                )

        self._validate(result, specs, analysis)
        result.timings["total_ms"] = sum(
            v for k, v in result.timings.items() if k.endswith("_ms")
        )
        return result

    # -- helpers -----------------------------------------------------------
    def _arithmetic_warnings(
        self,
        selected: dict[str, Candidate | None],
        analysis: arith.Analysis,
    ) -> list[str]:
        warnings: list[str] = []
        subtotal = selected.get("subtotal")
        if subtotal is not None and subtotal.value:
            support, reasons = analysis.support(subtotal.value)
            if support <= 0.0:
                warnings.append(
                    f"subtotal '{subtotal.value}' has no arithmetic support "
                    "(no item sum matches it)"
                )
            else:
                warnings.append(
                    f"subtotal '{subtotal.value}' supported by arithmetic: {'; '.join(reasons)}"
                )
        return warnings

    def _score_vlm_value(self, field: str, value: str, document: Document) -> tuple[float, bool]:
        """Score a VLM answer and say whether it is verifiable in the OCR text."""
        from .document.normalize import money_to_str, normalize_text, parse_money

        text = normalize_text(value)
        if field == "shop_name":
            for token in document.tokens:
                if text and text in normalize_text(token.text):
                    return 0.75, True
            return 0.55, False
        parsed = parse_money(text)
        if parsed is None:
            return 0.3, False
        canonical = money_to_str(parsed)
        for token in document.money_tokens():
            if token.value_text == canonical:
                return 0.8, True
        return 0.55, False

    def _validate(
        self,
        result: ExtractionResult,
        specs: list[FieldSpec],
        analysis: arith.Analysis,
    ) -> None:
        from .document.normalize import money_to_str, parse_money

        for spec in specs:
            value = result.fields.get(spec.name)
            if value in (None, ""):
                continue
            if spec.kind == "merchant":
                if len(value.strip()) < 2:
                    result.warnings.append(f"{spec.name}: value too short ('{value}')")
                continue
            parsed = parse_money(value)
            if parsed is None:
                result.warnings.append(f"{spec.name}: '{value}' is not a parseable money value")
                continue
            canonical = money_to_str(parsed)
            if canonical != value:
                result.fields[spec.name] = canonical
            in_ocr = any(token.value_text == canonical for token in result.document.money_tokens()) if result.document else False
            if not in_ocr:
                result.warnings.append(
                    f"{spec.name}: value {canonical} does not appear in the OCR tokens"
                )
                result.confidence[spec.name] = min(result.confidence.get(spec.name, 0.0), 0.5)
