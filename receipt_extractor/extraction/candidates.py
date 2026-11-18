"""Generic candidate generation.

This is the field-agnostic layer the rest of the pipeline talks to:

    generate_candidates(document, field_specs, vocabulary) -> {field: [Candidate]}

Adding a new field is a data change (a :class:`FieldSpec` plus vocabulary
terms), not a new extraction function.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ..config import CandidateConfig
from ..document.lines import Document
from ..document.normalize import money_to_str
from . import arithmetic as arith
from .merchant import (
    MerchantCandidate,
    extract_merchant_candidates,
    merge_multiline_merchant,
)
from .money import LabelIndex, MoneyCandidate, extract_money_candidates
from .scoring import score_money_candidate


# ---------------------------------------------------------------------------
# field specification
# ---------------------------------------------------------------------------


@dataclass
class FieldSpec:
    name: str  # output field name, e.g. "subtotal"
    kind: str  # "merchant" | "money" | "text"
    vocabulary_field: str | None = None  # key in vocabulary["fields"] for money fields

    def resolved_vocabulary_field(self) -> str | None:
        return self.vocabulary_field or (self.name if self.kind == "money" else None)


def default_field_specs(fields: Iterable[str]) -> list[FieldSpec]:
    """Map requested output fields onto extraction kinds.

    Only two names need a decision: the merchant field, and the total aliases
    that share one vocabulary field.  Every other name is a labelled money value
    keyed by its own name, so adding one stays a data change.
    """
    total_aliases = ("total", "gkand_total", "amount_due", "paid")
    specs: list[FieldSpec] = []
    for name in fields:
        if name in ("shop_name", "merchant", "merchant_name", "shop"):
            specs.append(FieldSpec(name=name, kind="merchant"))
        elif name in total_aliases:
            specs.append(FieldSpec(name=name, kind="money", vocabulary_field="total"))
        else:
            specs.append(FieldSpec(name=name, kind="money", vocabulary_field=name))
    return specs


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    field: str
    value: str
    token_ids: list[int]
    bbox: tuple[int, int, int, int]
    score: float
    confidence: float
    method: str
    reasons: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "value": self.value,
            "token_ids": list(self.token_ids),
            "bbox": list(self.bbox),
            "score": round(self.score, 4),
            "confidence": round(self.confidence, 4),
            "method": self.method,
            "reasons": list(self.reasons),
            "features": {k: round(v, 3) for k, v in self.features.items()},
            "meta": dict(self.meta),
        }


# money candidates coming from a *different* semantic label are demoted
# (see score_money_candidate): the plan explicitly warns against blindly
# mapping 总计 -> subtotal.
MAX_CONFIDENCE = 0.98


def _score_money(
    document: Document,
    candidate: MoneyCandidate,
    analysis: arith.Analysis,
) -> Candidate:
    occurrence_count = 1
    for value in analysis.values:
        if value.value_str == candidate.value:
            occurrence_count = value.occurrences
            break
    arithmetic_support = 0.0
    arithmetic_reasons: list[str] = []
    # arithmetic evidence is label-independent: if the item lines sum to this
    # value, that is evidence for the total-ish field whether or not a label
    # was found next to it (plan section 8).
    if candidate.field in ("subtotal", "total", "grand_total", "amount_due", "paid"):
        arithmetic_support, arithmetic_reasons = analysis.support(
            candidate.value, candidate.token_ids
        )

    # One printed label can name several fields (項目總計 = subtotal AND total).
    # Score it as an own label for whichever field is being scored, not as a
    # cross-field mismatch.
    effective_label = candidate.label_field_for(candidate.field)

    breakdown = score_money_candidate(
        value=candidate.value,
        token_ids=candidate.token_ids,
        document=document,
        label_match_strength=candidate.label_strength,
        label_field=effective_label,
        field=candidate.field,
        method=candidate.method,
        arithmetic_support=arithmetic_support,
        occurrence_count=occurrence_count,
        label_line_index=candidate.label_line_index,
    )
    for reason in arithmetic_reasons:
        breakdown.reasons.append(f"arithmetic: {reason}")
    breakdown.clamp()

    confidence = max(0.0, min(MAX_CONFIDENCE, breakdown.score))
    return Candidate(
        field=candidate.field,
        value=candidate.value,
        token_ids=list(candidate.token_ids),
        bbox=candidate.bbox,
        score=breakdown.score,
        confidence=confidence,
        method=candidate.method,
        reasons=breakdown.reasons,
        features=breakdown.features,
        meta={
            "label_field": effective_label,
            "matched_term": candidate.matched_term,
            "label_strength": round(candidate.label_strength, 3),
            "occurrences": occurrence_count,
            "arithmetic_support": round(arithmetic_support, 3),
        },
    )


def _score_merchant(candidate: MerchantCandidate) -> Candidate:
    confidence = max(0.0, min(MAX_CONFIDENCE, candidate.score))
    return Candidate(
        field=candidate.field,
        value=candidate.value,
        token_ids=list(candidate.token_ids),
        bbox=candidate.bbox,
        score=candidate.score,
        confidence=confidence,
        method=candidate.method,
        reasons=list(candidate.reasons),
        features=dict(candidate.features),
        meta={"line_index": candidate.line_index},
    )


def generate_candidates(
    document: Document,
    specs: Iterable[FieldSpec],
    vocabulary: dict[str, Any],
    *,
    config: CandidateConfig | None = None,
    analysis: arith.Analysis | None = None,
    labels: LabelIndex | None = None,
) -> dict[str, list[Candidate]]:
    """Produce ranked candidates for every requested field."""
    cfg = config or CandidateConfig()
    analysis = analysis or arith.analyse(document)
    labels = labels or LabelIndex.from_vocabulary(vocabulary)
    noise_terms = vocabulary.get("merchant_noise") or []

    specs = list(specs)
    result: dict[str, list[Candidate]] = {}

    merchant_specs = [s for s in specs if s.kind == "merchant"]
    money_specs = [s for s in specs if s.kind != "merchant"]

    if merchant_specs:
        base = extract_merchant_candidates(
            document,
            top_lines=cfg.merchant_top_lines,
            max_candidates=cfg.merchant_max_candidates,
            min_chars=cfg.merchant_min_chars,
            max_chars=cfg.merchant_max_chars,
            noise_terms=noise_terms,
        )
        pool = base + merge_multiline_merchant(base)
        pool.sort(key=lambda c: (-c.score, c.line_index))
        for spec in merchant_specs:
            result[spec.name] = [
                _score_merchant(MerchantCandidate(**{**c.__dict__, "field": spec.name}))
                for c in pool[: cfg.merchant_max_candidates]
            ]

    if money_specs:
        wanted_vocab = {
            spec.resolved_vocabulary_field()
            for spec in money_specs
            if spec.resolved_vocabulary_field()
        }
        raw = extract_money_candidates(
            document,
            labels,
            fields=wanted_vocab,
            max_candidates=cfg.money_max_candidates * max(1, len(money_specs)),
        )
        for spec in money_specs:
            scored: list[Candidate] = []
            for candidate in raw:
                # a candidate labelled for a different field is kept as evidence;
                # score_money_candidate applies the semantic penalty
                candidate.field = spec.name
                scored.append(_score_money(document, candidate, analysis))
            scored.sort(key=lambda c: (-c.confidence, -c.score))
            # collapse duplicates that share the same value
            deduped: list[Candidate] = []
            seen: set[str] = set()
            for candidate in scored:
                key = candidate.value
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(candidate)
            result[spec.name] = deduped[: cfg.money_max_candidates]

    return result


def semantic_mismatch(candidate: Candidate) -> bool:
    return "label_semantics_mismatch" in candidate.features


def distinct_values(candidates: Iterable[Candidate], limit: int = 8) -> list[str]:
    out: list[str] = []
    for candidate in candidates:
        if candidate.value not in out:
            out.append(candidate.value)
        if len(out) >= limit:
            break
    return out
