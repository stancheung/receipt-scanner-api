"""Scoring functions.

Scores are deliberately simple, additive and *explainable*: every score comes
back with a list of reasons so the verbose pipeline output can be read by a
human.  V1 does not try to be mathematically perfect - it tries to produce a
ranked, inspectable candidate list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..document import geometry as geo
from ..document.lines import Document, Line
from ..document.normalize import digit_ratio, looks_numeric, normalize_label


@dataclass
class ScoreBreakdown:
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)

    def add(self, name: str, delta: float, note: str = "") -> "ScoreBreakdown":
        if delta:
            self.score += delta
            self.features[name] = self.features.get(name, 0.0) + delta
            reason = f"{name}:{delta:+.2f}"
            if note:
                reason += f" ({note})"
            self.reasons.append(reason)
        return self

    def clamp(self, low: float = 0.0, high: float = 1.0) -> "ScoreBreakdown":
        self.score = max(low, min(high, self.score))
        return self


# ---------------------------------------------------------------------------
# merchant / free-text lines
# ---------------------------------------------------------------------------

DATE_RE = re.compile(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(:\d{2})?\b")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")
ADDRESS_HINTS = ("地址", "addr", "street", "road", " rd", "avenue", " ave", "road", "路", "街", "道", "号", "floor", "室")
URL_RE = re.compile(r"(https?://|www\.)", re.IGNORECASE)
DOMAIN_RE = re.compile(r"[\w-]+\.(?:com|net|org|pro|io)\b", re.IGNORECASE)
TXN_HINT_RE = re.compile(r"\b(no|nos|ref|stan|auth|terminal|pos|id)\b\.?\s*[:.]?\s*\d", re.IGNORECASE)


def score_merchant_line(
    line: Line,
    *,
    line_index: int,
    median_line_height: float,
    page_width: int,
    noise_terms: Iterable[str] = (),
    document: Document | None = None,
) -> ScoreBreakdown:
    """Heuristic merchant-name score for one logical line.

    Positive: early position, large text, centred, alphabetic/CJK text.
    Negative: addresses, phones, dates, transaction numbers, numeric soup.
    """
    breakdown = ScoreBreakdown()
    text = line.normalized.strip()
    if not text:
        breakdown.add("empty", -1.0)
        return breakdown.clamp()

    normalized_label = normalize_label(text)

    # -- position: top of the receipt wins ---------------------------------
    if line_index == 0:
        breakdown.add("position_top", +0.30, "first line")
    elif line_index <= 3:
        breakdown.add("position_top", +0.22, f"line {line_index + 1}")
    elif line_index <= 8:
        breakdown.add("position_top", +0.12, f"line {line_index + 1}")
    else:
        breakdown.add("position_late", -0.20, f"line {line_index + 1}")

    # -- size: big text is usually the brand ------------------------------
    rel_height = geo.relative_height(line.bbox, median_line_height)
    if rel_height >= 1.6:
        breakdown.add("size_large", +0.22, f"{rel_height:.2f}x median height")
    elif rel_height >= 1.2:
        breakdown.add("size_large", +0.12, f"{rel_height:.2f}x median height")
    elif rel_height < 0.8:
        breakdown.add("size_small", -0.08, f"{rel_height:.2f}x median height")

    # -- centring ---------------------------------------------------------
    offset = geo.center_offset_ratio(line.bbox, page_width)
    if offset <= 0.10:
        breakdown.add("centered", +0.10, f"offset {offset:.2f}")
    elif offset <= 0.25:
        breakdown.add("centered", +0.04, f"offset {offset:.2f}")
    elif offset >= 0.5:
        breakdown.add("left_aligned", -0.04, f"offset {offset:.2f}")

    # -- content type -----------------------------------------------------
    if DATE_RE.search(text):
        breakdown.add("looks_like_date", -0.45, DATE_RE.search(text).group(0))
    if TIME_RE.search(text):
        breakdown.add("looks_like_time", -0.35, TIME_RE.search(text).group(0))
    compact = text.replace(" ", "").replace("-", "")
    if PHONE_RE.search(compact):
        breakdown.add("looks_like_phone", -0.45, PHONE_RE.search(compact).group(0))
    if URL_RE.search(text):
        breakdown.add("looks_like_url", -0.45)
    elif DOMAIN_RE.search(text):
        breakdown.add("looks_like_domain", -0.45, DOMAIN_RE.search(text).group(0))
    if TXN_HINT_RE.search(text):
        breakdown.add("looks_like_transaction", -0.40, TXN_HINT_RE.search(text).group(0))
    if any(hint in text.lower() or hint in text for hint in ADDRESS_HINTS):
        breakdown.add("looks_like_address", -0.40)
    if looks_numeric(text):
        breakdown.add("numeric_soup", -0.50, "no letters at all")
    elif digit_ratio(text) > 0.5:
        breakdown.add("mostly_numeric", -0.25, f"digit ratio {digit_ratio(text):.2f}")

    # -- vocabulary noise terms -------------------------------------------
    # Multiple matching terms add up (capped): real receipts like Walmart top
    # banners combine several disqualifiers ("Give us feedback @
    # survey.walmart.com"); subtracting only once would still leave them
    # competitive against the true logo line.
    noise_hits = 0
    for term in noise_terms:
        if noise_hits >= 2:
            break
        term_label = normalize_label(term)
        if term_label and term_label in normalized_label:
            breakdown.add("noise_term", -0.35, term)
            noise_hits += 1

    # -- positive shape signals -------------------------------------------
    has_letters = any(ch.isalpha() for ch in text)
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    if has_letters or has_cjk:
        breakdown.add("has_words", +0.15)
    word_count = len([w for w in re.split(r"\s+", text) if w])
    if 1 <= word_count <= 6:
        breakdown.add("short", +0.08, f"{word_count} words")
    if len(text) > 60:
        breakdown.add("too_long", -0.15, f"{len(text)} chars")

    # -- OCR confidence of the line ---------------------------------------
    if document is not None:
        confidences = [document.token(tid).confidence for tid in line.token_ids if document.token(tid)]
        if confidences:
            mean_conf = sum(confidences) / len(confidences)
            if mean_conf < 0.75:
                breakdown.add("ocr_low_confidence", -0.15, f"{mean_conf:.2f}")
            elif mean_conf > 0.95:
                breakdown.add("ocr_high_confidence", +0.05, f"{mean_conf:.2f}")

    return breakdown.clamp()


# ---------------------------------------------------------------------------
# money candidates
# ---------------------------------------------------------------------------

MONEY_NOISE_RE = re.compile(
    r"(%|折|off|返还|有效期|valid|expiry|\d{3,}\s*\d{3,})", re.IGNORECASE
)


def score_money_candidate(
    *,
    value: str,
    token_ids: list[int],
    document: Document,
    label_match_strength: float,
    label_field: str | None,
    field: str,
    method: str,
    arithmetic_support: float = 0.0,
    occurrence_count: int = 1,
    label_line_index: int | None = None,
) -> ScoreBreakdown:
    """Combine label evidence, arithmetic evidence and shape penalties."""
    breakdown = ScoreBreakdown()

    # Label evidence.  A label that names the *requested* field is the dominant
    # signal: an exact same-line label plus a clean OCR value is meant to clear
    # the 0.90 acceptance gate on its own.  A label naming a *different* field
    # is evidence AGAINST this candidate (plan section 9: 总计 is not 小计) and
    # scores well below the gate on its own - unless an exact item-sum proof
    # outweighs the penalty (see the arithmetic block below).
    if label_match_strength > 0 and label_field == field:
        breakdown.add("label_match", +0.70 * label_match_strength,
                      f"field={label_field} method={method}")
    elif label_match_strength > 0:
        breakdown.add("label_other_field", +0.12 * label_match_strength,
                      f"label says {label_field}, not {field}")
        if arithmetic_support >= 1.0:
            # The item lines sum *exactly* to this printed amount, so there is no
            # room for an adjustment (tax, service, discount) between the items
            # and the total.  On such a receipt the printed total IS the
            # subtotal: the mismatch is resolved, not merely outweighed.  This
            # is headroom, not a loosened gate - a candidate with no exact proof
            # still takes the -0.20.
            breakdown.reasons.append(
                f"label_semantics_resolved:no penalty (exact item sum leaves no "
                f"room for an adjustment above the {label_field} line)"
            )
        else:
            breakdown.add("label_semantics_mismatch", -0.20,
                          f"label says {label_field}, field wants {field}")
    else:
        breakdown.add("no_label", +0.05, "value only, no label")

    # arithmetic evidence (sum of items == this value, etc.)
    # An *exact* item-sum (support 1.0, from ArithmeticConfig-tight relations)
    # is the strongest language-independent proof on the receipt.  Its weight
    # depends on the label context:
    #   * mismatched label (label says total, field wants subtotal): the -0.20
    #     semantic penalty must be outweighed, and exact item-sum proof is
    #     exactly the evidence that should do it (Zara: items sum to 284.20
    #     which is printed under 总计, no 小计 anywhere).  Full bonus.
    #   * own label or no label: a full bonus is unsafe - on dense receipts two
    #     item prices summing to a third are ubiquitous (1.59 + 0.89 = 2.49),
    #     so an unlabelled subset-sum would outrank a labelled subtotal (real/1
    #     regression).  These candidates already carry their label signal; keep
    #     the modest historical bonus.
    if arithmetic_support:
        if label_field is not None and label_field != field:
            breakdown.add("arithmetic", +0.45 * arithmetic_support,
                          "consistent with item sum (mismatched label)")
        else:
            breakdown.add("arithmetic", +0.25 * arithmetic_support,
                          "consistent with item sum")

    # repetition: the same amount at several "final" positions is meaningful
    if occurrence_count >= 3:
        breakdown.add("repeated", +0.10, f"appears {occurrence_count}x")
    elif occurrence_count == 2:
        breakdown.add("repeated", +0.04, "appears 2x")

    # OCR confidence of the value tokens
    confidences = [document.token(tid).confidence for tid in token_ids if document.token(tid)]
    if confidences:
        mean_conf = sum(confidences) / len(confidences)
        breakdown.add("ocr_confidence", min(0.12, max(-0.25, (mean_conf - 0.8) * 0.6)), f"{mean_conf:.2f}")
        if mean_conf < 0.6:
            breakdown.add("ocr_low_confidence", -0.20, f"{mean_conf:.2f}")

    # shape penalties
    tokens = [document.token(tid) for tid in token_ids if document.token(tid)]
    for token in tokens:
        if token:
            if MONEY_NOISE_RE.search(token.normalized):
                breakdown.add("money_noise", -0.30, token.normalized)
            if token.money is not None and token.money == 0:
                breakdown.add("zero_value", -0.25, "0.00")

    # a label far away from the value is weaker evidence
    if label_line_index is not None and tokens:
        value_line = tokens[0].line_index
        distance = abs(value_line - label_line_index)
        if distance == 0:
            breakdown.add("label_distance", +0.10, "same line")
        elif distance <= 2:
            breakdown.add("label_distance", +0.0, f"{distance} line(s) away")
        else:
            breakdown.add("label_distance", -0.20, f"{distance} lines away")

    # NOTE: no clamping here - the caller applies field-level adjustments
    # (arithmetic, semantic mismatch) first and clamps once at the end.
    return breakdown
