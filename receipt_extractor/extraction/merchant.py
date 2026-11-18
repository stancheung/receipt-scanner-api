"""Merchant / shop-name candidate generation.

Purely heuristic in V1: take the leading logical lines of the receipt, score
each one for "does this look like a shop name", and keep the ranked list.  The
point is to produce *reasonable candidates*, not a perfect answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ..document.lines import Document, Line
from .scoring import score_merchant_line


@dataclass
class MerchantCandidate:
    field: str
    value: str
    token_ids: list[int]
    bbox: tuple[int, int, int, int]
    line_index: int
    score: float
    method: str = "merchant_heuristic"
    reasons: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "value": self.value,
            "token_ids": list(self.token_ids),
            "bbox": list(self.bbox),
            "line_index": self.line_index,
            "method": self.method,
            "score": round(self.score, 4),
            "reasons": list(self.reasons),
            "features": {k: round(v, 3) for k, v in self.features.items()},
        }


def extract_merchant_candidates(
    document: Document,
    *,
    field_name: str = "shop_name",
    top_lines: int = 10,
    max_candidates: int = 10,
    min_chars: int = 2,
    max_chars: int = 48,
    noise_terms: Iterable[str] = (),
) -> list[MerchantCandidate]:
    """Rank the leading lines as merchant-name candidates."""
    median_height = document.median_line_height()
    candidates: list[MerchantCandidate] = []

    for line in document.lines[:top_lines]:
        text = line.normalized.strip()
        if len(text) < min_chars or len(text) > max_chars:
            continue
        breakdown = score_merchant_line(
            line,
            line_index=line.index,
            median_line_height=median_height,
            page_width=document.width,
            noise_terms=noise_terms,
            document=document,
        )
        candidates.append(
            MerchantCandidate(
                field=field_name,
                value=text,
                token_ids=list(line.token_ids),
                bbox=line.bbox,
                line_index=line.index,
                score=breakdown.score,
                reasons=breakdown.reasons,
                features=breakdown.features,
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.line_index))
    return candidates[:max_candidates]


def merge_multiline_merchant(candidates: list[MerchantCandidate], gap: int = 70) -> list[MerchantCandidate]:
    """Offer two-line brand blocks ("ZARA" / "深圳ZARA新怡景中心城店") as extra candidates.

    Chinese receipts very often print the brand on its own line followed by the
    full store name; the pair is a useful extra candidate for the LLM/scorer.
    """
    merged: list[MerchantCandidate] = []
    for first, second in zip(candidates, candidates[1:]):
        if second.line_index - first.line_index != 1:
            continue
        if abs(first.bbox[1] - second.bbox[1]) > gap:
            continue
        value = f"{first.value} {second.value}".strip()
        if len(value) > 64:
            continue
        merged.append(
            MerchantCandidate(
                field=first.field,
                value=value,
                token_ids=first.token_ids + second.token_ids,
                bbox=(
                    min(first.bbox[0], second.bbox[0]),
                    min(first.bbox[1], second.bbox[1]),
                    max(first.bbox[2], second.bbox[2]),
                    max(first.bbox[3], second.bbox[3]),
                ),
                line_index=first.line_index,
                score=max(first.score, second.score) * 0.98,
                method="merchant_multiline",
                reasons=["merged adjacent top lines"],
            )
        )
    return merged
