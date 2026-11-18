"""The field-agnostic document representation.

    Document
     └── Lines
          └── Tokens  (text, normalized_text, confidence, bbox)

Extraction code operates on this structure only.  Nothing here knows about
receipt fields, so arbitrary fields can be layered on later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Iterable, Iterator

from ..ocr.types import OCRResult, OCRToken, BBox
from . import geometry as geo
from .normalize import embedded_money, has_currency_symbol, money_to_str, normalize_text, parse_money

# token kinds, assigned during document construction
KIND_TEXT = "text"
KIND_MONEY = "money"
KIND_NUMERIC = "numeric"


@dataclass
class DocumentToken:
    """An OCR token enriched with normalisation, still carrying its geometry."""

    id: int
    text: str            # exactly what the engine returned
    normalized: str      # safe normalisation of `text`
    confidence: float
    bbox: BBox
    kind: str = KIND_TEXT
    money: Any = None    # Decimal | None
    line_index: int = -1

    @property
    def x1(self) -> int: return self.bbox[0]
    @property
    def y1(self) -> int: return self.bbox[1]
    @property
    def x2(self) -> int: return self.bbox[2]
    @property
    def y2(self) -> int: return self.bbox[3]
    @property
    def width(self) -> int: return self.bbox[2] - self.bbox[0]
    @property
    def height(self) -> int: return self.bbox[3] - self.bbox[1]
    @property
    def center_x(self) -> float: return (self.bbox[0] + self.bbox[2]) / 2.0
    @property
    def center_y(self) -> float: return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def value_text(self) -> str:
        """Canonical value string for a money token (``284.2`` -> ``284.20``)."""
        if self.money is not None:
            return money_to_str(self.money)
        return self.normalized

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "normalized": self.normalized,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox),
            "kind": self.kind,
            "value": money_to_str(self.money) if self.money is not None else None,
        }


@dataclass
class Line:
    """A logical line: tokens that sit on the same visual row, left to right."""

    index: int
    token_ids: list[int]
    bbox: BBox
    text: str
    normalized: str

    @property
    def x1(self) -> int: return self.bbox[0]
    @property
    def y1(self) -> int: return self.bbox[1]
    @property
    def x2(self) -> int: return self.bbox[2]
    @property
    def y2(self) -> int: return self.bbox[3]
    @property
    def width(self) -> int: return self.bbox[2] - self.bbox[0]
    @property
    def height(self) -> int: return self.bbox[3] - self.bbox[1]
    @property
    def center_x(self) -> float: return (self.bbox[0] + self.bbox[2]) / 2.0
    @property
    def center_y(self) -> float: return (self.bbox[1] + self.bbox[3]) / 2.0

    def to_dict(self, tokens: dict[int, DocumentToken] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "text": self.text,
            "normalized": self.normalized,
            "bbox": list(self.bbox),
            "token_ids": list(self.token_ids),
        }
        if tokens is not None:
            payload["tokens"] = [tokens[tid].to_dict() for tid in self.token_ids if tid in tokens]
        return payload


@dataclass
class Document:
    """Field-agnostic document built from OCR tokens."""

    width: int
    height: int
    lines: list[Line]
    tokens: list[DocumentToken]
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- lookups -------------------------------------------------------------
    @cached_property
    def tokens_by_id(self) -> dict[int, DocumentToken]:
        return {t.id: t for t in self.tokens}

    def token(self, token_id: int) -> DocumentToken | None:
        return self.tokens_by_id.get(token_id)

    def line(self, index: int) -> Line | None:
        if 0 <= index < len(self.lines):
            return self.lines[index]
        return None

    def line_of_token(self, token_id: int) -> Line | None:
        token = self.token(token_id)
        if token is None or token.line_index < 0:
            return None
        return self.line(token.line_index)

    def money_tokens(self) -> list[DocumentToken]:
        return [t for t in self.tokens if t.kind == KIND_MONEY]

    def money_values(self) -> list[str]:
        return [t.value_text for t in self.money_tokens()]

    def median_line_height(self) -> float:
        heights = [ln.height for ln in self.lines if ln.height > 0]
        if not heights:
            return 1.0
        heights.sort()
        mid = len(heights) // 2
        if len(heights) % 2:
            return float(heights[mid])
        return (heights[mid - 1] + heights[mid]) / 2.0

    def as_text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)

    def __iter__(self) -> Iterator[Line]:
        return iter(self.lines)

    def to_dict(self) -> dict[str, Any]:
        tokens = self.tokens_by_id
        return {
            "width": self.width,
            "height": self.height,
            "metadata": self.metadata,
            "lines": [ln.to_dict(tokens) for ln in self.lines],
        }


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------

# A bare integer with no decimal separator and no currency marker is usually a
# quantity or an item count ("1", "3"), not a price.  Anything below this and we
# refuse to call it money; 199 / 284 style integers are still accepted.
MIN_BARE_INTEGER_AMOUNT = 10


def _is_weak_integer(text: str, value) -> bool:
    stripped = normalize_text(text)
    has_separator = "." in stripped or "," in stripped
    if has_separator or has_currency_symbol(stripped):
        return False
    return value is not None and value == value.to_integral_value() and abs(value) < MIN_BARE_INTEGER_AMOUNT


def _token_kind(text: str) -> tuple[str, Any]:
    value = parse_money(text)
    if value is not None:
        if _is_weak_integer(text, value):
            return KIND_NUMERIC, None
        return KIND_MONEY, value
    # OCR frequently merges a label and its amount into one box
    # ("结算金额: 284.20 CNY", "裤子 199.00").
    embedded = embedded_money(text)
    if embedded is not None:
        return KIND_MONEY, embedded
    return KIND_TEXT, None


def group_into_lines(
    tokens: list[OCRToken],
    tolerance_ratio: float = 0.5,
) -> list[list[OCRToken]]:
    """Cluster OCR tokens into visual rows.

    Tokens are considered to share a row when their vertical centres are closer
    than ``tolerance_ratio * max(height_a, height_b)`` -- relative, never a hard
    pixel count, so the same code works on 300dpi scans and phone photos.
    """
    if not tokens:
        return []
    ordered = sorted(tokens, key=lambda t: (t.center_y, t.x1))
    lines: list[list[OCRToken]] = []
    current: list[OCRToken] = [ordered[0]]

    def row_center(row: list[OCRToken]) -> float:
        return sum(t.center_y for t in row) / len(row)

    def row_height(row: list[OCRToken]) -> int:
        return max(t.height for t in row)

    for token in ordered[1:]:
        same_row = abs(token.center_y - row_center(current)) < tolerance_ratio * max(
            token.height, row_height(current), 1
        )
        if same_row:
            current.append(token)
        else:
            lines.append(current)
            current = [token]
    lines.append(current)

    for row in lines:
        row.sort(key=lambda t: t.x1)
    return lines


def build_document(ocr: OCRResult, tolerance_ratio: float = 0.5) -> Document:
    """Turn raw OCR output into the field-agnostic Document representation."""
    rows = group_into_lines(ocr.tokens, tolerance_ratio=tolerance_ratio)
    doc_tokens: list[DocumentToken] = []
    lines: list[Line] = []

    for line_index, row in enumerate(rows):
        row_tokens: list[DocumentToken] = []
        for token in row:
            kind, value = _token_kind(token.text)
            dt = DocumentToken(
                id=token.id,
                text=token.text,
                normalized=normalize_text(token.text),
                confidence=token.confidence,
                bbox=token.bbox,
                kind=kind,
                money=value,
                line_index=line_index,
            )
            doc_tokens.append(dt)
            row_tokens.append(dt)
        bbox = geo.union_all([t.bbox for t in row_tokens])
        text = " ".join(t.normalized for t in row_tokens)
        lines.append(
            Line(
                index=line_index,
                token_ids=[t.id for t in row_tokens],
                bbox=bbox,
                text=text,
                normalized=text,
            )
        )

    document = Document(
        width=ocr.image_width,
        height=ocr.image_height,
        lines=lines,
        tokens=doc_tokens,
        metadata={
            "engine": ocr.engine,
            "engine_meta": ocr.engine_meta,
            "line_tolerance_ratio": tolerance_ratio,
        },
    )
    return document
