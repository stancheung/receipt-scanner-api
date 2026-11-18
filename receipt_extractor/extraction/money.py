"""Money handling: find monetary values, connect labels to nearby numbers.

Two extraction strategies, both geometry-aware:

1. ``label_nearby_number`` - a line (or token) matching a financial label, with
   the value taken from the same line, the immediately neighbouring lines, or a
   number that is horizontally aligned with the label.
2. ``money_value``          - a bare monetary value offered as its own
   candidate, ranked by shape/repetition/arithmetic support.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Iterable

from ..document import geometry as geo
from ..document.lines import KIND_MONEY, Document, DocumentToken, Line
from ..document.normalize import money_to_str, normalize_label, parse_money


# ---------------------------------------------------------------------------
# label index
# ---------------------------------------------------------------------------

@dataclass
class LabelIndex:
    """normalized label -> field name (plus every field that lists it)."""

    entries: dict[str, str] = field(default_factory=dict)
    raw: dict[str, list[str]] = field(default_factory=dict)
    # One printed label can name two fields: ``項目總計`` (item total) is both the
    # subtotal and the total on a receipt that prints nothing else.  ``entries``
    # keeps the first field for the legacy single-field callers; ``fields`` keeps
    # every field that listed the term, so a request for either one gets credit.
    fields: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_vocabulary(cls, vocabulary: dict[str, Any]) -> "LabelIndex":
        index = cls()
        for field_name, terms in (vocabulary.get("fields") or {}).items():
            for term in terms:
                key = normalize_label(term)
                if not key:
                    continue
                index.raw.setdefault(field_name, []).append(term)
                index.entries.setdefault(key, field_name)
                known = index.fields.get(key, ())
                if field_name not in known:
                    index.fields[key] = known + (field_name,)
        return index

    def _longest(self, label: str) -> tuple[str | None, float, str | None]:
        """Longest vocabulary term contained in ``label`` (exact match wins)."""
        field_name = self.entries.get(label)
        if field_name:
            return field_name, 1.0, label
        best: tuple[str | None, float, str | None] = (None, 0.0, None)
        for key, name in self.entries.items():
            if len(key) >= 2 and key in label:
                strength = 0.8 if len(key) >= 3 else 0.6
                if strength > best[1]:
                    best = (name, strength, key)
        return best

    def match(self, text: str) -> tuple[str | None, float, str | None]:
        """Return (field, strength, matched_term) for a line of text.

        Strength: 1.0 exact label, 0.8 label with extra text, 0.0 no match.
        """
        label = normalize_label(text)
        if not label:
            return None, 0.0, None
        return self._longest(label)

    def fields_for(self, text: str) -> tuple[tuple[str, ...], float, str | None]:
        """Every field the line's label could fill, with the match strength."""
        label = normalize_label(text)
        if not label:
            return (), 0.0, None
        field_name, strength, term = self._longest(label)
        if field_name is None or term is None:
            return (), 0.0, None
        return self.fields.get(term, (field_name,)), strength, term

    def match_longest(self, text: str) -> tuple[str | None, float, int]:
        """Same as :meth:`match` but also returns the length of the matched term.

        Used to separate ``小计`` from ``总计`` on the same line.
        """
        label = normalize_label(text)
        field_name, strength, term = self.match(text)
        return field_name, strength, len(term or "")


@dataclass
class MoneyCandidate:
    field: str
    value: str
    token_ids: list[int]
    bbox: tuple[int, int, int, int]
    method: str
    label_field: str | None = None
    label_token_ids: list[int] = field(default_factory=list)
    label_line_index: int | None = None
    matched_term: str | None = None
    label_strength: float = 0.0
    note: str = ""
    # every field the printed label could fill (``項目總計`` = subtotal AND total
    # on a receipt that prints nothing else); ``label_field`` is the first one
    label_fields: tuple[str, ...] = ()

    def label_field_for(self, field: str) -> str | None:
        """The label as seen by ``field``: own label if the term names it too."""
        if field in self.label_fields:
            return field
        return self.label_field

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "value": self.value,
            "token_ids": list(self.token_ids),
            "label_token_ids": list(self.label_token_ids),
            "bbox": list(self.bbox),
            "method": self.method,
            "label_field": self.label_field,
            "matched_term": self.matched_term,
            "label_strength": round(self.label_strength, 3),
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _value_tokens(line: Line, document: Document, exclude: Iterable[int] = ()) -> list[DocumentToken]:
    excluded = set(exclude)
    out = []
    for token_id in line.token_ids:
        if token_id in excluded:
            continue
        token = document.token(token_id)
        if token is not None and token.kind == KIND_MONEY:
            out.append(token)
    return out


def _money_tokens_in_line(line: Line, document: Document) -> list[DocumentToken]:
    return _value_tokens(line, document)


def line_label_text(line: Line, document: Document) -> str:
    """The textual part of a line: everything except its money tokens.

    ``"小计 284.20"`` -> ``"小计"`` so that the label lookup can match exactly
    instead of falling back to a fuzzy "contains" match.
    """
    text_parts = [
        document.token(tid).normalized
        for tid in line.token_ids
        if document.token(tid) is not None and document.token(tid).kind != KIND_MONEY
    ]
    joined = " ".join(part for part in text_parts if part).strip()
    return joined or line.text


def _line_label_field(line: Line, document: Document, labels: LabelIndex) -> tuple[str | None, float, str | None]:
    """Field of the *labelled* part of a line, ignoring its numeric tokens."""
    return labels.match(line_label_text(line, document))


def _nearest_number_line(
    document: Document,
    start_index: int,
    direction: int,
    labels: LabelIndex,
    max_lines: int = 2,
) -> tuple[Line, list[DocumentToken]] | None:
    """Walk up/down from ``start_index`` to the first line holding a value."""
    index = start_index + direction
    steps = 0
    while 0 <= index < len(document.lines) and steps < max_lines:
        line = document.lines[index]
        tokens = _money_tokens_in_line(line, document)
        if tokens:
            other_field, strength, _ = _line_label_field(line, document, labels)
            if other_field and strength >= 0.8 and other_field not in (None,):
                # the neighbouring line has its own label: do not steal its value
                return None
            return line, tokens
        index += direction
        steps += 1
    return None


# ---------------------------------------------------------------------------
# main extraction
# ---------------------------------------------------------------------------

def extract_money_candidates(
    document: Document,
    labels: LabelIndex,
    fields: Iterable[str] | None = None,
    max_candidates: int = 40,
) -> list[MoneyCandidate]:
    """All labelled-money candidates for the requested fields."""
    wanted = set(fields) if fields else None
    candidates: list[MoneyCandidate] = []

    for line in document.lines:
        label_text = line_label_text(line, document)
        fields_here, strength, term = labels.fields_for(label_text)
        if not fields_here or strength == 0.0:
            continue
        if wanted is not None:
            fields_here = tuple(f for f in fields_here if f in wanted)
            if not fields_here:
                continue
        field_name = fields_here[0]

        # 1. same line: number tokens to the right of / after the label
        label_token_ids = [
            tid
            for tid in line.token_ids
            if (document.token(tid) is not None and document.token(tid).kind != KIND_MONEY)
        ]
        same_line_values = _money_tokens_in_line(line, document)
        # ignore values inside the label text itself (e.g. "总计 3 件")
        for token in same_line_values:
            candidates.append(
                MoneyCandidate(
                    field=field_name,
                    value=token.value_text,
                    token_ids=[token.id],
                    bbox=token.bbox,
                    method="label_nearby_number",
                    label_field=field_name,
                    label_token_ids=label_token_ids,
                    label_line_index=line.index,
                    matched_term=term,
                    label_strength=strength,
                    note="same_line",
                    label_fields=fields_here,
                )
            )

        # 2. horizontally aligned number on another line (column layouts)
        if not same_line_values:
            for other in document.lines:
                if other.index == line.index:
                    continue
                if not geo.row_aligned(line.bbox, other.bbox, tolerance_ratio=0.6):
                    continue
                tokens = _money_tokens_in_line(other, document)
                if not tokens:
                    continue
                candidates.append(
                    MoneyCandidate(
                        field=field_name,
                        value=tokens[0].value_text,
                        token_ids=[tokens[0].id],
                        bbox=tokens[0].bbox,
                        method="label_nearby_number",
                        label_field=field_name,
                        label_token_ids=label_token_ids,
                        label_line_index=line.index,
                        matched_term=term,
                        label_strength=strength * 0.9,
                        note="row_aligned",
                        label_fields=fields_here,
                    )
                )

        # 3. adjacent lines
        for direction, note in ((-1, "previous_line"), (1, "next_line")):
            found = _nearest_number_line(document, line.index, direction, labels)
            if not found:
                continue
            other_line, tokens = found
            for token in tokens:
                candidates.append(
                    MoneyCandidate(
                        field=field_name,
                        value=token.value_text,
                        token_ids=[token.id],
                        bbox=token.bbox,
                        method="label_nearby_number",
                        label_field=field_name,
                        label_token_ids=label_token_ids,
                        label_line_index=line.index,
                        matched_term=term,
                        label_strength=strength * (0.75 if note == "previous_line" else 0.7),
                        note=note,
                        label_fields=fields_here,
                    )
                )

    # 4. bare values: every monetary token is a (usually weak) candidate for
    #    every requested field.  When the value's own line carries a label, that
    #    label is attached as evidence - including when it names a *different*
    #    field, which the scorer then penalises instead of silently ignoring
    #    (plan section 9: 总计 is not 小计).
    if wanted:
        for token in document.money_tokens():
            line = document.line_of_token(token.id)
            label_field = label_strength = None
            matched_term = None
            label_line_index = None
            label_fields: tuple[str, ...] = ()
            if line is not None:
                label_fields, found_strength, found_term = labels.fields_for(
                    line_label_text(line, document)
                )
                if label_fields:
                    label_field = label_fields[0]
                    label_strength = found_strength
                    matched_term = found_term
                    label_line_index = line.index
            for field_name in wanted:
                candidates.append(
                    MoneyCandidate(
                        field=field_name,
                        value=token.value_text,
                        token_ids=[token.id],
                        bbox=token.bbox,
                        method="money_value",
                        label_field=label_field,
                        matched_term=matched_term,
                        label_strength=label_strength or 0.0,
                        label_line_index=label_line_index,
                        note="unlabelled",
                        label_fields=label_fields,
                    )
                )

    # deduplicate on (field, value, token_ids): a labelled association beats the
    # bare "money_value" version of the same token.
    best: dict[tuple, MoneyCandidate] = {}
    order: list[tuple] = []
    for candidate in candidates:
        key = (candidate.field, candidate.value, tuple(candidate.token_ids))
        current = best.get(key)
        if current is None:
            best[key] = candidate
            order.append(key)
            continue
        if candidate.method != "money_value" and current.method == "money_value":
            best[key] = candidate
        elif candidate.label_strength > current.label_strength:
            best[key] = candidate
    unique = [best[key] for key in order]
    return unique[:max_candidates]


def collect_item_prices(document: Document, exclude_token_ids: Iterable[int] = ()) -> list[DocumentToken]:
    """Item-line prices: money tokens on lines that are not financial labels.

    Used by the arithmetic validator to test ``sum(items) ≈ total``.
    """
    excluded = set(exclude_token_ids)
    prices: list[DocumentToken] = []
    for line in document.lines:
        tokens = [t for t in _money_tokens_in_line(line, document) if t.id not in excluded]
        if not tokens:
            continue
        text_tokens = [document.token(tid) for tid in line.token_ids]
        text_only = " ".join(
            t.normalized for t in text_tokens if t is not None and t.kind != KIND_MONEY
        ).strip()
        # label lines are not item lines
        if text_only and _looks_like_label_line(text_only):
            continue
        # OCR often merges the label and the amount into one token ("合计
        # 154.00", "服务费 10.12").  Such a token still names a financial line,
        # and using it as an "item price" lets the arithmetic validator claim
        # e.g. subtotal + service_charge = total as if it were sum(items):
        # a totals chain, not an item sum.  Check the money token's raw text
        # too, so merged totals are never addends.
        if any(t.text and _looks_like_label_line(t.text) for t in tokens):
            continue
        prices.extend(tokens)
    return prices


_LABEL_HINTS = (
    "小计", "总计", "合计", "应付", "实付", "结算", "优惠", "折扣", "税", "服务费",
    "找零", "subtotal", "total", "discount", "tax", "service", "change", "voucher",
    # Traditional Chinese receipts print 總計/合計/餘額; without these the totals
    # line itself was counted as an "item price" (real HK capture: the 項目總計
    # amount became an addend, and the card balance 餘額 became another).
    "小計", "總計", "合計", "應付", "實付", "結算", "優惠", "折扣", "稅", "服務費",
    "找零", "餘額", "總額", "結餘", "金額",
)


def _looks_like_label_line(text: str) -> bool:
    label = normalize_label(text)
    return any(normalize_label(hint) in label for hint in _LABEL_HINTS)
