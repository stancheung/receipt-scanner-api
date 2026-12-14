"""Arithmetic reasoning.

The receipts do not arrive as structured data, but they *obey arithmetic*.  If
``199.00 + 85.00 + 0.20 == 284.20`` appears on the page, ``284.20`` is not just
a number any more - it is the sum of the item lines, i.e. strong evidence for
the merchandise total.

V1 implements exactly two checks:
  * ``sum(items) ≈ candidate``            (subset-sum search over item prices)
  * ``subtotal - discount + tax ≈ total`` (balance check between labelled values)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Iterable

from ..config import ArithmeticConfig
from ..document.lines import Document, DocumentToken
from ..document.normalize import parse_money
from .money import collect_item_prices


@dataclass
class MoneyValue:
    """A distinct monetary value with every place it occurs."""

    value: Decimal
    value_str: str
    token_ids: list[int] = field(default_factory=list)
    first_token_id: int = 0

    @property
    def occurrences(self) -> int:
        return len(self.token_ids)


@dataclass
class SumRelation:
    target_value: str
    target_token_ids: list[int]
    addends: list[str]
    addend_token_ids: list[int]
    delta: float
    exact: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_value": self.target_value,
            "target_token_ids": list(self.target_token_ids),
            "addends": list(self.addends),
            "addend_token_ids": list(self.addend_token_ids),
            "delta": round(self.delta, 4),
            "exact": self.exact,
            "expression": " + ".join(self.addends) + f" = {self.target_value}",
        }


@dataclass
class Analysis:
    """Everything arithmetic can say about one document."""

    values: list[MoneyValue] = field(default_factory=list)
    sum_relations: list[SumRelation] = field(default_factory=list)
    item_prices: list[MoneyValue] = field(default_factory=list)

    def support(self, value: str, token_ids: list[int] | None = None) -> tuple[float, list[str]]:
        """Evidence score in [0, 1] that ``value`` is a *final* amount.

        ``token_ids`` restricts sum-relation evidence to relations targeting one
        of these tokens: when the same amount is printed twice (e.g. ``TAX
        3.52`` and a cramped ``SUBTOTAL`` row read from a skewed photo), the
        arithmetic proof found for one token must not bolster the other.
        """
        normalized = _canonical(value)
        if normalized is None:
            return 0.0, []
        reasons: list[str] = []
        score = 0.0
        for relation in self.sum_relations:
            if relation.target_value != normalized:
                continue
            if token_ids is not None and not set(token_ids) & set(relation.target_token_ids):
                continue
            score = max(score, 1.0 if relation.exact else 0.7)
            reasons.append(f"sum of items: {(' + '.join(relation.addends))} = {relation.target_value}")
        for money_value in self.values:
            # compare canonical *strings*: ``money_value.value`` is a Decimal, so
            # ``money_value.value == "54.00"`` was always False and this branch
            # never fired (found on a real receipt whose amount appears 4x).
            if money_value.value_str == normalized and money_value.occurrences >= 3:
                score = max(score, 0.4)
                reasons.append(f"value repeated {money_value.occurrences}x on the receipt")
        return min(1.0, score), reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "values": [
                {"value": v.value_str, "token_ids": v.token_ids, "occurrences": v.occurrences}
                for v in self.values
            ],
            "item_prices": [v.value_str for v in self.item_prices],
            "sum_relations": [r.to_dict() for r in self.sum_relations],
        }


def _canonical(value: str) -> str | None:
    parsed = parse_money(value)
    if parsed is None:
        return None
    return f"{parsed:.2f}"


def collect_money_values(document: Document) -> list[MoneyValue]:
    grouped: dict[str, MoneyValue] = {}
    for token in document.money_tokens():
        key = token.value_text
        entry = grouped.get(key)
        if entry is None:
            grouped[key] = MoneyValue(
                value=token.money,
                value_str=key,
                token_ids=[token.id],
                first_token_id=token.id,
            )
        else:
            entry.token_ids.append(token.id)
    return sorted(grouped.values(), key=lambda v: v.first_token_id)


def _item_values(document: Document, limit: int = 30) -> tuple[list[MoneyValue], list[int]]:
    tokens = collect_item_prices(document)
    tokens = tokens[:limit]
    grouped: dict[str, MoneyValue] = {}
    for token in tokens:
        key = token.value_text
        entry = grouped.get(key)
        if entry is None:
            grouped[key] = MoneyValue(token.money, key, [token.id], token.id)
        else:
            entry.token_ids.append(token.id)
    return list(grouped.values()), [t.id for t in tokens]


def _single_item_relation(
    document: Document,
    target: Any,
    item_values: list[MoneyValue],
    cfg: ArithmeticConfig,
    item_lines: set[int] | None = None,
) -> SumRelation | None:
    """``item = total`` on a one-item receipt: the shopper's simplest proof.

    The multi-item search requires ``value < target`` and ``min_item_sum``
    addends, so a receipt with a single item priced exactly at its total - a set
    meal, a coffee - could never produce arithmetic evidence, and its subtotal
    was stuck below the gate even when OCR read both lines perfectly (real
    capture: item 54.00, ``項目總計`` 54.00, subtotal stuck at confidence 0.27).

    This is not circular evidence: it needs a *different* token, on a
    *different* line, that is part of the item pool - i.e. two printed lines
    agreeing - and the exact amount, not a tolerance match.  A token may never
    prove itself: ``first_token_id < target.id`` plus the different-line check
    keep the candidate's own occurrence out.

    ``item_lines`` additionally requires the *target* to sit on a totals/label
    line.  Without it two ordinary item lines priced the same "proved" each
    other: on a real Circle K receipt three 7.00 items produced
    ``7.00 = 7.00``, which lifted a wrong 7.00 candidate to 0.51 while the real
    total was 31.50.
    """
    target_value = target.money
    target_line = document.line_of_token(target.id)
    if target_line is None:
        return None
    if item_lines and target_line.index in item_lines:
        return None
    for item in item_values:
        if item.value != target_value or item.first_token_id >= target.id:
            continue
        addend_line = document.line_of_token(item.first_token_id)
        if addend_line is None or addend_line.index == target_line.index:
            continue
        return SumRelation(
            target_value=f"{target_value:.2f}",
            target_token_ids=[target.id],
            addends=[f"{item.value:.2f}"],
            addend_token_ids=[item.first_token_id],
            delta=0.0,
            exact=True,
        )
    return None


def find_sum_relations(
    document: Document,
    config: ArithmeticConfig | None = None,
    max_addends: int | None = None,
) -> tuple[list[SumRelation], list[MoneyValue]]:
    """Search for ``addend + addend + ... ≈ target`` relationships.

    Only addends that appear *before* the target in reading order are accepted,
    which removes the classic false positive of a ``优惠 0.00`` line printed
    after the total.  Negative lines (``-4.50`` on a promo row) are addends too:
    without them a receipt with a discount could never balance, and the real
    Circle K capture (7.50 + 7.50 - 4.50 + 7.00 + 7.00 + 7.00 = 31.50) found no
    proof for its printed total.
    """
    cfg = config or ArithmeticConfig()
    max_addends = max_addends if max_addends is not None else cfg.max_addends
    values = collect_money_values(document)
    item_values, item_token_ids = _item_values(document)
    if not item_values:
        return [], item_values
    item_lines = {
        document.token(tid).line_index
        for tid in item_token_ids
        if document.token(tid) is not None
    }

    relations: list[SumRelation] = []
    for target in document.money_tokens():
        if target.money is None:
            continue
        target_value = target.money
        pool = [
            v for v in item_values
            if v.value != 0 and v.first_token_id < target.id and v.value < target_value
        ]
        tolerance = cfg.tolerance_for(float(target_value))
        best = (
            _single_item_relation(document, target, item_values, cfg, item_lines)
            if cfg.single_item_support
            else None
        )
        if best is not None:
            relations.append(best)
            continue
        if len(pool) < cfg.min_item_sum:
            continue
        best: SumRelation | None = None
        # cap the pool: receipts with 40 items do not need exhaustive search
        pool = sorted(pool, key=lambda v: -v.value)[:12]
        # Expand each distinct value into one entry per occurrence: a value may
        # not be spent more times than the receipt prints it.  With plain
        # combinations_with_replacement the Circle K capture "proved" its 31.50
        # as 7.50 + 7.50 + 7.50 + 4.50 + 4.50 - three copies of a price printed
        # twice, plus the discount added instead of subtracted.
        expanded: list[MoneyValue] = []
        for value in pool:
            for token_id in value.token_ids[: max(1, value.occurrences)]:
                expanded.append(
                    MoneyValue(
                        value=value.value,
                        value_str=value.value_str,
                        token_ids=[token_id],
                        first_token_id=token_id,
                    )
                )
        pool = expanded
        for size in range(cfg.min_item_sum, max_addends + 1):
            for combo in itertools.combinations(pool, size):
                total = sum((c.value for c in combo), Decimal("0"))
                delta = float(abs(total - target_value))
                if delta > tolerance:
                    continue
                addend_ids: list[int] = []
                for item in combo:
                    addend_ids.append(item.first_token_id)
                if max(addend_ids) >= target.id:
                    continue
                relation = SumRelation(
                    target_value=f"{target_value:.2f}",
                    target_token_ids=[target.id],
                    addends=[f"{c.value:.2f}" for c in combo],
                    addend_token_ids=addend_ids,
                    delta=delta,
                    exact=delta <= cfg.abs_tolerance,
                )
                # prefer exact matches and richer (more addends) explanations
                if best is None or (relation.exact, len(relation.addends)) > (best.exact, len(best.addends)):
                    best = relation
            if best is not None and best.exact:
                break
        if best is not None:
            relations.append(best)

    # deduplicate by target value (keep the best explanatory relation per target)
    deduped: dict[str, SumRelation] = {}
    for relation in relations:
        current = deduped.get(relation.target_value)
        if current is None or (relation.exact, len(relation.addends)) > (current.exact, len(current.addends)):
            deduped[relation.target_value] = relation
    return list(deduped.values()), item_values


def analyse(document: Document, config: ArithmeticConfig | None = None) -> Analysis:
    cfg = config or ArithmeticConfig()
    relations, item_values = find_sum_relations(document, cfg)
    return Analysis(
        values=collect_money_values(document),
        sum_relations=relations,
        item_prices=item_values,
    )


def check_balance(
    subtotal: str | None,
    total: str | None,
    discount: str | None = None,
    tax: str | None = None,
    service_charge: str | None = None,
    config: ArithmeticConfig | None = None,
) -> tuple[bool, str]:
    """``subtotal - discount + tax + service ≈ total``."""
    cfg = config or ArithmeticConfig()
    sub = parse_money(subtotal) if subtotal else None
    tot = parse_money(total) if total else None
    if sub is None or tot is None:
        return False, "need both subtotal and total to balance"
    disc = parse_money(discount) if discount else Decimal("0")
    tax_value = parse_money(tax) if tax else Decimal("0")
    service = parse_money(service_charge) if service_charge else Decimal("0")
    expected = sub - (disc or Decimal("0")) + (tax_value or Decimal("0")) + (service or Decimal("0"))
    delta = abs(expected - tot)
    ok = delta <= Decimal(str(cfg.tolerance_for(float(tot))))
    expression = (
        f"{sub} - {disc or 0} + {tax_value or 0} + {service or 0} = {expected} vs total {tot}"
    )
    return ok, expression
