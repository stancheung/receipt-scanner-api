"""Money candidates: label -> number association and semantic mismatch."""

import pytest

from receipt_extractor.document.lines import build_document
from receipt_extractor.extraction.candidates import (
    default_field_specs,
    generate_candidates,
    semantic_mismatch,
)
from receipt_extractor.extraction.money import LabelIndex, extract_money_candidates
from receipt_extractor.config import load_vocabulary
from receipt_extractor.ocr.types import OCRResult, OCRToken

VOCAB = load_vocabulary()


def _document(rows):
    """rows: (text, y, x) -> one logical line per row."""
    tokens = []
    for index, (text, y, x) in enumerate(rows, start=1):
        tokens.append(OCRToken(id=index, text=text, confidence=0.96, bbox=(x, y, x + 160, y + 24)))
    return build_document(OCRResult(tokens=tokens, image_width=700, image_height=1400))


def test_label_on_the_same_line_claims_the_number():
    document = _document([("小计", 400, 60), ("284.20", 400, 460)])
    labels = LabelIndex.from_vocabulary(VOCAB)
    candidates = extract_money_candidates(document, labels, fields=["subtotal"])
    labelled = [c for c in candidates if c.method == "label_nearby_number" and c.note == "same_line"]
    assert labelled
    assert labelled[0].value == "284.20"
    assert labelled[0].label_field == "subtotal"
    assert labelled[0].label_strength == 1.0


def test_label_above_the_number_associates_across_lines():
    document = _document([("总计", 700, 60), ("284.20", 730, 460)])
    labels = LabelIndex.from_vocabulary(VOCAB)
    candidates = extract_money_candidates(document, labels, fields=["total"])
    assert any(c.method == "label_nearby_number" and c.value == "284.20" for c in candidates)


def test_total_value_asked_as_subtotal_is_penalised_not_silently_accepted():
    document = _document([("总计", 700, 60), ("284.20", 700, 460)])
    specs = default_field_specs(["subtotal"])
    candidates = generate_candidates(document, specs, VOCAB)
    top = candidates["subtotal"][0]
    assert top.value == "284.20"
    assert semantic_mismatch(top), top.reasons
    assert "label_semantics_mismatch" in top.features


def test_explicit_subtotal_beats_total_for_the_subtotal_field():
    document = _document([
        ("小计", 700, 60), ("284.20", 700, 460),
        ("总计", 760, 60), ("300.00", 760, 460),
    ])
    specs = default_field_specs(["subtotal"])
    candidates = generate_candidates(document, specs, VOCAB)
    assert candidates["subtotal"][0].value == "284.20"
    assert candidates["subtotal"][0].confidence > 0.8


def test_label_lookup_handles_mixed_case_and_punctuation():
    labels = LabelIndex.from_vocabulary(VOCAB)
    field_name, strength, _ = labels.match("Sub-Total:  284.20")
    assert field_name == "subtotal"
    assert strength > 0


def test_one_printed_label_can_fill_two_fields():
    """``項目總計`` (item total) names both the subtotal and the total on a receipt
    that prints nothing else.  Whichever field is asked, it counts as that
    field's own label - a duplicate vocabulary entry must not be inert."""
    vocab = {"fields": {"subtotal": ["項目總計"], "total": ["項目總計"]}}
    document = _document([("項目總計", 700, 60), ("31.50", 700, 460)])
    labels = LabelIndex.from_vocabulary(vocab)

    fields_here, strength, _ = labels.fields_for("項目總計")
    assert set(fields_here) == {"subtotal", "total"}
    assert strength == 1.0
    assert labels.match("項目總計")[0] == "subtotal"   # first entry stays primary

    for field in ("subtotal", "total"):
        specs = default_field_specs([field])
        top = generate_candidates(document, specs, vocab)[field][0]
        assert top.value == "31.50"
        assert not semantic_mismatch(top), top.reasons
        assert top.confidence > 0.8


# ---------------------------------------------------------------------------
# rebalanced arithmetic weight contract (see extraction/scoring.py)
# ---------------------------------------------------------------------------

from receipt_extractor.document.lines import build_document as _build_doc  # noqa: E402
from receipt_extractor.extraction.scoring import score_money_candidate  # noqa: E402


def _arith_feature(*, label_field, label_strength, arithmetic_support):
    """The arithmetic contribution recorded by the scorer, before any clamp -
    the exact weight contract."""
    doc = _build_doc(OCRResult(tokens=[OCRToken(id=1, text="dummy", confidence=0.9,
                                                bbox=(300, 300, 460, 324))],
                               image_width=700, image_height=700))
    breakdown = score_money_candidate(
        value="284.20", token_ids=[1], document=doc,
        label_match_strength=label_strength, label_field=label_field,
        field="subtotal", method="label_nearby_number",
        arithmetic_support=arithmetic_support, occurrence_count=1,
        label_line_index=None,
    )
    return breakdown.features.get("arithmetic", 0.0)


def test_arithmetic_weight_is_stronger_for_a_mismatched_label():
    """The rebalance: an exact item-sum must outweigh the -0.20 label-semantics
    penalty, or the Zara-shaped case (total-labelled, arithmetically proven)
    can never clear the subtotal gate."""
    assert _arith_feature(label_field="total", label_strength=0.6, arithmetic_support=1.0) == 0.45


def test_arithmetic_weight_stays_modest_for_unlabelled_values():
    """real/1 regression guard: on dense receipts two item prices summing to a
    third are ordinary (1.59 + 0.89 = 2.49).  An unlabelled subset-sum must not
    receive the full bonus, or it would outrank the labelled subtotal."""
    assert _arith_feature(label_field=None, label_strength=0.0, arithmetic_support=1.0) == 0.25


def _breakdown(*, arithmetic_support):
    doc = _build_doc(OCRResult(tokens=[OCRToken(id=1, text="dummy", confidence=0.9,
                                                bbox=(300, 300, 460, 324))],
                               image_width=700, image_height=700))
    return score_money_candidate(
        value="31.50", token_ids=[1], document=doc,
        label_match_strength=1.0, label_field="total", field="subtotal",
        method="label_nearby_number",
        arithmetic_support=arithmetic_support, occurrence_count=1,
        label_line_index=None,
    )


def test_an_exact_item_sum_resolves_the_cross_label_penalty():
    """Headroom: when the items sum *exactly* to the printed total there is no
    room for an adjustment between the two, so a total-labelled figure needs no
    -0.20 penalty to be read as the subtotal (real Circle K capture: 0.59 -> 0.79
    against a 0.55 gate)."""
    exact = _breakdown(arithmetic_support=1.0)
    loose = _breakdown(arithmetic_support=0.0)
    assert "label_semantics_mismatch" not in exact.features
    assert loose.features["label_semantics_mismatch"] == -0.20
    # without the exact proof the penalty still applies, test included so the
    # waiver can never silently become "no penalty for mismatched labels"
    assert exact.score - loose.score == pytest.approx(0.65)


def test_arithmetic_weight_stays_modest_for_an_own_label():
    """real/17 guard: a correctly labelled subtotal that also matches an item
    subset must not double-count into near-certainty; the label already carries
    it, the arithmetic adds the modest historical bonus."""
    assert _arith_feature(label_field="subtotal", label_strength=0.7, arithmetic_support=1.0) == 0.25


def test_mismatched_label_arithmetic_sum_clears_the_subtotal_gate():
    """End contract of the rebalance: exact support + mismatched label must land
    above the subtotal gate (0.55) with realistic extra terms."""
    doc = _build_doc(OCRResult(tokens=[OCRToken(id=1, text="284.20", confidence=0.997,
                                                bbox=(479, 397, 530, 419))],
                               image_width=800, image_height=1067))
    breakdown = score_money_candidate(
        value="284.20", token_ids=[1], document=doc,
        label_match_strength=0.6, label_field="total", field="subtotal",
        method="label_nearby_number", arithmetic_support=1.0,
        occurrence_count=4, label_line_index=0,
    )
    breakdown.clamp()
    assert breakdown.score >= 0.55, breakdown.reasons
