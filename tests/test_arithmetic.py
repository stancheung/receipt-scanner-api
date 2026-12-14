"""Arithmetic validation: sum(item prices) and balance checks."""

from receipt_extractor.config import ArithmeticConfig
from receipt_extractor.document.lines import build_document
from receipt_extractor.extraction.arithmetic import analyse, check_balance
from receipt_extractor.ocr.types import OCRResult, OCRToken


def _document(rows):
    tokens = []
    for index, (text, y) in enumerate(rows, start=1):
        tokens.append(OCRToken(id=index, text=text, confidence=0.95, bbox=(60, y, 600, y + 24)))
    return build_document(OCRResult(tokens=tokens, image_width=700, image_height=1400))


def test_item_sum_supports_the_total():
    document = _document([("裤子 199.00", 340), ("T恤衫 85.00", 400), ("纸袋 0.20", 460), ("总计 284.20", 700)])
    analysis = analyse(document)
    expressions = [r.to_dict()["expression"] for r in analysis.sum_relations]
    assert any("199.00 + 85.00 + 0.20 = 284.20" == e for e in expressions), expressions
    support, reasons = analysis.support("284.20")
    assert support >= 0.9
    assert reasons


def test_later_lines_cannot_be_addends_of_an_earlier_total():
    # a 优惠 0.00 printed below the total must not "explain" it
    document = _document([("总计 284.20", 700), ("优惠 0.00", 760), ("结算金额 284.20", 800)])
    analysis = analyse(document)
    assert analysis.support("284.20")[0] < 1.0
    for relation in analysis.sum_relations:
        assert all(int(tid) <= 1 for tid in relation.addend_token_ids), relation.to_dict()


def test_balance_check_with_discount_and_tax():
    config = ArithmeticConfig()
    ok, expression = check_balance("284.20", "285.20", discount="10.00", tax="11.00", config=config)
    assert ok, expression
    ok, _ = check_balance("284.20", "999.00", config=config)
    assert not ok


# ---------------------------------------------------------------------------
# one-item receipts and repeated amounts (real HK capture: 54.00 set meal)
# ---------------------------------------------------------------------------

def test_a_single_item_equal_to_the_printed_total_is_evidence():
    """``item 54.00`` on its own line + ``項目總計 54.00`` = two lines agreeing.

    Before this rule the addend pool required ``value < target`` and two addends,
    so a one-item receipt could never produce arithmetic evidence and its
    subtotal stayed below the gate (confidence 0.27, reported as uncertain).
    """
    document = _document(
        [("1. 慢煮雞胸套餐", 500), ("54.0", 520), ("項目總計: 54.0", 640)]
    )
    analysis = analyse(document)
    expressions = [r.to_dict()["expression"] for r in analysis.sum_relations]
    assert "54.00 = 54.00" in expressions, expressions
    assert analysis.support("54.00")[0] >= 0.9


def test_a_token_cannot_prove_itself():
    document = _document([("54.0", 520)])
    analysis = analyse(document)
    assert analysis.sum_relations == []
    assert analysis.support("54.00")[0] == 0.0


def test_a_single_addend_must_be_on_another_line():
    # two 54.00 tokens grouped into ONE line: neither may support the other
    document = _document([("54.0", 500), ("54.0", 505)])
    analysis = analyse(document)
    assert analysis.sum_relations == []


def test_single_item_support_can_be_switched_off():
    document = _document([("1. 慢煮雞胸套餐", 500), ("54.0", 520), ("項目總計: 54.0", 640)])
    analysis = analyse(document, ArithmeticConfig(single_item_support=False))
    assert analysis.sum_relations == []


def test_a_value_repeated_three_times_is_weak_support():
    """The repeated-value branch compared a Decimal to a str and never fired.

    All three lines are financial labels, so the item pool is empty and only the
    repetition signal is left.
    """
    document = _document(
        [("總計 54.0", 700), ("餘額 54.0", 740), ("結餘 54.0", 780)]
    )
    analysis = analyse(document)
    assert analysis.sum_relations == []
    support, reasons = analysis.support("54.00")
    assert support == 0.4
    assert any("repeated 3x" in r for r in reasons), reasons


def _tokens(*rows):
    """rows: (text, y, x) - lets a label and its value share one line."""
    tokens = []
    for index, (text, y, x) in enumerate(rows, start=1):
        tokens.append(
            OCRToken(id=index, text=text, confidence=0.96, bbox=(x, y, x + 120, y + 20))
        )
    return build_document(OCRResult(tokens=tokens, image_width=700, image_height=1400))


def test_a_discount_row_subtracts_and_balances_the_total():
    """Real Circle K capture: 7.50 + 7.50 - 4.50 + 7.00 + 7.00 + 7.00 = 31.50.

    The promo row is printed as ``-4.50``; parsing it as a positive item price
    made the receipt unbalanceable and the 7.00 items "proved" each other.
    """
    document = _tokens(
        ("7.5", 300, 500), ("7.5", 330, 500), ("-4.5", 360, 500),
        ("7.0", 390, 500), ("7.0", 420, 500), ("7.0", 450, 500),
        ("(Total):", 480, 60), ("31.5", 480, 500),
    )
    analysis = analyse(document)
    relations = [r for r in analysis.sum_relations if r.target_value == "31.50"]
    assert relations, [r.to_dict() for r in analysis.sum_relations]
    assert sorted(relations[0].addends) == sorted(
        ["7.50", "7.50", "7.00", "7.00", "7.00", "-4.50"]
    ), relations[0].to_dict()
    assert analysis.support("31.50")[0] >= 0.9


def test_a_value_is_not_spent_more_times_than_it_is_printed():
    # one 7.50 item must not be used twice to "prove" a 15.00 total
    document = _tokens(("7.50", 300, 500), ("(Total):", 400, 60), ("15.00", 400, 500))
    analysis = analyse(document)
    assert not any(r.target_value == "15.00" for r in analysis.sum_relations)


def test_traditional_totals_and_balance_lines_are_not_item_prices():
    document = _document(
        [("1. 慢煮雞胸套餐", 500), ("54.0", 520), ("項目總計: 54.0", 640), ("餘額: 748.0", 800)]
    )
    analysis = analyse(document)
    assert [v.value_str for v in analysis.item_prices] == ["54.00"]
