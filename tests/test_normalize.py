"""Normalisation and money parsing."""

from receipt_extractor.document.normalize import (
    money_candidates_in_text,
    money_to_str,
    normalize_label,
    normalize_text,
    parse_money,
)


def test_fullwidth_becomes_halfwidth_without_losing_the_raw_form():
    assert normalize_text("￥284.20") == "¥284.20"
    assert normalize_text("ＲＭＢ 284.20") == "RMB 284.20"


def test_whitespace_is_collapsed():
    assert normalize_text(" 小计\u3000 284.20 ") == "小计 284.20"


def test_label_normalisation_matches_common_receipt_spellings():
    assert normalize_label("Sub-Total:") == "subtotal"
    assert normalize_label("小计：") == "小计"
    assert normalize_label("SUB  TOTAL") == "subtotal"


def test_money_variants_parse_to_the_same_value():
    for raw in ["284.20", "284,20", "¥284.20", "￥284.20", "CNY 284.20", "284.20 CNY", "284.20元"]:
        value = parse_money(raw)
        assert value is not None, raw
        assert money_to_str(value) == "284.20", raw


def test_thousands_separators():
    assert money_to_str(parse_money("1,234.56")) == "1234.56"
    assert money_to_str(parse_money("1.234,56")) == "1234.56"


def test_discount_rows_parse_as_negative():
    """A promo/discount row must subtract, not add (real Circle K capture)."""
    assert money_to_str(parse_money("-4.5")) == "-4.50"
    assert money_to_str(parse_money("- 4.50")) == "-4.50"
    assert money_to_str(parse_money("-$4.50")) == "-4.50"
    assert money_to_str(parse_money("4.50-")) == "-4.50"      # accounting style
    # a dash used as a separator/bullet is not a sign
    assert money_to_str(parse_money("284.20")) == "284.20"
    assert money_to_str(parse_money("$54.0")) == "54.00"


def test_non_money_strings_are_rejected():
    for raw in ["2023/6/26", "19:48", "3957 035251 03", "248061", "0755 82801103", "12%"]:
        assert parse_money(raw) is None, raw


def test_money_candidates_inside_a_longer_string():
    assert money_candidates_in_text("合计 284.20 元") == ["284.20"]
