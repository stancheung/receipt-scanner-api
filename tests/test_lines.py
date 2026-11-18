"""Line grouping keeps geometry and uses a relative tolerance."""

from receipt_extractor.document.lines import KIND_MONEY, build_document, group_into_lines
from receipt_extractor.ocr.types import OCRResult, OCRToken


def _token(index, text, bbox, confidence=0.9):
    return OCRToken(id=index, text=text, confidence=confidence, bbox=bbox)


def test_tokens_on_the_same_row_are_grouped_and_sorted_by_x():
    tokens = [
        _token(1, "284.20", (500, 100, 600, 124)),
        _token(2, "小计", (60, 102, 150, 126)),
    ]
    rows = group_into_lines(tokens)
    assert len(rows) == 1
    assert [t.text for t in rows[0]] == ["小计", "284.20"]


def test_separate_rows_stay_separate():
    tokens = [
        _token(1, "总计", (60, 100, 150, 124)),
        _token(2, "284.20", (500, 300, 600, 324)),
    ]
    rows = group_into_lines(tokens)
    assert len(rows) == 2


def test_tolerance_is_relative_to_token_height():
    # identical 25px centre offset: one row for tall text, two rows for small
    # text, because the tolerance scales with the token height (no hard pixels)
    tall = [_token(1, "A", (0, 0, 40, 60)), _token(2, "B", (60, 25, 100, 85))]
    small = [_token(1, "A", (0, 0, 40, 16)), _token(2, "B", (60, 25, 100, 41))]
    assert len(group_into_lines(tall, tolerance_ratio=0.5)) == 1
    assert len(group_into_lines(small, tolerance_ratio=0.5)) == 2


def test_document_marks_money_tokens_and_keeps_ids():
    tokens = [_token(7, "284.20", (500, 100, 600, 124), 0.98)]
    ocr = OCRResult(tokens=tokens, image_width=700, image_height=1000, engine="test")
    document = build_document(ocr)
    assert document.tokens[0].kind == KIND_MONEY
    assert document.tokens[0].id == 7
    assert document.tokens[0].value_text == "284.20"
    assert document.lines[0].token_ids == [7]
