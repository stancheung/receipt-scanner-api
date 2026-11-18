"""The geometry renderer that gives markdown-less backends a page view."""

from receipt_extractor.document.lines import build_document
from receipt_extractor.document.markdown import render_markdown
from receipt_extractor.ocr.types import OCRResult, OCRToken


def _token(index, text, bbox, confidence=0.9):
    return OCRToken(id=index, text=text, confidence=confidence, bbox=bbox)


def _document(tokens, width=700, height=1000):
    ocr = OCRResult(tokens=tokens, image_width=width, image_height=height, engine="test")
    return build_document(ocr)


def _row(y, *cells, left=60, right=620, height=24, first_id=1):
    """One visual row: cells laid out from ``left`` with wide gaps between."""
    tokens = []
    x = left
    for index, (text, width) in enumerate(cells, start=first_id):
        tokens.append(_token(index, text, (x, y, x + width, y + height)))
        x += width + 200
    return tokens


def test_lines_become_paragraphs_in_reading_order():
    document = _document(
        [_token(1, "ZARA", (200, 40, 400, 92)), _token(2, "284.20", (200, 300, 380, 324))]
    )
    assert render_markdown(document) == "ZARA\n\n284.20"


def test_a_wide_gap_splits_a_row_into_table_cells():
    document = _document(_row(300, ("TOTAL", 100), ("54.00", 120), height=24))
    assert render_markdown(document) == (
        "<table>\n<tr><td>TOTAL</td><td>54.00</td></tr>\n</table>"
    )


def test_nearby_tokens_stay_one_cell():
    document = _document(
        [
            _token(1, "10001504", (60, 300, 160, 330)),
            _token(2, "0992932871001", (170, 301, 300, 329)),
        ]
    )
    assert render_markdown(document) == "10001504 0992932871001"


def test_consecutive_multi_cell_rows_share_one_table():
    document = _document(
        _row(300, ("TOTAL", 100), ("54.00", 120))
        + _row(340, ("PAID", 90), ("54.00", 120), first_id=3)
    )
    assert render_markdown(document) == (
        "<table>\n"
        "<tr><td>TOTAL</td><td>54.00</td></tr>\n"
        "<tr><td>PAID</td><td>54.00</td></tr>\n"
        "</table>"
    )


def test_a_paragraph_closes_the_table_before_it():
    document = _document(
        _row(300, ("TOTAL", 100), ("54.00", 120))
        + [_token(3, "謝謝惠顧", (200, 360, 400, 384))]
        + _row(400, ("DATE", 80), ("2026/10/21", 160))
    )
    markdown = render_markdown(document)
    assert markdown.count("<table>") == 2
    assert "\n\n謝謝惠顧\n\n" in markdown


def test_overlapping_boxes_do_not_split_or_reorder_the_text():
    # line grouping can hand over two boxes that overlap in x; the wider right
    # edge must not turn the negative gap into a cell split
    document = _document(
        [
            _token(1, "TSP", (60, 300, 300, 330)),
            _token(2, "数量", (100, 301, 260, 329)),
        ]
    )
    assert render_markdown(document) == "TSP 数量"


def test_text_is_not_html_escaped_here():
    # static/index.html escapes the whole markdown before re-enabling table tags;
    # escaping again here would show the entities literally
    document = _document([_token(1, "A & B", (60, 300, 160, 330))])
    assert render_markdown(document) == "A & B"


def test_an_empty_page_renders_empty_string():
    assert render_markdown(_document([])) == ""
