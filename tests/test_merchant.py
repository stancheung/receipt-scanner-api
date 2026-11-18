"""Merchant heuristics prefer the brand and reject address/date/phone lines."""

from receipt_extractor.document.lines import build_document
from receipt_extractor.extraction.merchant import extract_merchant_candidates, merge_multiline_merchant
from receipt_extractor.ocr.types import OCRResult, OCRToken


def _document(rows):
    tokens = []
    for index, (text, y, height) in enumerate(rows, start=1):
        tokens.append(OCRToken(id=index, text=text, confidence=0.96, bbox=(100, y, 600, y + height)))
    return build_document(OCRResult(tokens=tokens, image_width=700, image_height=1400))


def test_brand_beats_address_and_date():
    document = _document([
        ("ZARA", 40, 52),
        ("深圳ZARA新怡景中心城店", 104, 28),
        ("地址-福华一路3号新怡景中心城RG064", 140, 24),
        ("电话- 0755 82801103", 170, 24),
        ("2023/6/26 19:48", 220, 26),
    ])
    candidates = extract_merchant_candidates(document, noise_terms=["地址", "电话"])
    assert candidates
    assert candidates[0].value.startswith("ZARA")
    scores = {c.value: c.score for c in candidates}
    assert scores["ZARA"] > scores["地址-福华一路3号新怡景中心城RG064"]
    assert scores["ZARA"] > scores["2023/6/26 19:48"]


def test_multiline_merge_offers_the_store_block_too():
    document = _document([("ZARA", 40, 52), ("深圳ZARA新怡景中心城店", 104, 28)])
    candidates = extract_merchant_candidates(document)
    merged = merge_multiline_merchant(candidates)
    assert merged
    assert "深圳" in merged[0].value
