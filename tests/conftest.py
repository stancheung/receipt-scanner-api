"""Shared fixtures: a fake OCR engine so the pipeline can be tested offline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from receipt_extractor.ocr.types import OCRResult, OCRToken  # noqa: E402


class FakeEngine:
    """An OCR engine that returns a fixed token list.

    Lets the whole pipeline (document -> heuristics -> contrast retry) be
    exercised deterministically, without RapidOCR or any network in the loop.
    """

    name = "fake"

    def __init__(self, tokens: list[tuple[str, tuple[int, int, int, int], float]]):
        self._tokens = tokens

    def recognize(self, image) -> OCRResult:
        tokens = [
            OCRToken(id=index, text=text, confidence=conf, bbox=bbox)
            for index, (text, bbox, conf) in enumerate(self._tokens, start=1)
        ]
        return OCRResult(
            tokens=tokens,
            image_width=700,
            image_height=1200,
            engine=self.name,
            elapsed_ms=0.0,
        )


# A receipt in the shape of the real ZARA sample (section 16's ground truth).
ZARA_TOKENS: list[tuple[str, tuple[int, int, int, int], float]] = [
    ("ZARA", (280, 40, 420, 92), 0.99),
    ("深圳ZARA新怡景中心城店", (150, 104, 550, 132), 0.97),
    ("地址-福华一路3号新怡景中心城RG064", (100, 140, 600, 164), 0.94),
    ("电话- 0755 82801103", (100, 170, 420, 194), 0.93),
    ("2023/6/26 19:48", (220, 220, 480, 246), 0.96),
    ("交易: 248061", (240, 250, 460, 274), 0.92),
    ("3957 035251 03", (200, 280, 500, 304), 0.9),
    ("SWC 1", (60, 340, 200, 364), 0.9),
    ("199.00", (500, 340, 610, 364), 0.98),
    ("199.00 V", (500, 370, 640, 394), 0.95),
    ("10001504 0992932871001", (60, 400, 500, 422), 0.88),
    ("裤子", (60, 430, 200, 454), 0.95),
    ("SWC 1", (60, 470, 200, 494), 0.9),
    ("85.00", (500, 470, 590, 494), 0.98),
    ("85.00 V", (500, 500, 620, 524), 0.95),
    ("10002534 0442401425002", (60, 530, 500, 552), 0.88),
    ("T恤衫", (60, 560, 240, 584), 0.96),
    ("RCK 1", (60, 600, 200, 624), 0.9),
    ("0.20", (500, 600, 570, 624), 0.97),
    ("0.20 V", (500, 630, 600, 654), 0.95),
    ("XS 纸袋", (60, 660, 240, 684), 0.94),
    ("总计 3", (60, 740, 200, 764), 0.93),
    ("284.20", (500, 740, 610, 764), 0.98),
    ("微信在线", (60, 790, 220, 814), 0.95),
    ("¥ 284.20", (480, 790, 640, 814), 0.96),
    ("优惠: 0.00 CNY", (60, 900, 400, 924), 0.94),
    ("结算金额: 284.20 CNY", (60, 930, 460, 954), 0.95),
    ("谢谢惠顾", (250, 1000, 450, 1026), 0.97),
]


@pytest.fixture()
def fake_engine() -> FakeEngine:
    return FakeEngine(ZARA_TOKENS)


@pytest.fixture()
def temp_image(tmp_path: Path) -> Path:
    """A tiny real image file, so ``load_image`` has something to open."""
    path = tmp_path / "receipt.png"
    Image.new("RGB", (700, 1200), "white").save(path)
    return path
