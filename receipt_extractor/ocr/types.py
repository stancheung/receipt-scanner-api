"""Engine-agnostic OCR data types.

The rest of the application must only ever see these types, never a
PaddleOCR (or Tesseract, or ...) raw result object.  Swapping engines must be
a change confined to ``ocr/engine.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


BBox = tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels


@dataclass
class OCRToken:
    """One recognised text region with its geometry preserved."""

    id: int
    text: str
    confidence: float
    bbox: BBox
    polygon: list[tuple[int, int]] | None = None
    page: int = 0

    # --- convenience geometry -------------------------------------------------
    @property
    def x1(self) -> int:
        return self.bbox[0]

    @property
    def y1(self) -> int:
        return self.bbox[1]

    @property
    def x2(self) -> int:
        return self.bbox[2]

    @property
    def y2(self) -> int:
        return self.bbox[3]

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OCRResult:
    """Raw engine output, normalised."""

    tokens: list[OCRToken]
    image_width: int
    image_height: int
    engine: str = "unknown"
    engine_meta: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    # Optional structured rendering of the same page (headings, paragraphs, lists,
    # tables as literal HTML), when the backend can produce one.  Indra OCR does;
    # the rapid/paddle wrappers return None and the pipeline fills this from the
    # token boxes (document/markdown.py).  Nothing in the pipeline reads it -
    # it is for humans (the web "markdown" tab) and for archived captures.
    markdown: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "engine_meta": self.engine_meta,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "elapsed_ms": self.elapsed_ms,
            "tokens": [t.to_dict() for t in self.tokens],
            "markdown": self.markdown,
        }
