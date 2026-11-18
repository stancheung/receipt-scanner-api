"""OCR engine registry - RapidOCR only.

This service ships exactly one backend: RapidOCR on ONNX Runtime, wrapped in
:mod:`receipt_extractor.ocr.rapid_engine`.  That wrapper is the *only* module
allowed to know what an OCR library returns - everything downstream consumes
the shared :class:`~receipt_extractor.ocr.types.OCRResult` / ``OCRToken``
contract.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


class OCREngineError(RuntimeError):
    pass


def load_image(path: str | Path) -> Image.Image:
    """Load an image and honour its EXIF orientation."""
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


RAPID_ALIASES = ("rapid", "rapidocr", "rapid-ocr", "rapidocr_onnx", "rapidocr-onnx")


def get_engine(name: str = "rapidocr_onnx", **kwargs):
    """Return the OCR engine by name - RapidOCR and its aliases only."""
    key = (name or "rapidocr_onnx").strip().lower()
    if key in RAPID_ALIASES:
        from .rapid_engine import RapidOCREngine

        return RapidOCREngine(**kwargs)
    raise OCREngineError(
        f"unknown OCR engine: {name!r} (this service supports 'rapidocr_onnx' only)"
    )
