"""OCR layer: engine-agnostic token types plus the RapidOCR (ONNX Runtime) wrapper."""

from .engine import OCREngineError, get_engine, load_image
from .rapid_engine import RapidOCREngine
from .types import BBox, OCRResult, OCRToken

__all__ = ["OCRToken", "OCRResult", "BBox", "RapidOCREngine", "get_engine", "load_image", "OCREngineError"]
