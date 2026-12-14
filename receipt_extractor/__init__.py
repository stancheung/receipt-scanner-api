"""receipt_extractor - traditional OCR (RapidOCR) -> candidates -> heuristics pipeline."""

from .config import PipelineConfig, load_vocabulary
from .pipeline import ExtractionResult, ReceiptPipeline

__all__ = ["PipelineConfig", "ReceiptPipeline", "ExtractionResult", "load_vocabulary"]
__version__ = "0.1.0"
