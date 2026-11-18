"""receipt_extractor - OCR -> candidates -> small-LLM resolver pipeline (V1)."""

from .config import PipelineConfig, load_vocabulary
from .pipeline import ExtractionResult, ReceiptPipeline

__all__ = ["PipelineConfig", "ReceiptPipeline", "ExtractionResult", "load_vocabulary"]
__version__ = "0.1.0"
