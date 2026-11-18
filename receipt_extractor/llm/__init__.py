"""Small-LLM resolver: structured OCR in, token ids out."""

from .resolver import FieldResolution, LLMResolution, LLMResolver, ResolverError
from .schema import build_response_schema, build_structured_ocr, build_user_prompt

__all__ = [
    "LLMResolver", "LLMResolution", "FieldResolution", "ResolverError",
    "build_structured_ocr", "build_user_prompt", "build_response_schema",
]
