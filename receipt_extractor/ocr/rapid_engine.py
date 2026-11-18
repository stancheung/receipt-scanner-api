"""RapidOCR (ONNX Runtime) engine wrapper - the OCR backend of this service.

Selected with ``RECEIPT_OCR_ENGINE=rapidocr_onnx`` (the ``OCRConfig.engine``
default).  This is one of only a few modules allowed to know what an OCR
library returns - everything downstream consumes the shared
:class:`~receipt_extractor.ocr.types.OCRResult` / ``OCRToken`` contract.

Backend notes:

* Dependencies ``rapidocr`` + ``onnxruntime`` are managed by uv
  (``pyproject.toml`` / ``uv.lock``); importing this module never imports them
  (lazy), so the package stays importable for tests without the models.
* Input images with a longest edge above ``max_side_edge`` (default 1200 px,
  measured on the benchmark project's corpora) are downscaled aspect-preserving
  before inference - never upscaled - and every bbox / polygon is mapped back
  to ORIGINAL-image coordinates, so line grouping, gates and saved JSON mean
  exactly the same thing as under Paddle.
* ONNX Runtime threads default to 6 (= physical cores of the reference host);
  override with ``RECEIPT_RAPID_INTRA_THREADS``.
* The bundled PP-OCRv6 small det/rec pair ships inside the rapidocr wheel
  (hash-checked at first use; offline venvs keep working).
"""

from __future__ import annotations

import time
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .engine import OCREngineError
from .types import OCRResult, OCRToken

# RapidOCR re-imposes its own cap (Global.max_side_len, default 2000) after our
# pre-scale; keep it at or above max_side_edge so nothing ever enlarges here.
_RAPID_MAX_SIDE_LEN = 2000


def _poly_to_bbox(poly: Any) -> tuple[int, int, int, int]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def _nongeneric_len(value: Any) -> int:
    try:
        return len(value)
    except TypeError:
        return -1


def _as_box_rows(boxes: Any) -> list[Any]:
    """Normalise RapidOCR boxes to a list of 4-point polys."""
    if boxes is None or _nongeneric_len(boxes) == 0:
        return []
    shape = getattr(boxes, "shape", None)
    # bare (4, 2) quad for the single detected line
    if shape is not None and len(shape) == 2:
        return [list(boxes)]
    rows = list(boxes)
    first = rows[0] if rows else None
    # list form: first row of a bare quad is a point ([x, y]), not a poly
    if first is not None and _nongeneric_len(first) != 4:
        return [boxes]
    return rows


def _plain(value: Any) -> Any:
    """Make engine metadata JSON-safe (enums -> value, ndarray -> list)."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    try:
        return float(value)
    except Exception:
        return str(value)


def resize_to_max_edge(image: Image.Image, max_edge: int) -> tuple[Image.Image, bool]:
    """Downscale (aspect-preserving) so the long edge is <= ``max_edge``.

    Never upscales: images already at or below the cap are returned unchanged.
    Returns ``(image, resized)``.
    """
    if not max_edge or max_edge <= 0:
        return image, False
    w, h = image.size
    long_edge = max(w, h)
    if long_edge <= max_edge:
        return image, False
    scale = max_edge / float(long_edge)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.resize(new_size, Image.LANCZOS), True


class RapidOCREngine:
    """RapidOCR (ONNX Runtime) behind the engine contract: ``recognize() -> OCRResult``."""

    name = "rapidocr_onnx"

    def __init__(
        self,
        *,
        intra_op_threads: int | None = None,
        inter_op_threads: int = 1,
        max_side_edge: int | None = None,
        params_overrides: dict[str, Any] | None = None,
        image_loader: Callable[[str | Path], Image.Image] | None = None,
        **_ignored: Any,
    ) -> None:
        # Defaults come from OCRConfig so the env knobs are honoured whether the
        # engine is built by the pipeline or standalone.
        from ..config import OCRConfig

        defaults = OCRConfig.from_env()
        if intra_op_threads is None:
            intra_op_threads = defaults.rapid_intra_op_threads
        if max_side_edge is None:
            max_side_edge = defaults.rapid_max_side_edge
        self.intra_op_threads = int(intra_op_threads)
        self.inter_op_threads = int(inter_op_threads)
        self.max_side_edge = int(max_side_edge)
        self._overrides = dict(params_overrides or {})
        # Injectable loader keeps unit tests offline; production passes nothing
        # and gets ocr.engine.load_image (EXIF-aware RGB decode).
        self._image_loader = image_loader
        self._ocr: Any = None
        self.options: dict[str, Any] = {}

    # -- lifecycle -----------------------------------------------------------
    def _build_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            # ONNX Runtime thread knobs; rapidocr>=3 nests them under EngineConfig.
            "EngineConfig.onnxruntime.intra_op_num_threads": self.intra_op_threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": self.inter_op_threads,
            # We pre-scale to max_side_edge ourselves; let RapidOCR pass the
            # image through instead of re-capping it lower (never upscale).
            "Global.max_side_len": max(_RAPID_MAX_SIDE_LEN, self.max_side_edge),
        }
        params.update(self._overrides)
        return params

    def load(self) -> None:
        """Import rapidocr and construct the pipeline (lazy model init inside)."""
        if self._ocr is not None:
            return
        try:
            from rapidocr import RapidOCR  # type: ignore
        except Exception as exc:
            raise OCREngineError(
                f"rapidocr is not importable ({exc}); run "
                "`uv pip install --python .venv/Scripts/python.exe -r requirements.txt`"
            ) from exc
        params = self._build_params()
        try:
            self._ocr = RapidOCR(params=params)
        except Exception as exc:
            raise OCREngineError(f"RapidOCR initialisation failed: {exc}") from exc
        self.options = {
            "rapidocr_version": _version("rapidocr"),
            "onnxruntime_version": _version("onnxruntime"),
            "intra_op_threads": self.intra_op_threads,
            "inter_op_threads": self.inter_op_threads,
            "max_side_edge": self.max_side_edge,
            "params": {k: _plain(v) for k, v in params.items()},
        }

    def _ensure_loaded(self) -> None:
        if self._ocr is None:
            self.load()

    # -- public API ----------------------------------------------------------
    def recognize(self, image: Image.Image | str | Path) -> OCRResult:
        """Recognise text in ``image``; tokens carry ORIGINAL-image geometry."""
        started = time.perf_counter()
        self._ensure_loaded()
        if isinstance(image, Image.Image):
            pil = image
        elif self._image_loader is not None:
            pil = self._image_loader(image)
        else:
            from .engine import load_image

            pil = load_image(image)
        orig_w, orig_h = pil.size

        feed, resized = resize_to_max_edge(pil, self.max_side_edge)
        fw, fh = feed.size

        result = self._infer(feed)
        tokens = self._tokens_from_result(result)
        if resized:
            self._rescale_tokens(tokens, fw, fh, orig_w, orig_h)

        engine_meta = dict(self.options)
        engine_meta["input_resized"] = bool(resized)
        engine_meta["fed_size"] = [fw, fh]
        reported = getattr(result, "elapse", None)
        if reported is not None:
            engine_meta["rapidocr_reported_elapse_ms"] = _plain(reported)

        return OCRResult(
            tokens=tokens,
            image_width=orig_w,
            image_height=orig_h,
            engine=self.name,
            engine_meta=engine_meta,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    # -- internals -----------------------------------------------------------
    def _infer(self, image: Image.Image) -> Any:
        try:
            import numpy as np  # type: ignore

            rgb = np.asarray(image)
            payload: Any = rgb[:, :, ::-1] if rgb.ndim == 3 and rgb.shape[2] == 3 else rgb
        except Exception:
            payload = image
        return self._ocr(payload)

    def _tokens_from_result(self, result: Any) -> list[OCRToken]:
        boxes_attr = getattr(result, "boxes", None)
        # RapidOCROutput.boxes is an ndarray (N, 4, 2); with a single detected
        # line the stack hands back a bare (4, 2) array - normalise both.
        boxes = _as_box_rows(boxes_attr)
        txts_attr = getattr(result, "txts", None)
        texts = [str(t) for t in (list(txts_attr) if txts_attr is not None else [])]
        scores_attr = getattr(result, "scores", None)
        scores = list(scores_attr) if scores_attr is not None and _nongeneric_len(scores_attr) == len(texts) else []

        tokens: list[OCRToken] = []
        next_id = 1
        for index in range(len(texts)):
            poly = boxes[index] if index < len(boxes) else None
            if poly is None or len(poly) != 4:
                continue
            points = [(int(float(p[0])), int(float(p[1]))) for p in poly]
            score = float(scores[index]) if index < len(scores) else 1.0
            tokens.append(
                OCRToken(
                    id=next_id,
                    text=str(texts[index]),
                    confidence=score,
                    bbox=_poly_to_bbox(points),
                    polygon=points,
                    page=0,
                )
            )
            next_id += 1
        # Same ordering rule as the Paddle wrapper: reading order by (y1, x1),
        # then dense ids 1..N.  Confidence values pass through untouched.
        tokens.sort(key=lambda t: (t.y1, t.x1))
        for i, token in enumerate(tokens, start=1):
            token.id = i
        return tokens

    @staticmethod
    def _rescale_tokens(
        tokens: list[OCRToken], scaled_w: int, scaled_h: int, orig_w: int, orig_h: int
    ) -> None:
        sx = orig_w / float(scaled_w)
        sy = orig_h / float(scaled_h)
        for token in tokens:
            x1, y1, x2, y2 = token.bbox
            token.bbox = (
                int(round(x1 * sx)),
                int(round(y1 * sy)),
                int(round(x2 * sx)),
                int(round(y2 * sy)),
            )
            if token.polygon:
                token.polygon = [
                    (int(round(px * sx)), int(round(py * sy))) for px, py in token.polygon
                ]


def _version(pkg: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return None
