"""Offline tests for the rapidocr_onnx fallback backend.

No ONNX model, no rapidocr import, no network: every test either exercises the
pure geometry/conversion helpers or drives ``RapidOCREngine`` against a fake
callable standing in for ``RapidOCR`` (injected via monkeypatched ``load``).
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from PIL import Image

import receipt_extractor.ocr.rapid_engine as rapid_mod
from receipt_extractor.config import OCRConfig, PipelineConfig
from receipt_extractor.ocr import get_engine
from receipt_extractor.ocr.engine import OCREngineError
from receipt_extractor.ocr.rapid_engine import RapidOCREngine, resize_to_max_edge
from receipt_extractor.ocr.types import OCRResult


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

def _row(x, y, text, score, w=100, h=20):
    """A detected line in RapidOCR's shape: (quad(4x2 ndarray), text, score)."""
    return (np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float),
            text, score)


class FakeRapidOutput:
    """Stands in for rapidocr.RapidOCROutput (attribute access, ndarray boxes)."""

    def __init__(self, rows, elapse=12.3):
        # rows: list of (poly(4x2 float array), text, score) -> RapidOCR-shaped
        # attributes: boxes is always an ndarray of N quads ((N, 4, 2)).
        if rows:
            self.boxes = np.stack([np.asarray(r[0], dtype=float).reshape(4, 2) for r in rows])
        else:
            self.boxes = []
        self.txts = [r[1] for r in rows]
        self.scores = np.array([r[2] for r in rows]) if rows else []
        self.elapse = elapse


def make_engine_with_output(monkeypatch, output) -> RapidOCREngine:
    engine = RapidOCREngine(intra_op_threads=6, max_side_edge=1200)
    calls: list = []

    class _FakeRapid:
        def __call__(self, payload):
            calls.append(payload)
            return output

    def _fake_load():
        engine._ocr = _FakeRapid()
        engine.options = {"intra_op_threads": 6, "max_side_edge": 1200}

    monkeypatch.setattr(engine, "load", _fake_load)
    engine._calls = calls  # type: ignore[attr-defined]
    return engine


# ---------------------------------------------------------------------------
# backend selection
# ---------------------------------------------------------------------------

def test_rapid_backend_is_the_default():
    # RapidOCR is the only backend this service ships.
    cfg = PipelineConfig()
    assert cfg.ocr.engine == "rapidocr_onnx"
    assert isinstance(get_engine("rapidocr_onnx"), RapidOCREngine)


@pytest.mark.parametrize("name", ["rapidocr_onnx", "rapid", "rapidocr", "RapidOCR_ONNX "])
def test_get_engine_selects_rapid_by_name(name):
    engine = get_engine(name, intra_op_threads=6, max_side_edge=1200)
    assert isinstance(engine, RapidOCREngine)
    assert engine.name == "rapidocr_onnx"


def test_get_engine_rejects_unknown_names():
    with pytest.raises(OCREngineError):
        get_engine("tesseract")
    # the backends this repo was extracted from are deliberately not supported
    with pytest.raises(OCREngineError):
        get_engine("indra_ocr")
    with pytest.raises(OCREngineError):
        get_engine("paddleocr")


def test_config_env_selection(monkeypatch):
    monkeypatch.setenv("RECEIPT_OCR_ENGINE", "rapidocr_onnx")
    monkeypatch.setenv("RECEIPT_RAPID_INTRA_THREADS", "4")
    monkeypatch.setenv("RECEIPT_RAPID_MAX_EDGE", "1600")
    cfg = OCRConfig.from_env()
    assert cfg.engine == "rapidocr_onnx"
    assert cfg.rapid_intra_op_threads == 4
    assert cfg.rapid_max_side_edge == 1600


def test_pipeline_routes_rapid_without_paddle_kwargs(monkeypatch):
    from receipt_extractor.pipeline import ReceiptPipeline

    cfg = PipelineConfig()
    cfg.ocr.engine = "rapidocr_onnx"
    seen: dict = {}

    def spy(name, **kwargs):
        seen["name"] = name
        seen["kwargs"] = kwargs
        return RapidOCREngine(**kwargs)

    monkeypatch.setattr("receipt_extractor.pipeline.get_engine", spy)
    pipeline = ReceiptPipeline(cfg)
    engine = pipeline.engine
    assert isinstance(engine, RapidOCREngine)
    assert seen["name"] == "rapidocr_onnx"
    # no other backend's options may leak into the rapid engine
    assert "lang" not in seen["kwargs"]
    assert "enable_mkldnn" not in seen["kwargs"]
    assert seen["kwargs"]["intra_op_threads"] == cfg.ocr.rapid_intra_op_threads
    assert seen["kwargs"]["max_side_edge"] == cfg.ocr.rapid_max_side_edge
    assert engine.intra_op_threads == 6


def test_pipeline_refuses_an_unknown_engine():
    from receipt_extractor.pipeline import ReceiptPipeline

    cfg = PipelineConfig()
    cfg.ocr.engine = "indra_ocr"                    # not shipped in this service
    with pytest.raises(OCREngineError):
        ReceiptPipeline(cfg).engine


# ---------------------------------------------------------------------------
# resize ladder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "size,expected",
    [
        ((2400, 900), (1200, 450)),     # landscape, exactly halved
        ((900, 2400), (450, 1200)),     # portrait
        ((1200, 800), (1200, 800)),     # at cap: untouched
        ((700, 1200), (700, 1200)),     # below cap: never upscaled
        ((2268, 4032), (675, 1200)),    # real/0.jpg shape
    ],
)
def test_resize_to_max_edge(size, expected):
    image = Image.new("RGB", size, "white")
    out, resized = resize_to_max_edge(image, 1200)
    assert out.size == expected
    assert resized != (out.size == size)
    assert max(out.size) <= 1200


def test_resize_disabled_with_zero_cap():
    image = Image.new("RGB", (3000, 100), "white")
    out, resized = resize_to_max_edge(image, 0)
    assert out.size == (3000, 100) and not resized


# ---------------------------------------------------------------------------
# token conversion + coordinate remap
# ---------------------------------------------------------------------------

def test_tokens_sorted_renumbered_and_confidences_pass_through(monkeypatch):
    # Deliberately out of reading order; RapidOCR returns per-line quads.
    rows = [
        _row(500, 740, "284.20", 0.9812),
        _row(280, 40, "ZARA", 0.9937),
        _row(60, 340, "SWC 1", 0.8765),
    ]
    engine = make_engine_with_output(monkeypatch, FakeRapidOutput(rows))
    result = engine.recognize(Image.new("RGB", (700, 1200), "white"))

    assert isinstance(result, OCRResult)
    assert result.engine == "rapidocr_onnx"
    assert [t.text for t in result.tokens] == ["ZARA", "SWC 1", "284.20"]
    assert [t.id for t in result.tokens] == [1, 2, 3]
    assert [round(t.confidence, 4) for t in result.tokens] == [0.9937, 0.8765, 0.9812]
    assert all(t.page == 0 for t in result.tokens)
    assert result.tokens[0].bbox == (280, 40, 380, 60)
    assert result.tokens[0].polygon == [(280, 40), (380, 40), (380, 60), (280, 60)]


def test_coordinate_remap_back_to_original_pixels(monkeypatch):
    # 2400x1600 original -> fed 1200x800 (scale 0.5); engine sees the SMALL box.
    small = _row(300, 200, "ZARA", 0.9)[0]  # box coords live in the downscaled image
    engine = make_engine_with_output(monkeypatch, FakeRapidOutput([_row(300, 200, "ZARA", 0.9)]))
    engine._calls.clear()
    result = engine.recognize(Image.new("RGB", (2400, 1600), "white"))

    token = result.tokens[0]
    assert token.bbox == (600, 400, 800, 440)          # x2 on both axes
    assert token.polygon == [(600, 400), (800, 400), (800, 440), (600, 440)]
    # Result advertises the ORIGINAL dimensions - downstream line grouping uses
    # original-image space exactly like under Paddle.
    assert (result.image_width, result.image_height) == (2400, 1600)
    assert result.engine_meta["input_resized"] is True
    assert result.engine_meta["fed_size"] == [1200, 800]
    # The payload handed to the engine really was the smaller RGB->BGR frame.
    fed = engine._calls[0]
    assert fed.shape[:2] == (800, 1200)


def test_no_remap_when_image_below_cap(monkeypatch):
    engine = make_engine_with_output(monkeypatch, FakeRapidOutput([_row(300, 200, "SUBTOTAL", 0.9)]))
    result = engine.recognize(Image.new("RGB", (700, 1200), "white"))
    assert result.tokens[0].bbox == (300, 200, 400, 220)
    assert result.engine_meta["input_resized"] is False


def test_empty_result_yields_no_tokens(monkeypatch):
    engine = make_engine_with_output(monkeypatch, FakeRapidOutput([]))
    result = engine.recognize(Image.new("RGB", (700, 1200), "white"))
    assert result.tokens == []
    assert result.engine == "rapidocr_onnx"


def test_path_input_uses_injected_loader(monkeypatch):
    img = Image.new("RGB", (700, 1200), "white")
    loaded: list = []

    def loader(path):
        loaded.append(str(path))
        return img

    engine = make_engine_with_output(monkeypatch, FakeRapidOutput([_row(10, 10, "TOTAL", 0.8)]))
    engine._image_loader = loader
    result = engine.recognize("some/receipt.jpg")
    assert loaded == ["some/receipt.jpg"]
    assert len(result.tokens) == 1


# ---------------------------------------------------------------------------
# parameters / failure handling
# ---------------------------------------------------------------------------

def test_build_params_thread_knobs_and_cap():
    engine = RapidOCREngine(intra_op_threads=6, max_side_edge=1200)
    params = engine._build_params()
    assert params["EngineConfig.onnxruntime.intra_op_num_threads"] == 6
    assert params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1
    # our pre-scale cap is honoured by rapid's own limit only when it is lower
    # than the feed size - set to >= max_side_edge so it never re-caps upward
    # and never upscales below-cap images.
    assert params["Global.max_side_len"] >= 1200


def test_missing_rapidocr_raises_engine_error(monkeypatch):
    engine = RapidOCREngine(intra_op_threads=6)

    # Block the import by removing it from sys.modules AND making the spec
    # lookup fail - cleaner than patching builtins.__import__, which pytest's
    # assertion rewriting can entangle with.
    def fake_find_spec(name, package=None, *a, **kw):
        if name == "rapidocr" or name.startswith("rapidocr."):
            return None
        return None  # force ModuleNotFoundError for everything we touch here

    monkeypatch.setitem(sys.modules, "rapidocr", None)
    import importlib

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ImportError):
        import rapidocr  # noqa: F401  (sanity: the block really works)
    with pytest.raises(OCREngineError, match="requirements.txt"):
        engine.load()


def test_init_failure_raises_engine_error(monkeypatch):
    import rapidocr  # installed here purely so the attribute exists

    class Exploding:
        def __init__(self, params=None):
            raise ValueError("bad config key")

    monkeypatch.setattr(rapidocr, "RapidOCR", Exploding)
    engine = RapidOCREngine(intra_op_threads=6)
    with pytest.raises(OCREngineError, match="initialisation failed"):
        engine.load()
    assert engine._ocr is None


def test_recognize_triggers_lazy_load(monkeypatch):
    engine = RapidOCREngine(intra_op_threads=6)
    called: list[str] = []

    def fake_load():
        called.append("load")
        engine._ocr = lambda payload: FakeRapidOutput([])

    monkeypatch.setattr(engine, "load", fake_load)
    engine.recognize(Image.new("RGB", (100, 100), "white"))
    assert called == ["load"]
