"""End-to-end pipeline behaviour, offline (no RapidOCR models, no network).

Covers the traditional-OCR pipeline: heuristics + arithmetic + the contrast
retry.  Every extraction path is local and deterministic - there is no model
rung to escalate to.
"""

from __future__ import annotations

from receipt_extractor.config import PipelineConfig
from receipt_extractor.pipeline import ReceiptPipeline


def _config(**overrides) -> PipelineConfig:
    config = PipelineConfig()
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


# ---------------------------------------------------------------------------
# heuristic path
# ---------------------------------------------------------------------------

def test_heuristic_path_resolves_the_zara_receipt(fake_engine, temp_image):
    pipeline = ReceiptPipeline(config=_config(), engine=fake_engine)
    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])
    assert result.fields["shop_name"] == "ZARA"
    assert result.fields["subtotal"] == "284.20"
    assert result.resolver["shop_name"] == "heuristic"
    # arithmetic evidence is recorded, even when the label is missing
    assert any("sum of items" in w for w in result.warnings)
    assert result.ocr is not None and len(result.ocr.tokens) == len(fake_engine._tokens)
    assert result.timings["ocr_ms"] >= 0
    payload = result.to_dict(verbose=True)
    assert payload["selected"]["subtotal"] == "284.20"
    assert payload["ocr_tokens"] and payload["candidates"]["subtotal"]


def test_compact_summary_reports_the_fields_that_were_asked_for(fake_engine, temp_image):
    """Regression: compact() used to hardcode shop_name/subtotal, so
    ``--compact --fields total`` printed two nulls."""
    pipeline = ReceiptPipeline(config=_config(), engine=fake_engine)
    result = pipeline.run(
        temp_image,
        fields=["shop_name", "subtotal", "total"],
    )
    compact = result.compact()
    assert set(compact["selected"]) == {"shop_name", "subtotal", "total"}
    assert compact["selected"]["shop_name"] == "ZARA"


def test_exact_item_sum_with_wrong_label_answers_locally(temp_image):
    """The Zara case, end to end: items sum exactly to the printed total, the
    only label on it names a *different* field (总计).  The exact item-sum
    proof outweighs the semantic penalty and clears the gate.  (The value
    appears on several total lines, as on the real Zara receipt - that
    repetition is part of what pushes it over.)"""
    from conftest import FakeEngine

    engine = FakeEngine([
        ("ZARA", (280, 40, 420, 92), 0.99),
        ("199.00", (500, 340, 610, 364), 0.98),
        ("85.00", (500, 470, 590, 494), 0.98),
        ("0.20", (500, 600, 570, 624), 0.97),
        ("总计 284.20", (500, 700, 610, 724), 0.99),   # merged label+value, same line
        ("结算金额 284.20", (500, 730, 610, 754), 0.99),  # 应付/结算 echo lines
        ("应付金额 284.20", (500, 760, 610, 784), 0.99),
    ])
    pipeline = ReceiptPipeline(config=_config(), engine=engine)
    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])
    assert result.fields["subtotal"] == "284.20"
    assert result.resolver["subtotal"] == "heuristic"
    assert result.confidence["subtotal"] >= 0.55


def test_no_candidate_leaves_the_field_unresolved(temp_image):
    from conftest import FakeEngine

    engine = FakeEngine([("ZARA", (280, 40, 420, 92), 0.99)])
    pipeline = ReceiptPipeline(config=_config(), engine=engine)
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert result.fields["subtotal"] is None
    assert result.resolver["subtotal"] == "unresolved"
    assert result.confidence["subtotal"] == 0.0


def test_uncertain_fields_are_reported_with_a_warning(temp_image):
    """A below-gate candidate is the best guess and must be flagged uncertain."""
    from conftest import FakeEngine

    # a lone money token: no label, no repetition, no arithmetic support
    engine = FakeEngine([("ZARA", (280, 40, 420, 92), 0.99), ("284.00", (500, 400, 610, 424), 0.98)])
    pipeline = ReceiptPipeline(config=_config(), engine=engine)
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert result.resolver["subtotal"] == "heuristic"
    assert any("uncertain fields (below gate): subtotal" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# contrast retry: the second local read on washed-out frames
# ---------------------------------------------------------------------------

class TwoReadEngine:
    """Plain read = washed-out tokens, enhanced read = the legible ones.

    Both reads report the same ``contrast``, so the trigger is exercised without
    touching pixels - which is exactly the seam the pipeline sees.
    """

    name = "two-read"

    def __init__(self, plain, enhanced, contrast=40.0):
        self.plain = plain
        self.enhanced = enhanced
        self.contrast = contrast
        self.calls: list[str] = []

    def _result(self, tokens):
        from receipt_extractor.ocr.types import OCRResult, OCRToken

        return OCRResult(
            tokens=[
                OCRToken(id=i, text=t, confidence=c, bbox=b)
                for i, (t, b, c) in enumerate(tokens, start=1)
            ],
            image_width=700,
            image_height=1200,
            engine=self.name,
            engine_meta={"contrast": self.contrast},
        )

    def recognize(self, image):
        self.calls.append("plain")
        return self._result(self.plain)

    def recognize_enhanced(self, image):
        self.calls.append("enhanced")
        return self._result(self.enhanced)


# A receipt whose merchant is legible but whose totals are not: the plain read
# keeps the name and loses the labelled subtotal, the enhanced read finds both.
LOST_LABEL = [
    ("ZARA", (280, 40, 420, 92), 0.99),
    ("199.00", (500, 340, 610, 364), 0.98),
    ("85.00", (500, 470, 590, 494), 0.98),
    ("0.20", (500, 600, 570, 624), 0.97),
    ("284.20", (500, 740, 610, 764), 0.98),
]
FOUND_LABEL = LOST_LABEL + [
    ("总计 3", (60, 740, 200, 764), 0.93),
    ("小计", (60, 700, 200, 724), 0.93),
]
# A different failure mode: the merchant line is gone, the totals are legible.
# Used to build the "tie" case (one gate each way), where the first read wins.
MONEY_ONLY = [t for t in FOUND_LABEL if t[0] != "ZARA"]


def _pipeline(engine, **overrides):
    return ReceiptPipeline(config=_config(**overrides), engine=engine)


def test_contrast_retry_rescues_a_field(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=40.0)

    result = _pipeline(engine).run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain", "enhanced"]
    assert result.attempts["contrast_retry"] == {
        "fired": True,
        "reason": "low_contrast",
        "winner": "contrast",
        "contrast": 40.0,
        "min_contrast": 60.0,
        "first_gates": 1,
        "retry_gates": 2,
    }
    assert result.fields["subtotal"] == "284.20"
    assert result.confidence["subtotal"] >= 0.55         # gate cleared locally
    assert result.resolver["subtotal"] == "heuristic"
    # the archived payload is the winning read, not a blend
    assert len(result.ocr.tokens) == len(FOUND_LABEL)
    assert any("using the contrast-equalised read" in w for w in result.warnings)
    assert result.timings["contrast_retry_ms"] > 0


def test_contrast_retry_keeps_the_first_read_on_a_tie(temp_image):
    # plain clears shop_name only, enhanced clears subtotal only: 1-1 is a tie,
    # and a tie must not churn the result onto a second read.
    engine = TwoReadEngine(LOST_LABEL, MONEY_ONLY, contrast=40.0)

    result = _pipeline(engine).run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain", "enhanced"]
    assert result.attempts["contrast_retry"]["winner"] == "first"
    assert result.attempts["contrast_retry"]["first_gates"] == 1
    assert result.attempts["contrast_retry"]["retry_gates"] == 1
    assert len(result.ocr.tokens) == len(LOST_LABEL)
    assert result.fields["shop_name"] == "ZARA"
    assert any("keeping the first read" in w for w in result.warnings)


def test_a_well_lit_frame_never_pays_for_a_second_ocr_pass(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=146.0)

    result = _pipeline(engine).run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain"]
    assert result.attempts["contrast_retry"]["reason"] == "contrast_ok"
    assert "contrast_retry_ms" not in result.timings


def test_contrast_retry_is_skipped_when_the_budget_is_spent(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=40.0)

    result = _pipeline(engine, time_budget_s=0.0).run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain"]
    assert result.attempts["contrast_retry"]["reason"] == "budget"
    assert any("contrast retry skipped" in w for w in result.warnings)


def test_contrast_retry_can_be_switched_off(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=40.0)

    result = _pipeline(engine, preprocess_retry=False).run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain"]
    assert result.attempts["contrast_retry"]["reason"] == "disabled"


def test_a_cleared_receipt_does_not_retry_even_on_a_low_contrast_frame(temp_image):
    from conftest import ZARA_TOKENS

    engine = TwoReadEngine(ZARA_TOKENS, ZARA_TOKENS, contrast=40.0)

    result = _pipeline(engine).run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain"]
    assert result.attempts["contrast_retry"]["reason"] == "all_gates_cleared"


def test_an_engine_without_enhanced_read_is_left_alone(temp_image):
    from conftest import FakeEngine

    # a gate fails, but this engine cannot offer a second read
    engine = FakeEngine(LOST_LABEL)
    result = _pipeline(engine).run(temp_image)
    assert result.attempts["contrast_retry"]["reason"] == "engine_unsupported"
    assert result.attempts["contrast_retry"]["fired"] is False


def test_an_engine_that_reports_no_contrast_is_left_alone(temp_image):
    class NoContrast(TwoReadEngine):
        def _result(self, tokens):
            result = super()._result(tokens)
            result.engine_meta = {}
            return result

    engine = NoContrast(LOST_LABEL, FOUND_LABEL)
    result = _pipeline(engine).run(temp_image)
    assert result.attempts["contrast_retry"]["reason"] == "no_contrast_reported"
    assert engine.calls == ["plain"]


# ---------------------------------------------------------------------------
# markdown rendering of the OCR read
# ---------------------------------------------------------------------------

# Geometry from the real HK capture: item line, then 項目總計 next to $54.0 on one
# row, then the Octopus payment line.  OCR read every one of these correctly;
# the old scoring still left subtotal at 0.27 as uncertain.
SET_MEAL = [
    ("1. 慢煮雞胸套餐", (213, 507, 339, 527), 0.94),
    ("54.0", (509, 520, 540, 534), 1.00),
    ("項目總計：", (363, 636, 437, 652), 0.91),
    ("$54.0", (498, 642, 542, 656), 0.99),
    ("八達通", (225, 717, 326, 746), 0.99),
    ("$54.0", (425, 720, 511, 750), 0.99),
]


def test_the_verbose_payload_carries_the_engine_markdown(temp_image):
    """An engine's own render of the page is exposed for the UI, verbose only."""
    from conftest import ZARA_TOKENS

    class MarkdownEngine(TwoReadEngine):
        def _result(self, tokens):
            result = super()._result(tokens)
            result.markdown = "## ZARA\n\n284.20"
            return result

    engine = MarkdownEngine(ZARA_TOKENS, ZARA_TOKENS, contrast=146.0)
    result = _pipeline(engine).run(temp_image, fields=["subtotal"])
    payload = result.to_dict(verbose=True)
    assert payload["ocr_markdown"] == "## ZARA\n\n284.20"
    assert payload["ocr_markdown_source"] == "engine"   # not overwritten
    assert "ocr_markdown" not in result.to_dict(verbose=False)   # compact stays lean


def test_a_backend_without_markdown_gets_a_render_from_the_boxes(temp_image):
    """Rapid/paddle return lines only; the pipeline still gives the tab a page."""
    from conftest import FakeEngine, ZARA_TOKENS

    result = _pipeline(FakeEngine(ZARA_TOKENS)).run(temp_image, fields=["subtotal"])
    payload = result.to_dict(verbose=True)
    assert payload["ocr_markdown_source"] == "geometry"
    assert "<table>" in payload["ocr_markdown"]          # ZARA's rows are columnar
    assert payload["selected"]["subtotal"] == "284.20"   # fields still come from tokens


def test_a_one_item_receipt_answers_its_subtotal_locally(temp_image):
    from conftest import FakeEngine

    pipeline = ReceiptPipeline(
        config=_config(time_budget_s=10.0),
        engine=FakeEngine(SET_MEAL),
    )

    result = pipeline.run(temp_image, fields=["subtotal"])

    assert result.fields["subtotal"] == "54.00"
    assert result.confidence["subtotal"] >= 0.55   # gate is 0.55
    assert result.resolver["subtotal"] == "heuristic"
    # the evidence is arithmetic
    assert any("sum of items: 54.00 = 54.00" in w for w in result.warnings)
    relations = [r["expression"] for r in result.analysis.to_dict()["sum_relations"]]
    assert "54.00 = 54.00" in relations
