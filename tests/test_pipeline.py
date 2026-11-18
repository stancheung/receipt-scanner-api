"""End-to-end pipeline behaviour, offline (no PaddleOCR, no model server).

Covers the escalation ladder: heuristics -> LLM resolver -> VLM fallback, and
the core safety property that the LLM can only ever *select* OCR tokens.
"""

from __future__ import annotations

from receipt_extractor.config import PipelineConfig
from receipt_extractor.llm.resolver import FieldResolution, LLMResolution
from receipt_extractor.pipeline import ReceiptPipeline
from receipt_extractor.vlm.fallback import VLMResult


def _config(**overrides) -> PipelineConfig:
    config = PipelineConfig()
    config.llm.enabled = True
    config.vlm.enabled = True
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


class FakeResolver:
    """Returns token ids, exactly like the real resolver contract."""

    def __init__(self, token_ids_by_field, confidence=0.88, available=True):
        self.token_ids_by_field = token_ids_by_field
        self.confidence = confidence
        self._available = available
        self.calls = 0

    def available(self, force=False):
        return self._available

    def resolve(self, document, fields, *, candidates=None, analysis=None, field_kinds=None, timeout_s=None):
        self.calls += 1
        resolution = LLMResolution(model="fake", response_format="json_schema", latency_ms=1.0)
        by_id = document.tokens_by_id
        for name in fields:
            ids = [tid for tid in self.token_ids_by_field.get(name, [])]
            known = [tid for tid in ids if tid in by_id]
            value = None
            if known:
                tokens = [by_id[tid] for tid in known]
                money = [t for t in tokens if t.money is not None]
                if money:
                    value = money[0].value_text
                else:
                    value = " ".join(t.normalized for t in tokens)
            resolution.fields[name] = FieldResolution(
                field=name,
                value=value,
                token_ids=known,
                confidence=self.confidence if value else 0.0,
                value_kind=(field_kinds or {}).get(name, "money"),
            )
        return resolution


class FakeVLM:
    def __init__(self, fields, available=True):
        self.fields = fields
        self._available = available
        self.calls = 0

    def available(self, force=False):
        return self._available

    def extract(self, image_path, fields, timeout_s=None, field_kinds=None):
        self.calls += 1
        return VLMResult(fields={k: v for k, v in self.fields.items() if k in fields}, latency_ms=2.0)


# ---------------------------------------------------------------------------
# heuristic path
# ---------------------------------------------------------------------------

def test_heuristic_path_resolves_the_zara_receipt_without_any_model(fake_engine, temp_image):
    pipeline = ReceiptPipeline(
        config=_config(),
        engine=fake_engine,
        resolver=FakeResolver({}, available=False),
        vlm=FakeVLM({}, available=False),
    )
    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"], allow_llm=False, allow_vlm=False)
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
    pipeline = ReceiptPipeline(
        config=_config(),
        engine=fake_engine,
        resolver=FakeResolver({}, available=False),
        vlm=FakeVLM({}, available=False),
    )
    result = pipeline.run(
        temp_image,
        fields=["shop_name", "subtotal", "total"],
        allow_llm=False,
        allow_vlm=False,
    )
    compact = result.compact()
    assert set(compact["selected"]) == {"shop_name", "subtotal", "total"}
    assert compact["selected"]["shop_name"] == "ZARA"


# ---------------------------------------------------------------------------
# LLM escalation
# ---------------------------------------------------------------------------

def test_llm_resolver_is_used_when_no_arithmetic_proof(temp_image):
    # no financial label AND no item-sum proof: heuristics stay uncertain, the
    # resolver is asked.  (With an exact item-sum and a mismatched total label
    # the heuristic clears the gate on its own - the weight contract is pinned
    # in tests/test_money.py.)
    from conftest import FakeEngine

    engine = FakeEngine([
        ("ZARA", (280, 40, 420, 92), 0.99),
        ("199.00", (500, 340, 610, 364), 0.98),
        ("85.00", (500, 470, 590, 494), 0.98),
        ("284.20", (500, 740, 610, 764), 0.98),   # 199 + 85 != 284.20 -> no proof
    ])
    resolver = FakeResolver({"subtotal": [4], "shop_name": [1]}, confidence=0.91)
    pipeline = ReceiptPipeline(
        config=_config(), engine=engine, resolver=resolver, vlm=FakeVLM({}, available=False)
    )
    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"], allow_vlm=False)
    assert resolver.calls == 1
    assert result.fields["subtotal"] == "284.20"
    assert result.resolver["subtotal"] == "llm"
    assert result.llm is not None and result.llm["error"] is None
    assert result.timings["llm_ms"] >= 0


def test_exact_item_sum_with_wrong_label_answers_without_any_model(temp_image):
    """The Zara case, end to end: items sum exactly to the printed total, the
    only label on it names a *different* field (总计).  The exact item-sum
    proof outweighs the semantic penalty and clears the gate, so the resolver
    and VLM are not called.  (The value appears on several total lines, as on
    the real Zara receipt - that repetition is part of what pushes it over.)"""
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
    resolver = FakeResolver({"subtotal": [6, 5, 7], "shop_name": [1]}, confidence=0.91)
    vlm = FakeVLM({"subtotal": "284.20"})
    pipeline = ReceiptPipeline(
        config=_config(), engine=engine, resolver=resolver, vlm=vlm
    )
    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])
    assert resolver.calls == 0
    assert vlm.calls == 0
    assert result.fields["subtotal"] == "284.20"
    assert result.resolver["subtotal"] == "heuristic"
    assert result.confidence["subtotal"] >= 0.55
    assert result.llm is None and result.vlm is None


def test_unknown_token_ids_from_the_llm_are_dropped(temp_image):
    from conftest import FakeEngine

    engine = FakeEngine([("ZARA", (280, 40, 420, 92), 0.99)])
    resolver = FakeResolver({"subtotal": [999]}, confidence=0.99)
    pipeline = ReceiptPipeline(
        config=_config(), engine=engine, resolver=resolver, vlm=FakeVLM({}, available=False)
    )
    result = pipeline.run(temp_image, fields=["subtotal"], allow_vlm=False)
    assert result.fields["subtotal"] is None
    assert result.resolver["subtotal"] != "llm"


def test_llm_cannot_invent_a_value_that_is_not_in_the_ocr(temp_image):
    """The resolver returns ids; the value is looked up in the OCR result."""
    from conftest import FakeEngine

    engine = FakeEngine([
        ("小计", (60, 400, 200, 424), 0.97),
        ("284.20", (500, 400, 610, 424), 0.98),
    ])
    resolver = FakeResolver({"subtotal": [2]}, confidence=0.95)
    pipeline = ReceiptPipeline(
        config=_config(), engine=engine, resolver=resolver, vlm=FakeVLM({}, available=False)
    )
    result = pipeline.run(temp_image, fields=["subtotal"], allow_vlm=False)
    assert result.fields["subtotal"] == "284.20"          # from token 2, not from the model
    assert result.resolver["subtotal"] in ("heuristic", "llm")


# ---------------------------------------------------------------------------
# VLM escalation
# ---------------------------------------------------------------------------

def test_vlm_is_only_reached_when_everything_else_failed(temp_image):
    from conftest import FakeEngine

    engine = FakeEngine([("ZARA", (280, 40, 420, 92), 0.99)])
    resolver = FakeResolver({}, confidence=0.0, available=False)
    vlm = FakeVLM({"subtotal": "284.20"})
    pipeline = ReceiptPipeline(config=_config(), engine=engine, resolver=resolver, vlm=vlm)
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert vlm.calls == 1
    assert result.fields["subtotal"] == "284.20"
    assert result.resolver["subtotal"] == "vlm"
    assert result.vlm is not None
    assert result.confidence["subtotal"] <= 0.8   # a VLM answer is never "certain"


def test_vlm_value_not_present_in_the_ocr_is_flagged_and_demoted(temp_image):
    from conftest import FakeEngine

    engine = FakeEngine([("ZARA", (280, 40, 420, 92), 0.99)])
    resolver = FakeResolver({}, available=False)
    vlm = FakeVLM({"subtotal": "999.99"})
    pipeline = ReceiptPipeline(config=_config(), engine=engine, resolver=resolver, vlm=vlm)
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert result.confidence["subtotal"] <= 0.8
    assert result.vlm["verified_against_ocr"]["subtotal"] is False
    assert any("does not appear in the OCR tokens" in w for w in result.warnings)


def test_rejected_vlm_answer_surfaces_as_warning(temp_image):
    """A VLM answer dropped by kind validation must warn, not just vanish."""
    from conftest import FakeEngine

    engine = FakeEngine([("ZARA", (280, 40, 420, 92), 0.99)])
    resolver = FakeResolver({}, available=False)

    class RejectingVLM(FakeVLM):
        def extract(self, image_path, fields, timeout_s=None, field_kinds=None):
            self.calls += 1
            return VLMResult(
                fields={}, latency_ms=2.0, rejected={"subtotal": "小计"}
            )

    vlm = RejectingVLM({})
    pipeline = ReceiptPipeline(config=_config(), engine=engine, resolver=resolver, vlm=vlm)
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert vlm.calls == 1
    assert result.fields.get("subtotal") is None
    assert any("小计" in w and "rejected" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# confidence gating
# ---------------------------------------------------------------------------

def test_clear_labelled_receipt_never_calls_the_models(temp_image):
    from conftest import FakeEngine

    engine = FakeEngine([
        ("小计", (60, 400, 200, 424), 0.98),
        ("284.20", (500, 400, 610, 424), 0.99),
        ("总计", (60, 460, 200, 484), 0.98),
        ("284.20", (500, 460, 610, 484), 0.99),
    ])
    resolver = FakeResolver({"subtotal": [2]}, confidence=0.9)
    vlm = FakeVLM({"subtotal": "284.20"})
    pipeline = ReceiptPipeline(config=_config(), engine=engine, resolver=resolver, vlm=vlm)
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert result.fields["subtotal"] == "284.20"
    assert resolver.calls == 0 and vlm.calls == 0
    assert result.resolver["subtotal"] == "heuristic"
    assert result.confidence["subtotal"] >= 0.9


def test_exhausted_time_budget_skips_the_models_and_returns_the_heuristics(temp_image):
    from conftest import FakeEngine

    # no label anywhere: the heuristic stays uncertain, so without a budget
    # both models would be consulted
    engine = FakeEngine([("ZARA", (280, 40, 420, 92), 0.99), ("284.00", (500, 400, 610, 424), 0.98)])
    resolver = FakeResolver({"subtotal": [2]}, confidence=0.9)
    vlm = FakeVLM({"subtotal": "284.00"})
    pipeline = ReceiptPipeline(
        config=_config(time_budget_s=0.0), engine=engine, resolver=resolver, vlm=vlm
    )
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert resolver.calls == 0 and vlm.calls == 0
    assert any("LLM resolver skipped" in w for w in result.warnings)
    assert any("VLM fallback skipped" in w for w in result.warnings)
    assert result.fields["subtotal"] == "284.00"  # heuristic answer still returned


def test_time_budget_passes_the_remaining_deadline_to_the_model_calls(temp_image):
    from conftest import FakeEngine

    seen = {}

    class RecordingResolver(FakeResolver):
        def resolve(self, document, fields, *, candidates=None, analysis=None,
                    field_kinds=None, timeout_s=None):
            seen["timeout_s"] = timeout_s
            return super().resolve(document, fields, candidates=candidates, analysis=analysis,
                                   field_kinds=field_kinds, timeout_s=timeout_s)

    class RecordingVLM(FakeVLM):
        def extract(self, image_path, fields, timeout_s=None, field_kinds=None):
            seen["vlm_timeout_s"] = timeout_s
            return super().extract(image_path, fields, timeout_s=timeout_s, field_kinds=field_kinds)

    engine = FakeEngine([("quiz", (60, 400, 200, 424), 0.9)])
    resolver = RecordingResolver({}, confidence=0.9)
    vlm = RecordingVLM({"subtotal": "12.00"})
    pipeline = ReceiptPipeline(
        config=_config(time_budget_s=5.0), engine=engine, resolver=resolver, vlm=vlm
    )
    result = pipeline.run(temp_image, fields=["subtotal"])
    assert seen["timeout_s"] is not None and seen["timeout_s"] <= 5.0
    assert seen["vlm_timeout_s"] is not None and seen["vlm_timeout_s"] <= 5.0
    assert result.resolver["subtotal"] == "vlm"


# ---------------------------------------------------------------------------
# contrast retry: the local rung between the heuristics and the LLM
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


def _pipeline(engine, resolver=None, vlm=None, **overrides):
    return ReceiptPipeline(
        config=_config(**overrides),
        engine=engine,
        resolver=resolver if resolver is not None else FakeResolver({}, available=False),
        vlm=vlm if vlm is not None else FakeVLM({}, available=False),
    )


def test_contrast_retry_rescues_a_field_without_calling_the_llm(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=40.0)
    resolver = FakeResolver({}, confidence=0.9)
    pipeline = _pipeline(engine, resolver)

    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])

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
    assert result.resolver["subtotal"] == "heuristic"    # no model involved
    assert resolver.calls == 0
    # the archived payload is the winning read, not a blend
    assert len(result.ocr.tokens) == len(FOUND_LABEL)
    assert any("using the contrast-equalised read" in w for w in result.warnings)
    assert result.timings["contrast_retry_ms"] > 0


def test_contrast_retry_keeps_the_first_read_on_a_tie(temp_image):
    # plain clears shop_name only, enhanced clears subtotal only: 1-1 is a tie,
    # and a tie must not churn the result onto a second read.
    engine = TwoReadEngine(LOST_LABEL, MONEY_ONLY, contrast=40.0)
    pipeline = _pipeline(engine)

    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain", "enhanced"]
    assert result.attempts["contrast_retry"]["winner"] == "first"
    assert result.attempts["contrast_retry"]["first_gates"] == 1
    assert result.attempts["contrast_retry"]["retry_gates"] == 1
    assert len(result.ocr.tokens) == len(LOST_LABEL)
    assert result.fields["shop_name"] == "ZARA"
    assert any("keeping the first read" in w for w in result.warnings)


def test_a_well_lit_frame_never_pays_for_a_second_ocr_pass(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=146.0)
    pipeline = _pipeline(engine)

    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain"]
    assert result.attempts["contrast_retry"]["reason"] == "contrast_ok"
    assert "contrast_retry_ms" not in result.timings


def test_contrast_retry_is_skipped_when_the_budget_is_spent(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=40.0)
    pipeline = _pipeline(engine, time_budget_s=0.0)

    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain"]
    assert result.attempts["contrast_retry"]["reason"] == "budget"
    assert any("contrast retry skipped" in w for w in result.warnings)


def test_contrast_retry_can_be_switched_off(temp_image):
    engine = TwoReadEngine(LOST_LABEL, FOUND_LABEL, contrast=40.0)
    pipeline = _pipeline(engine, preprocess_retry=False)

    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])

    assert engine.calls == ["plain"]
    assert result.attempts["contrast_retry"]["reason"] == "disabled"


def test_a_cleared_receipt_does_not_retry_even_on_a_low_contrast_frame(temp_image):
    from conftest import ZARA_TOKENS

    engine = TwoReadEngine(ZARA_TOKENS, ZARA_TOKENS, contrast=40.0)
    pipeline = _pipeline(engine)

    result = pipeline.run(temp_image, fields=["shop_name", "subtotal"])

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
# arithmetic evidence on a one-item receipt (real HK capture: set meal 54.00)
# ---------------------------------------------------------------------------

# Geometry from the real capture: item line, then 項目總計 next to $54.0 on one
# row, then the Octopus payment line.  OCR read every one of these correctly;
# the old scoring still left subtotal at 0.27 and spent an LLM call.
SET_MEAL = [
    ("1. 慢煮雞胸套餐", (213, 507, 339, 527), 0.94),
    ("54.0", (509, 520, 540, 534), 1.00),
    ("項目總計：", (363, 636, 437, 652), 0.91),
    ("$54.0", (498, 642, 542, 656), 0.99),
    ("八達通", (225, 717, 326, 746), 0.99),
    ("$54.0", (425, 720, 511, 750), 0.99),
]


def test_the_verbose_payload_carries_the_engine_markdown(temp_image):
    """Indra's own render of the page is exposed for the UI, and only in verbose."""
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


def test_a_one_item_receipt_answers_its_subtotal_without_a_model(temp_image):
    from conftest import FakeEngine

    resolver = FakeResolver({}, confidence=0.9)
    pipeline = ReceiptPipeline(
        config=_config(time_budget_s=10.0),
        engine=FakeEngine(SET_MEAL),
        resolver=resolver,
        vlm=FakeVLM({}, available=False),
    )

    result = pipeline.run(temp_image, fields=["subtotal"])

    assert result.fields["subtotal"] == "54.00"
    assert result.confidence["subtotal"] >= 0.55   # gate is 0.55
    assert result.resolver["subtotal"] == "heuristic"
    assert resolver.calls == 0                     # no LLM leg
    # the evidence is arithmetic
    assert any("sum of items: 54.00 = 54.00" in w for w in result.warnings)
    relations = [r["expression"] for r in result.analysis.to_dict()["sum_relations"]]
    assert "54.00 = 54.00" in relations
