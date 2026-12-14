"""Central configuration.

Everything tunable lives here (or in the environment), not sprinkled through
the modules: thresholds, endpoints, tolerances, feature switches.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from .dotenv import load_env_file


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

DEFAULT_VOCABULARY = PACKAGE_ROOT / "vocabulary" / "labels.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "tests" / "receipts"

# Apply the project .env (repo root) before any _env() read: variables listed
# there no longer have to be typed on every command.  The real environment
# still wins, so `RECEIPT_TIME_BUDGET=60 ./run.sh ...` overrides the file.
load_env_file()


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_flag(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    try:
        return float(value) if value is not None else default
    except ValueError:
        return default


@dataclass
class OCRConfig:
    # RapidOCR on ONNX Runtime - the only backend this service ships.  The
    # bundled PP-OCRv6 small det/rec models live inside the rapidocr wheel
    # (hash-checked at first use, so offline venvs keep working).
    engine: str = "rapidocr_onnx"
    # ONNX Runtime intra-op threads; 6 = physical cores of the reference host
    # (i7-9750H).  Retune per deployment box, not blindly.
    rapid_intra_op_threads: int = 6
    # Pre-scale cap: inputs with a longer edge above this are downscaled
    # (aspect-preserving, never upscaled) before inference, and every box /
    # polygon is mapped back to ORIGINAL-image coordinates, so line grouping,
    # gates and the response mean exactly the same thing at any capture size.
    # 1200 is the measured sweet spot; 900 measurably damaged thermal print.
    rapid_max_side_edge: int = 1200

    @classmethod
    def from_env(cls) -> "OCRConfig":
        return cls(
            engine=_env("RECEIPT_OCR_ENGINE", "rapidocr_onnx") or "rapidocr_onnx",
            rapid_intra_op_threads=int(_env_float("RECEIPT_RAPID_INTRA_THREADS", 6)),
            rapid_max_side_edge=int(_env_float("RECEIPT_RAPID_MAX_EDGE", 1200)),
        )


@dataclass
class LineConfig:
    """Line grouping."""

    # 0.35 measured: synthetic baseline identical, and skewed/crumpled real
    # photos stop merging adjacent rows (Walmart SUBTOTAL row vs TAX row).
    # 0.5 merged the "SUBTOTAL" label with a tax figure on real/8.jpg.
    tolerance_ratio: float = 0.35  # vertical-centre distance < ratio * max height

    @classmethod
    def from_env(cls) -> "LineConfig":
        return cls(
            tolerance_ratio=_env_float("RECEIPT_LINE_TOLERANCE", 0.35),
        )


@dataclass
class CandidateConfig:
    merchant_top_lines: int = 10        # how many leading lines become candidates
    merchant_max_candidates: int = 10
    money_max_candidates: int = 40
    merchant_min_chars: int = 2
    merchant_max_chars: int = 48


@dataclass
class ConfidenceConfig:
    """Gate thresholds.

    ``accept`` -> trust the heuristic path and stop.
    Anything below the gate is reported as *uncertain* (with the best
    candidate, its confidence and the warnings) - there is no model rung to
    escalate to.
    """

    accept: float = 0.90            # fallback acceptance gate
    uncertainty_trigger: float = 0.90  # fallback uncertainty gate
    default_confidence: float = 0.5
    # Per-field gates, calibrated on the corpus (see results/README.md).
    # A labelled-and-clean value clears its gate on its own; anything below is
    # reported as uncertain.  Measured on the 44-image corpus (24 synthetic + 20
    # real) under rapidocr_onnx: at 0.70 / 0.55 the pipeline answers 68.2 % of
    # receipts with subtotal certainty at 96.7 % precision.  An *exact* item-sum
    # proof on a mismatched-labelled candidate (Zara: only 总计 printed, items sum
    # exactly) weighs above the semantics penalty - see score_money_candidate.
    accept_by_field: dict[str, float] = field(default_factory=lambda: {
        "shop_name": 0.70,
        "subtotal": 0.55,
        "total": 0.55,
    })

    def gate_for(self, field_name: str) -> float:
        return self.accept_by_field.get(field_name, self.uncertainty_trigger)


@dataclass
class ArithmeticConfig:
    abs_tolerance: float = 0.02       # +/- 2 cents
    rel_tolerance: float = 0.002      # or 0.2 %
    min_item_sum: int = 2             # need at least this many addends to claim a sum
    # Longest addend chain the subset-sum search will consider.  Six covers a
    # five-item receipt with a promo line (Circle K: 7.50 + 7.50 - 4.50 + 7.00 +
    # 7.00 + 7.00 = 31.50); the pool is capped at 12 values, so the search stays
    # cheap.
    max_addends: int = 6
    # A one-item receipt (set meal, single coffee) can never satisfy min_item_sum,
    # and an item priced exactly at the total is excluded by the ``<`` pool filter.
    # Allowing that single addend - different token, different line, exact amount -
    # resolution-assisted.  Allowing that single addend - different token, different line, exact amount -
    # is what lets ``item 54.00 / 項目總計 54.00`` prove the total locally instead
    # of staying uncertain.  See arithmetic._single_item_relation.
    single_item_support: bool = True

    def tolerance_for(self, value: float) -> float:
        return max(self.abs_tolerance, abs(value) * self.rel_tolerance)


@dataclass
class PipelineConfig:
    ocr: OCRConfig = field(default_factory=OCRConfig)
    lines: LineConfig = field(default_factory=LineConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    arithmetic: ArithmeticConfig = field(default_factory=ArithmeticConfig)
    vocabulary_path: Path = DEFAULT_VOCABULARY
    results_dir: Path = DEFAULT_RESULTS_DIR
    fields: tuple[str, ...] = ("shop_name", "subtotal")
    # Total wall-clock budget per extraction (seconds).  The OCR itself always
    # runs (there is no pipeline without it); the contrast retry only fires if
    # it fits into the remaining time, and is otherwise skipped with a warning.
    time_budget_s: float = 10.0
    # Contrast retry: when a gate fails on a washed-out frame (faded thermal
    # print), re-read the image once with CLAHE.
    # The trigger is the engine-reported contrast (p98-p2 of the greyscale):
    # measured 51 on a faded receipt vs >= 69 on every clean image in the
    # corpus, so well-lit receipts never pay for it.  The retry wins only if it
    # clears more gates than the first read - see ReceiptPipeline.
    preprocess_retry: bool = True
    preprocess_min_contrast: float = 60.0
    debug: bool = False

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        return cls(
            ocr=OCRConfig.from_env(),
            lines=LineConfig.from_env(),
            vocabulary_path=Path(_env("RECEIPT_VOCABULARY", str(DEFAULT_VOCABULARY)) or DEFAULT_VOCABULARY),
            results_dir=Path(_env("RECEIPT_RESULTS_DIR", str(DEFAULT_RESULTS_DIR)) or DEFAULT_RESULTS_DIR),
            time_budget_s=_env_float("RECEIPT_TIME_BUDGET", 10.0),
            preprocess_retry=_env_flag("RECEIPT_PREPROCESS_RETRY", True),
            preprocess_min_contrast=_env_float("RECEIPT_PREPROCESS_MIN_CONTRAST", 60.0),
            debug=_env_flag("RECEIPT_DEBUG", False),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["vocabulary_path"] = str(self.vocabulary_path)
        payload["results_dir"] = str(self.results_dir)
        return payload


def load_vocabulary(path: str | Path | None = None) -> dict[str, Any]:
    """Load the label vocabulary (data, not code)."""
    target = Path(path) if path else DEFAULT_VOCABULARY
    with open(target, "r", encoding="utf-8") as handle:
        return json.load(handle)
