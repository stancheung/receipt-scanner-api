"""Corpus evaluation.

Measures more than accuracy - latency, and above all *how often the expensive
stages are avoided*:

  * heuristic top-1 accuracy (heuristics alone)
  * final accuracy (heuristics + LLM + VLM)
  * heuristic hit rate    -> percentage of receipts solved without the LLM
  * LLM correction rate   -> did the resolver actually help?
  * VLM fallback rate     -> is the expensive path needed at all?
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from ..config import PipelineConfig
from ..document.normalize import money_to_str, normalize_text, parse_money
from ..pipeline import ExtractionResult, ReceiptPipeline

MONEY_FIELDS = {"subtotal", "total", "discount", "tax", "service_charge", "change", "unit_price"}


# ---------------------------------------------------------------------------
# comparison helpers
# ---------------------------------------------------------------------------

def _normalize_shop(value: str | None) -> str:
    if not value:
        return ""
    text = normalize_text(value).lower()
    text = re.sub(r"[\s\-_.,;:()（）\[\]【】\"'*·]+", "", text)
    for token in ("深圳市", "深圳", "广东省", "中国", "store", "shop", "店", "分店"):
        text = text.replace(token, "")
    return text


def compare_field(field_name: str, predicted: str | None, truth: str | None) -> tuple[bool, bool]:
    """Return (exact, loose)."""
    if truth is None:
        return (predicted in (None, ""), predicted in (None, ""))
    if predicted in (None, ""):
        return False, False
    if field_name in MONEY_FIELDS or field_name.endswith("_amount"):
        predicted_value = parse_money(predicted)
        truth_value = parse_money(truth)
        if predicted_value is None or truth_value is None:
            return predicted.strip() == truth.strip(), False
        exact = predicted_value == truth_value
        tolerance = max(Decimal("0.02"), abs(truth_value) * Decimal("0.01"))
        loose = abs(predicted_value - truth_value) <= tolerance
        return exact, loose
    # text fields
    predicted_norm = _normalize_shop(predicted)
    truth_norm = _normalize_shop(truth)
    exact = predicted_norm == truth_norm
    loose = exact or bool(predicted_norm and truth_norm and
                          (predicted_norm in truth_norm or truth_norm in predicted_norm))
    return exact, loose


# ---------------------------------------------------------------------------
# corpus loading
# ---------------------------------------------------------------------------

@dataclass
class CorpusItem:
    key: str
    image_path: Path
    truth: dict[str, Any]


def load_ground_truth(corpus_dir: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(corpus_dir) / "ground_truth.json"
    if not path.exists():
        raise FileNotFoundError(f"ground truth not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("images", payload)


def load_corpus(corpus_dir: str | Path) -> list[CorpusItem]:
    corpus = Path(corpus_dir)
    truth = load_ground_truth(corpus)
    items: list[CorpusItem] = []
    for key, entry in truth.items():
        image_path = corpus / key
        if not image_path.exists():
            continue
        items.append(CorpusItem(key=key, image_path=image_path, truth=entry))
    return items


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

@dataclass
class ImageOutcome:
    key: str
    truth: dict[str, Any]
    predicted: dict[str, str | None]
    heuristic_top1: dict[str, str | None]
    heuristic_confidence: dict[str, float]
    confidence: dict[str, float]
    resolvers: dict[str, str]
    exact: dict[str, bool]
    loose: dict[str, bool]
    heuristic_exact: dict[str, bool]
    timings: dict[str, float]
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "predicted": self.predicted,
            "truth": self.truth,
            "heuristic_top1": self.heuristic_top1,
            "heuristic_confidence": {k: round(v, 3) for k, v in self.heuristic_confidence.items()},
            "confidence": {k: round(v, 3) for k, v in self.confidence.items()},
            "resolvers": self.resolvers,
            "exact": self.exact,
            "loose": self.loose,
            "heuristic_exact": self.heuristic_exact,
            "timings_ms": {k: round(v, 1) for k, v in self.timings.items()},
            "warnings": self.warnings[:6],
            "error": self.error,
        }


@dataclass
class CorpusReport:
    fields: tuple[str, ...]
    images: list[ImageOutcome]
    metrics: dict[str, Any]
    config: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fields": list(self.fields),
            "images": [i.to_dict() for i in self.images],
            "metrics": self.metrics,
            "config": self.config,
            "generated_at": self.started_at,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _mean(values: Iterable[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 2) if values else None


def evaluate_corpus(
    corpus_dir: str | Path,
    *,
    config: PipelineConfig | None = None,
    fields: Iterable[str] = ("shop_name", "subtotal"),
    allow_llm: bool = True,
    allow_vlm: bool = True,
    limit: int | None = None,
    match: str | None = None,
) -> CorpusReport:
    config = config or PipelineConfig.from_env()
    fields = tuple(fields)
    pipeline = ReceiptPipeline(config=config)
    items = load_corpus(corpus_dir)
    if match:
        items = [i for i in items if re.search(match, i.key)]
    if limit:
        items = items[:limit]

    outcomes: list[ImageOutcome] = []
    for item in items:
        try:
            result: ExtractionResult = pipeline.run(
                item.image_path, fields=fields, allow_llm=allow_llm, allow_vlm=allow_vlm
            )
        except Exception as exc:  # keep the report complete
            outcomes.append(
                ImageOutcome(
                    key=item.key,
                    truth=item.truth,
                    predicted={f: None for f in fields},
                    heuristic_top1={f: None for f in fields},
                    heuristic_confidence={f: 0.0 for f in fields},
                    confidence={f: 0.0 for f in fields},
                    resolvers={f: "error" for f in fields},
                    exact={f: False for f in fields},
                    loose={f: False for f in fields},
                    heuristic_exact={f: False for f in fields},
                    timings={},
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        exact: dict[str, bool] = {}
        loose: dict[str, bool] = {}
        heuristic_exact: dict[str, bool] = {}
        heuristic_top1: dict[str, str | None] = {}
        heuristic_confidence: dict[str, float] = {}
        for name in fields:
            truth = item.truth.get(name)
            predicted = result.fields.get(name)
            e, l = compare_field(name, predicted, truth)
            exact[name] = e
            loose[name] = l
            top = (result.candidates.get(name) or [None])[0]
            heuristic_top1[name] = top["value"] if top else None
            heuristic_confidence[name] = float(top["confidence"]) if top else 0.0
            he, _ = compare_field(name, heuristic_top1[name], truth)
            heuristic_exact[name] = he
        outcomes.append(
            ImageOutcome(
                key=item.key,
                truth=item.truth,
                predicted={f: result.fields.get(f) for f in fields},
                heuristic_top1=heuristic_top1,
                heuristic_confidence=heuristic_confidence,
                confidence={f: round(result.confidence.get(f, 0.0), 3) for f in fields},
                resolvers={f: result.resolver.get(f, "heuristic") for f in fields},
                exact=exact,
                loose=loose,
                heuristic_exact=heuristic_exact,
                timings=dict(result.timings),
                warnings=list(result.warnings),
            )
        )

    metrics = summarize(outcomes, fields, config)
    return CorpusReport(
        fields=fields,
        images=outcomes,
        metrics=metrics,
        config={
            "llm_enabled": allow_llm and config.llm.enabled,
            "vlm_enabled": allow_vlm and config.vlm.enabled,
            "llm_model": config.llm.model if allow_llm else None,
            "accept_threshold": config.confidence.accept,
            "vlm_threshold": config.confidence.vlm_trigger,
        },
    )


def _at_gate(outcome: "ImageOutcome", field: str, config: PipelineConfig, heuristic: bool = False) -> bool:
    """Was this field above its acceptance gate?

    ``heuristic=True`` asks about the raw heuristic top-1 answer (what the
    pipeline would have said with no model available at all).
    """
    source = outcome.heuristic_confidence if heuristic else outcome.confidence
    return source.get(field, 0.0) >= config.confidence.gate_for(field)


def summarize(
    outcomes: list[ImageOutcome],
    fields: tuple[str, ...],
    config: PipelineConfig,
) -> dict[str, Any]:
    total = len(outcomes)
    if not total:
        return {"images": 0}

    solved_paths = {"heuristic": 0, "llm": 0, "vlm": 0, "unresolved": 0}
    for outcome in outcomes:
        resolvers = [outcome.resolvers.get(f, "heuristic") for f in fields]
        if all(r == "heuristic" for r in resolvers):
            solved_paths["heuristic"] += 1
        elif any(r == "vlm" for r in resolvers):
            solved_paths["vlm"] += 1
        elif any(r == "llm" for r in resolvers):
            solved_paths["llm"] += 1
        else:
            solved_paths["unresolved"] += 1

    # The plan's headline question: how often can the pipeline answer without
    # any model, and how good are those answers?
    gate_answered = [
        o for o in outcomes
        if all(o.confidence.get(f, 0.0) >= config.confidence.gate_for(f) for f in fields)
    ]
    gate_correct = [o for o in gate_answered if all(o.exact.get(f) for f in fields)]
    heuristic_sufficient = [
        o for o in outcomes
        if all(
            (o.heuristic_top1.get(f) not in (None, ""))
            and _at_gate(o, f, config, heuristic=True)
            for f in fields
        )
    ]
    heuristic_sufficient_correct = [
        o for o in heuristic_sufficient if all(o.heuristic_exact.get(f) for f in fields)
    ]

    metrics: dict[str, Any] = {
        "images": total,
        "errors": sum(1 for o in outcomes if o.error),
        "solve_path": solved_paths,
        "gates": {f: config.confidence.gate_for(f) for f in fields},
        # receipts whose every field cleared its gate (=> no model needed)
        "heuristic_sufficient_rate": round(len(heuristic_sufficient) / total, 4),
        "heuristic_sufficient_precision": (
            round(len(heuristic_sufficient_correct) / len(heuristic_sufficient), 4)
            if heuristic_sufficient else None
        ),
        "answered_at_gate": len(gate_answered),
        "answered_at_gate_precision": (
            round(len(gate_correct) / len(gate_answered), 4) if gate_answered else None
        ),
        "heuristic_only_rate": round(solved_paths["heuristic"] / total, 4),
        "llm_invocation_rate": round(
            sum(1 for o in outcomes if any(r == "llm" for r in o.resolvers.values())) / total, 4
        ),
        "vlm_fallback_rate": round(
            sum(1 for o in outcomes if any(r == "vlm" for r in o.resolvers.values())) / total, 4
        ),
        "fields": {},
        "latency_ms": {
            "ocr_mean": _mean(o.timings.get("ocr_ms") for o in outcomes),
            "heuristics_mean": _mean(o.timings.get("candidate_extraction_ms") for o in outcomes),
            "llm_mean": _mean(o.timings.get("llm_ms") for o in outcomes if o.timings.get("llm_ms")),
            "vlm_mean": _mean(o.timings.get("vlm_ms") for o in outcomes if o.timings.get("vlm_ms")),
            "total_mean": _mean(o.timings.get("total_ms") for o in outcomes),
            "total_max": round(max((o.timings.get("total_ms", 0.0) for o in outcomes), default=0.0), 1),
        },
    }

    for name in fields:
        exact = sum(1 for o in outcomes if o.exact.get(name))
        loose = sum(1 for o in outcomes if o.loose.get(name))
        heuristic = sum(1 for o in outcomes if o.heuristic_exact.get(name))
        resolved_by_llm = [o for o in outcomes if o.resolvers.get(name) == "llm"]
        corrections = sum(
            1 for o in resolved_by_llm if not o.heuristic_exact.get(name) and o.exact.get(name)
        )
        regressions = sum(
            1 for o in resolved_by_llm if o.heuristic_exact.get(name) and not o.exact.get(name)
        )
        gate = config.confidence.gate_for(name)
        at_gate = [o for o in outcomes if o.heuristic_confidence.get(name, 0.0) >= gate]
        metrics["fields"][name] = {
            "gate": gate,
            "heuristic_gate_coverage": round(len(at_gate) / total, 4),
            "heuristic_gate_precision": (
                round(sum(1 for o in at_gate if o.heuristic_exact.get(name)) / len(at_gate), 4)
                if at_gate else None
            ),
            "exact_accuracy": round(exact / total, 4),
            "loose_accuracy": round(loose / total, 4),
            "heuristic_top1_accuracy": round(heuristic / total, 4),
            "llm_resolved": len(resolved_by_llm),
            "llm_corrections": corrections,
            "llm_regressions": regressions,
            "mean_confidence": _mean(o.confidence.get(name, 0.0) for o in outcomes),
            "mean_confidence_correct": _mean(
                o.confidence.get(name, 0.0) for o in outcomes if o.exact.get(name)
            ),
            "mean_confidence_wrong": _mean(
                o.confidence.get(name, 0.0) for o in outcomes if not o.exact.get(name)
            ),
        }
    return metrics


def format_report(report: CorpusReport) -> str:
    metrics = report.metrics
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("Receipt extraction corpus report")
    lines.append("=" * 78)
    lines.append(f"images              : {metrics.get('images', 0)}  (errors: {metrics.get('errors', 0)})")
    solve = metrics.get("solve_path", {})
    lines.append(
        "solve path          : heuristic {heuristic} | llm {llm} | vlm {vlm} | unresolved {unresolved}".format(
            heuristic=solve.get("heuristic", 0), llm=solve.get("llm", 0),
            vlm=solve.get("vlm", 0), unresolved=solve.get("unresolved", 0),
        )
    )
    lines.append(
        f"gates               : "
        + ", ".join(f"{f}>={g}" for f, g in (metrics.get("gates") or {}).items())
    )
    sufficient_rate = metrics.get("heuristic_sufficient_rate")
    sufficient_precision = metrics.get("heuristic_sufficient_precision")
    lines.append(
        f"heuristic-sufficient: {sufficient_rate:.1%} of receipts "
        f"(every field above its gate); precision {sufficient_precision:.1%}"
        if sufficient_rate is not None and sufficient_precision is not None
        else f"heuristic-sufficient: {sufficient_rate}"
    )
    lines.append(f"heuristic-only rate : {metrics.get('heuristic_only_rate', 0):.1%}  "
                 f"(receipts needing no LLM)")
    lines.append(f"LLM invocation rate : {metrics.get('llm_invocation_rate', 0):.1%}")
    lines.append(f"VLM fallback rate   : {metrics.get('vlm_fallback_rate', 0):.1%}")
    latency = metrics.get("latency_ms", {})
    lines.append("-" * 78)
    lines.append("latency (ms)")
    for key in ("ocr_mean", "heuristics_mean", "llm_mean", "vlm_mean", "total_mean", "total_max"):
        value = latency.get(key)
        if value is not None:
            lines.append(f"  {key:<16}: {value}")
    lines.append("-" * 78)
    lines.append("per field")
    for name, field_metrics in metrics.get("fields", {}).items():
        lines.append(
            f"  {name}: exact {field_metrics['exact_accuracy']:.1%} | "
            f"loose {field_metrics['loose_accuracy']:.1%} | "
            f"heuristic top-1 {field_metrics['heuristic_top1_accuracy']:.1%} | "
            f"gate {field_metrics['gate']:.2f} covers "
            f"{field_metrics['heuristic_gate_coverage']:.1%} at "
            f"{field_metrics['heuristic_gate_precision']:.1%} precision | "
            f"llm resolved {field_metrics['llm_resolved']} "
            f"(corrections {field_metrics['llm_corrections']}, regressions {field_metrics['llm_regressions']}) | "
            f"conf correct {field_metrics['mean_confidence_correct']} vs wrong "
            f"{field_metrics['mean_confidence_wrong']}"
        )
    misses = [o for o in report.images if not all(o.exact.values())]
    if misses:
        lines.append("-" * 78)
        lines.append(f"misses ({len(misses)})")
        for outcome in misses[:25]:
            wrong = {
                name: {"predicted": outcome.predicted.get(name), "truth": outcome.truth.get(name),
                       "confidence": outcome.confidence.get(name), "resolver": outcome.resolvers.get(name)}
                for name in outcome.exact if not outcome.exact[name]
            }
            lines.append(f"  {outcome.key}: {json.dumps(wrong, ensure_ascii=False)}")
    lines.append("=" * 78)
    return "\n".join(lines)
