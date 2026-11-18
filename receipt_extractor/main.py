"""CLI entry point.

Milestone-1 usage (OCR + heuristics, no model calls in the loop):

    PYTHONPATH= .venv/Scripts/python.exe -m receipt_extractor.main image.png --ocr-only
    PYTHONPATH= .venv/Scripts/python.exe -m receipt_extractor.main image.png --no-llm --no-vlm

Full pipeline:

    ./run.sh image.png
    ./run.sh image.png --fields shop_name subtotal total

Corpus evaluation:

    ./run.sh --eval tests/receipts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PipelineConfig
from .pipeline import ReceiptPipeline
from .document.lines import build_document


BAR = "=" * 78


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="receipt_extractor",
        description="Receipt image -> {shop_name, subtotal} via OCR + heuristics + small LLM.",
    )
    parser.add_argument("image", nargs="?", help="receipt image path")
    parser.add_argument("--fields", "-f", nargs="+", default=["shop_name", "subtotal"],
                        help="fields to extract (default: shop_name subtotal)")
    parser.add_argument("--out", "-o", help="write the verbose result JSON here")
    parser.add_argument("--results-dir", help="directory for per-image result JSON")
    parser.add_argument("--no-llm", action="store_true", help="disable the small-LLM resolver")
    parser.add_argument("--no-vlm", action="store_true", help="disable the VLM fallback")
    parser.add_argument("--ocr-only", action="store_true",
                        help="stop after OCR + document construction (milestone 1 view)")
    parser.add_argument("--json", action="store_true", help="print the result JSON to stdout")
    parser.add_argument("--compact", action="store_true", help="print a one-line summary per image")
    parser.add_argument("--eval", metavar="CORPUS_DIR",
                        help="evaluate against a corpus directory with ground_truth.json")
    parser.add_argument("--limit", type=int, help="evaluate only the first N corpus images")
    parser.add_argument("--match", help="evaluate only corpus images whose key matches this regex")
    parser.add_argument("--report", help="write the evaluation report JSON here")
    parser.add_argument("--quiet", "-q", action="store_true", help="suppress the human summary")
    return parser


def _print_ocr_view(result) -> None:
    document = result.document
    print(BAR)
    print(f"OCR: {result.ocr.engine}  tokens={len(result.ocr.tokens)}  "
          f"lines={len(document.lines)}  "
          f"({result.ocr.image_width}x{result.ocr.image_height}px, "
          f"{result.timings.get('ocr_ms', 0):.0f} ms)")
    print(BAR)
    for line in document.lines:
        print(f"[{line.index:>3}] y={line.y1:>4}-{line.y2:<4} {line.text}")
        for token_id in line.token_ids:
            token = document.token(token_id)
            if token is None:
                continue
            kind = f" [{token.kind}]" if token.kind != "text" else ""
            print(f"        {token.id:>4}: {token.text!r} conf={token.confidence:.2f} "
                  f"bbox={list(token.bbox)}{kind}")
    print(BAR)
    arithmetic = result.analysis
    if arithmetic:
        print("ARITHMETIC")
        for value in arithmetic.values:
            print(f"  value {value.value_str:>12}  x{value.occurrences}  tokens={value.token_ids}")
        for relation in arithmetic.sum_relations:
            print(f"  sum    {relation.to_dict()['expression']}")
        print(BAR)


def _print_summary(result) -> None:
    print(f"image      : {result.image}")
    for name, value in result.fields.items():
        print(f"{name:<11}: {value!r}  (confidence {result.confidence.get(name, 0.0):.2f}, "
              f"resolver {result.resolver.get(name, '?')})")
    print(f"timings ms : " + ", ".join(f"{k}={v:.1f}" for k, v in result.timings.items()))
    for name, items in result.candidates.items():
        top = items[:3]
        rendered = ", ".join(f"{c['value']!r}@{c['confidence']:.2f}[{c['method']}]" for c in top)
        print(f"candidates {name}: {rendered or '(none)'}")
    for warning in result.warnings:
        print(f"warning    : {warning}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = PipelineConfig.from_env()
    if args.results_dir:
        config.results_dir = Path(args.results_dir)
    if args.fields:
        config.fields = tuple(args.fields)

    if args.eval:
        from .evaluation.metrics import evaluate_corpus, format_report

        report = evaluate_corpus(
            args.eval,
            config=config,
            fields=tuple(args.fields),
            allow_llm=not args.no_llm,
            allow_vlm=not args.no_vlm,
            limit=args.limit,
            match=args.match,
        )
        print(format_report(report))
        target = Path(args.report) if args.report else config.results_dir / "evaluation.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report.to_json(), encoding="utf-8")
        print(f"\nreport written to {target}")
        return 0

    if not args.image:
        _build_parser().print_help()
        return 2

    image = Path(args.image)
    if not image.exists():
        print(f"error: image not found: {image}", file=sys.stderr)
        return 1

    pipeline = ReceiptPipeline(config=config)

    if args.ocr_only:
        ocr, document, analysis, timings = pipeline.preprocess(image)
        from .pipeline import ExtractionResult

        result = ExtractionResult(image=str(image))
        result.ocr, result.document, result.analysis = ocr, document, analysis
        result.timings = timings
        if not args.quiet:
            _print_ocr_view(result)
        target = Path(args.out) if args.out else config.results_dir / f"{image.stem}.ocr.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(result.to_json(verbose=True), encoding="utf-8")
        print(f"ocr representation written to {target}")
        return 0

    result = pipeline.run(
        image,
        fields=args.fields,
        allow_llm=not args.no_llm,
        allow_vlm=not args.no_vlm,
    )

    if args.json:
        print(result.to_json(verbose=True))
    elif args.compact:
        import json

        print(json.dumps(result.compact(), ensure_ascii=False))
    elif not args.quiet:
        _print_summary(result)

    target = Path(args.out) if args.out else config.results_dir / f"{image.stem}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(result.to_json(verbose=True), encoding="utf-8")
    if not args.quiet:
        print(f"\nfull result written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
