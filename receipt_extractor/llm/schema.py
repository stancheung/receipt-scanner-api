"""Prompt + response-schema construction for the LLM resolver.

Design rule from the plan: the model never invents text.  It is shown the
*structured* OCR (lines, token ids, geometry) and may only answer with token
ids.  The application then looks the value up itself.
"""

from __future__ import annotations

from typing import Any, Iterable

from ..document.lines import Document


SYSTEM_PROMPT = (
    "You are a receipt field resolver. You are given OCR output of a receipt as "
    "numbered lines and tokens. You must select the token ids that contain the "
    "requested fields. Never invent text or numbers: every value must come from "
    "the supplied tokens. Answer with JSON only."
)


def _token_label(token) -> str:
    flags = []
    if token.kind == "money":
        flags.append("money")
    suffix = f" [{','.join(flags)}]" if flags else ""
    return (
        f'{token.id}: "{token.normalized}" conf={token.confidence:.2f} '
        f"bbox={list(token.bbox)}{suffix}"
    )


def build_structured_ocr(
    document: Document,
    *,
    max_lines: int = 120,
    max_tokens_per_line: int = 12,
) -> str:
    """Compact, structured OCR representation (never raw OCR text)."""
    out: list[str] = [
        f"IMAGE: {document.width}x{document.height}px, {len(document.lines)} lines, "
        f"{len(document.tokens)} tokens."
    ]
    for line in document.lines[:max_lines]:
        tokens = [document.token(tid) for tid in line.token_ids]
        tokens = [t for t in tokens if t is not None][:max_tokens_per_line]
        body = "\n".join(f"    {_token_label(t)}" for t in tokens)
        out.append(f'[LINE {line.index}] y={line.y1}-{line.y2} text="{line.text}"\n{body}')
    if len(document.lines) > max_lines:
        out.append(f"... {len(document.lines) - max_lines} further lines omitted ...")
    return "\n".join(out)


def build_hints(candidates: dict[str, list[Any]] | None, analysis: Any | None) -> str:
    """Optional evidence block: heuristic candidates and arithmetic facts.

    Marked as *possibly wrong* so the model does not simply copy it.
    """
    parts: list[str] = []
    if candidates:
        lines = ["HEURISTIC CANDIDATES (possibly wrong, verify against the OCR above):"]
        for field_name, items in candidates.items():
            top = items[:5]
            if not top:
                lines.append(f"  {field_name}: none")
                continue
            rendered = ", ".join(
                f'"{c.value}" (tokens {c.token_ids}, confidence {c.confidence:.2f})' for c in top
            )
            lines.append(f"  {field_name}: {rendered}")
        parts.append("\n".join(lines))
    if analysis is not None and getattr(analysis, "sum_relations", None):
        lines = ["ARITHMETIC FACTS:"]
        for relation in analysis.sum_relations[:5]:
            lines.append(f"  {relation.to_dict()['expression']}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def build_user_prompt(
    document: Document,
    fields: Iterable[str],
    *,
    candidates: dict[str, list[Any]] | None = None,
    analysis: Any | None = None,
    max_lines: int = 120,
) -> str:
    fields = list(fields)
    ocr_block = build_structured_ocr(document, max_lines=max_lines)
    hints = build_hints(candidates, analysis)
    field_lines = "\n".join(f'  - "{name}"' for name in fields)

    instructions = [
        "Task: for each requested field, select the OCR token id(s) that hold its value.",
        "Requested fields:",
        field_lines,
        "",
        "Rules:",
        "  1. Only use token ids that appear in the OCR listing.",
        "  2. A field may need several ids when its value is split across tokens.",
        "  3. If a field is genuinely absent, return an empty list for it.",
        "  4. Prefer the token(s) that a human reading the receipt would point at:",
        "     e.g. for a subtotal prefer a 小计/subtotal label over a 总计/total label.",
        "  5. Pay attention to the geometry: labels and their amounts sit on the same",
        "     visual row, or the amount is right below/above the label.",
        "",
        "Answer strictly in JSON:",
        "{",
        *[f'  "{name}_token_ids": [<int>, ...],' for name in fields],
        '  "confidence": {' + ", ".join(f'"{name}": <0..1>' for name in fields) + "}",
        "}",
    ]
    blocks = [ocr_block]
    if hints:
        blocks.append(hints)
    blocks.append("\n".join(instructions))
    return "\n\n".join(blocks)


def build_response_schema(fields: Iterable[str]) -> dict[str, Any]:
    """JSON schema forcing ``<field>_token_ids`` plus confidences."""
    fields = list(fields)
    properties: dict[str, Any] = {}
    for name in fields:
        properties[f"{name}_token_ids"] = {
            "type": "array",
            "items": {"type": "integer"},
            "description": f"OCR token ids holding the value of {name}",
        }
    properties["confidence"] = {
        "type": "object",
        "properties": {name: {"type": "number", "minimum": 0, "maximum": 1} for name in fields},
        "required": fields,
    }
    required = [f"{name}_token_ids" for name in fields] + ["confidence"]
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def parse_token_id_payload(payload: dict[str, Any], fields: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Extract ``{field: {token_ids, confidence}}`` from a resolver reply."""
    out: dict[str, dict[str, Any]] = {}
    confidence = payload.get("confidence") or {}
    for name in fields:
        raw_ids = payload.get(f"{name}_token_ids")
        if raw_ids is None:
            raw_ids = payload.get(name) if isinstance(payload.get(name), list) else []
        ids: list[int] = []
        for value in raw_ids or []:
            try:
                ids.append(int(value))
            except (TypeError, ValueError):
                continue
        declared = confidence.get(name) if isinstance(confidence, dict) else None
        try:
            declared_confidence = float(declared) if declared is not None else None
        except (TypeError, ValueError):
            declared_confidence = None
        out[name] = {"token_ids": ids, "declared_confidence": declared_confidence}
    return out
