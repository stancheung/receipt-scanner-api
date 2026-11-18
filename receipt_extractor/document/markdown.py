"""Rebuild a readable page from token boxes (backends with no layout model).

Indra OCR ships its own structured render (headings, paragraphs, tables); the
rapidocr/paddle wrappers only return lines and boxes.  This module is the
fallback the pipeline fills ``OCRResult.markdown`` from, so the web "markdown"
tab and archived captures show a page view under every backend.

It is a display aid, not a source of fields: extraction still reads tokens.

Two cheap signals, both relative to the page so the same rules work on a phone
photo and a 300 dpi scan:

* a horizontal gap wider than ``CELL_GAP_RATIO`` median line heights splits a
  line into table cells (``总计      284.20`` -> one two-column row);
* consecutive multi-cell lines share one table, single-cell lines are
  paragraphs.

Output is the same dialect indra uses - markdown headings/paragraphs plus
literal ``<table>`` HTML - which is exactly what ``static/index.html`` already
whitelists.  Cell text is emitted raw: the page script escapes the whole string
before re-enabling only the table tags.
"""

from __future__ import annotations

from .lines import Document, DocumentToken, Line

CELL_GAP_RATIO = 1.2


def _cells(line: Line, tokens: dict[int, DocumentToken], gap: float) -> list[str]:
    """Split one line into cells at the wide horizontal gaps, left to right."""
    cells: list[list[str]] = []
    edge: float | None = None  # right edge of the cell being filled
    for token_id in line.token_ids:
        token = tokens.get(token_id)
        if token is None:
            continue
        text = token.text.strip()
        if not text:
            continue
        starts_new_cell = edge is not None and token.x1 - edge > gap
        if edge is None or starts_new_cell:
            cells.append([text])
        else:
            cells[-1].append(text)
        # max(), not token.x2: overlapping boxes would otherwise produce a
        # negative gap and glue later cells onto earlier ones.
        edge = float(token.x2) if edge is None else max(edge, float(token.x2))
    return [" ".join(cell) for cell in cells]


def render_markdown(
    document: Document,
    *,
    cell_gap_ratio: float = CELL_GAP_RATIO,
) -> str:
    """Render ``document`` as markdown + HTML tables in reading order."""
    gap = max(1.0, document.median_line_height() * cell_gap_ratio)
    blocks: list[str] = []
    rows: list[list[str]] = []

    def flush_table() -> None:
        if not rows:
            return
        body = "\n".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        blocks.append(f"<table>\n{body}\n</table>")
        rows.clear()

    for line in document.lines:
        cells = _cells(line, document.tokens_by_id, gap)
        if not cells:
            continue
        if len(cells) > 1:
            rows.append(cells)
        else:
            flush_table()
            blocks.append(cells[0])
    flush_table()
    return "\n\n".join(blocks)
