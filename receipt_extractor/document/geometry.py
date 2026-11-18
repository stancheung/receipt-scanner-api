"""Geometry helpers shared by line grouping, alignment and scoring."""

from __future__ import annotations

from ..ocr.types import BBox


def height(bbox: BBox) -> int:
    return max(0, bbox[3] - bbox[1])


def width(bbox: BBox) -> int:
    return max(0, bbox[2] - bbox[0])


def union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def union_all(boxes: list[BBox]) -> BBox:
    if not boxes:
        return (0, 0, 0, 0)
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return (x1, y1, x2, y2)


def center_x(bbox: BBox) -> float:
    return (bbox[0] + bbox[2]) / 2.0


def center_y(bbox: BBox) -> float:
    return (bbox[1] + bbox[3]) / 2.0


def vertical_overlap(a: BBox, b: BBox) -> float:
    """Overlap of the two vertical spans, as a fraction of the smaller span."""
    top = max(a[1], b[1])
    bottom = min(a[3], b[3])
    overlap = max(0, bottom - top)
    shortest = max(1, min(height(a), height(b)))
    return overlap / shortest


def horizontal_overlap(a: BBox, b: BBox) -> float:
    """Overlap of the two horizontal spans, as a fraction of the smaller span."""
    left = max(a[0], b[0])
    right = min(a[2], b[2])
    overlap = max(0, right - left)
    shortest = max(1, min(width(a), width(b)))
    return overlap / shortest


def horizontal_gap(a: BBox, b: BBox) -> int:
    """Horizontal distance between two boxes (0 when they overlap)."""
    if b[0] > a[2]:
        return b[0] - a[2]
    if a[0] > b[2]:
        return a[0] - b[2]
    return 0


def vertical_gap(a: BBox, b: BBox) -> int:
    """Vertical distance between two boxes (0 when they overlap)."""
    if b[1] > a[3]:
        return b[1] - a[3]
    if a[1] > b[3]:
        return a[1] - b[3]
    return 0


def row_aligned(a: BBox, b: BBox, tolerance_ratio: float = 0.5) -> bool:
    """True when two boxes sit on the same visual row.

    Tolerance is relative to the taller box, never a hard pixel count.
    """
    reference = max(height(a), height(b), 1)
    return abs(center_y(a) - center_y(b)) < tolerance_ratio * reference


def center_offset_ratio(bbox: BBox, page_width: int) -> float:
    """How far the box centre is from the page centre, normalised to [0, 1]."""
    if page_width <= 0:
        return 0.0
    return abs(center_x(bbox) - page_width / 2.0) / (page_width / 2.0)


def relative_height(bbox: BBox, median_height: float) -> float:
    """Box height divided by the page's median line height (1.0 == typical)."""
    if median_height <= 0:
        return 1.0
    return height(bbox) / median_height
