# SPDX-License-Identifier: AGPL-3.0-only
"""Map reviewed right-hand character starts to Style90 strokes without resampling.

Raw locators use the recorder's original zero-based indices. The low-level
adapter instead takes positions in the cleaned, time-ordered stroke arrays.
"""
from __future__ import annotations
import numpy as np
from pencil.sentence_alignment import ordered_stroke_points, sentence_directory, validate_alignment
from . import style90
from .line_data import clean
from .paperink import Page, read


def clean_with_raw_indices(page):
    """Use the frozen cleanup and retain source point numbers in display order."""
    strokes = clean(page)
    raw_indices = []
    for i, (stroke, raw) in enumerate(zip(strokes, page.data["strokes"], strict=True)):
        ordered = ordered_stroke_points(raw)
        indices = [j for j, _ in ordered]
        if isinstance(page, Page):
            # Compare the final hardware readings, including any corrections.
            # Only the release may have no force. Mirror clean() on a copy so
            # the recording and its pressure-validity mask stay unchanged.
            channels = page.points[page.offsets[i] + np.asarray(indices)][:, [0, 1, 3, 4]]
            if ordered[-1][1]["phase"] == "up" and np.isnan(channels[-1, 2]):
                channels[-1, 2] = 0.
        else:
            channels = [[p[k] for k in ("x", "y", "pressure", "width")] for _, p in ordered]
        if not np.array_equal(stroke[:, [0, 1, 3, 4]], channels):
            raise ValueError("Source point order differs from scoring cleanup")
        raw_indices.append(indices)
    return strokes, raw_indices


def adapt_reviewed_alignment(strokes, boundaries):
    """Return (glyphs, joins) using cleaned (stroke, point) right-hand anchors.

    An anchor at the start of a later stroke means a lift. An interior
    anchor belongs to both adjacent glyphs and represents a continuous
    contact. Each original edge is rendered exactly once. The caller must
    verify approval and the expected character count before using this API.
    """
    arrays = [np.asarray(s, dtype=float) for s in strokes]
    style90.validate([arrays], [])
    glyphs, joins = [], []
    start_stroke = start_point = 0
    for anchor in boundaries:
        if (not isinstance(anchor, (list, tuple)) or len(anchor) != 2 or
                any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                    for i in anchor)):
            raise ValueError("Boundary must be an integer (stroke, point) pair")
        stroke, point = map(int, anchor)
        if not (0 <= stroke < len(arrays) and 0 <= point < len(arrays[stroke]) - 1):
            raise ValueError("Boundary must leave at least two points on its right")
        if (stroke, point) <= (start_stroke, start_point):
            raise ValueError("Boundaries must increase in cleaned point order")
        pieces = [arrays[i][start_point if i == start_stroke else 0:].copy()
                  for i in range(start_stroke, stroke)]
        if point:
            first = start_point if stroke == start_stroke else 0
            pieces.append(arrays[stroke][first:point + 1].copy())
        glyphs.append(pieces)
        joins.append(int(point > 0))
        start_stroke, start_point = stroke, point
    glyphs.append([arrays[start_stroke][start_point:].copy(),
                   *(s.copy() for s in arrays[start_stroke + 1:])])
    style90.validate(glyphs, joins)  # Reject zero-duration cuts, including tied timestamps.
    if any(np.ptp(np.vstack(g)[:, :2], axis=0).max() < 1e-6 for g in glyphs):
        raise ValueError("Zero extent in reviewed glyph")
    return glyphs, joins


def adapt_raw_boundaries(strokes, raw_indices, boundaries):
    """Resolve original recorder point numbers after deduplication and sorting."""
    positions = {}
    for i, (stroke, indices) in enumerate(zip(strokes, raw_indices, strict=True)):
        if len(stroke) != len(indices) or len(set(indices)) != len(indices) or indices[0] != 0:
            raise ValueError("Invalid source point map")
        for j, raw in enumerate(indices):
            positions[i, raw] = (i, j)
    anchors = []
    for b in boundaries:
        if (not isinstance(b, dict) or set(b) != {"stroke_index", "point_index"}
                or any(type(v) is not int for v in b.values())):
            raise ValueError("Invalid original point locator")
        pos = positions.get((b["stroke_index"], b["point_index"]))
        if pos is None:
            raise ValueError("Boundary refers to a missing or removed source point")
        anchors.append(pos)
    return adapt_reviewed_alignment(strokes, anchors)


def adapt_reviewed_sidecar(alignment, source=None, *, root=None, profile_id=None):
    """Verify a reviewed paperink-char-align/1 sentence and return (glyphs, joins)."""
    checked = validate_alignment(alignment, source, root=root, require_reviewed=True)
    # Older recordings predate profile IDs. Their manifest and reviewed
    # annotation must both live under the supplied profile root.
    task = checked["doc"]["sentence"]
    if profile_id is not None and task.get("profile", profile_id) != profile_id:
        raise ValueError("整句原稿的录入档案与当前档案不一致")
    ref = alignment["source"]
    page = read(sentence_directory(root) / ref["path"])
    if page.sha != ref["sha256"] or not page.measured.any():
        raise ValueError("Sentence changed or lacks measured pressure")
    page.training_example(checked["text"], hold="")  # Check complete pen events and page timing.
    strokes, raw_indices = clean_with_raw_indices(page)
    return adapt_raw_boundaries(strokes, raw_indices, checked["boundaries"])
