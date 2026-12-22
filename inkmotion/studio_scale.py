# SPDX-License-Identifier: AGPL-3.0-only
"""Original relative ink extent for each writing source, independent of shape."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]/"shared_models/layout"


@lru_cache(1)
def population():
    return json.loads((BASE/"native-scale.json").read_bytes())["ratio"]


def measured(examples):
    # Do not mix units of a cropped photo, a tablet cell and a sentence.
    by_group = defaultdict(dict)
    for c, e in examples.items():
        if e.source_extent is None:
            continue
        value = float(np.max(e.source_extent))
        if value > 0 and np.isfinite(value):
            by_group[e.source_group][c] = value
    table = {}
    for values in by_group.values():
        if len(values) >= 4:
            typical = float(np.median(list(values.values())))
            table.update({k: v/typical for k, v in values.items()})
    return table


@lru_cache(1)
def _size_limits():
    # Use the same reference across writers and pages. A single unusually
    # large recording must not set the reference for the rest of the text.
    ratios = np.fromiter(population().values(), dtype=float)
    return tuple(map(float, np.percentile(ratios, [90, 99])))


def display_extent(value):
    """Keep regular ink sizes exact and ease only the upper tail toward P99."""
    start, limit = _size_limits()
    if value <= start:
        return value
    excess = value - start
    room = limit - start
    # Slope one at the join, decreasing smoothly without a hard cut-off.
    return start + room * (excess / (room + excess))


@lru_cache(1)
def _public_sizes():
    from handwriting.pen.pen_model import medians
    template = medians()
    low, start = np.percentile(list(population().values()), [1, 10])
    sizes = {}
    for c, v in population().items():
        # A population estimate is weak evidence of a tiny personal glyph.
        # Keep isolated marks at their measured length, even when very short.
        if v < start and len(template.get(c, ())) > 1:
            deficit = start - v
            v = float(start - (start-low)*deficit/(start-low+deficit))
        sizes[c] = display_extent(v)
    return sizes


def layout(base, known):
    # Only adjust automatic layout. Keep the measured references, glyph
    # coordinates and subsequent user-specified font scaling untouched.
    sizes = _public_sizes().copy()
    # Personal measurements always supersede the lower-tail adjustment.
    sizes.update((c, display_extent(v)) for c, v in known.items())
    return dict(base or {}, native_extent=sizes)


def native_factor(mask, extent):
    """Rescale isotropically. No stretching of width relative to height."""
    y, x = np.nonzero(mask > 34)
    if not len(x):
        return 1.
    diameter = max(np.ptp(x), np.ptp(y))+1
    return 70. * extent / diameter
