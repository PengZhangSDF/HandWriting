# SPDX-License-Identifier: AGPL-3.0-only
"""Keep model strokes available for layout without changing the 96px evidence."""
import math
import numpy as np
from .geometry import render


def taper_stroke(points, nib):
    """Subtle print-only variation for constant-width SDT, not sensed pressure."""
    # Insert samples on the original segments to retain every corner. Compute
    # attack, release and change in direction in distance units, not point IDs.
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    length = float(distance[-1])
    if length < nib:
        return np.column_stack((points, np.full(len(points), nib)))
    t = np.unique(np.r_[distance, np.linspace(0, length, math.ceil(length)+1)])
    def sample(s):
        return np.column_stack([np.interp(s, distance, axis) for axis in points.T])
    pos = sample(t)
    left, right = pos - sample(t-nib), sample(t+nib) - pos
    denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    cosine = np.divide((left*right).sum(1), denom, out=np.ones_like(t), where=denom>1.e-5)
    turn = (1. - cosine.clip(-1, 1)) * .5
    relative = 1. + .13*turn - .12*np.exp(-t/nib) - .27*np.exp((t-length)/nib)
    return np.column_stack((pos, relative*nib))


def mean_width(strokes):
    """Integrate pressure-dependent width along ink, excluding pen-up travel."""
    area = length = 0.
    for row in strokes:
        delta = np.diff(row[:, :2], axis=0)
        ds = np.hypot(delta[:, 0], delta[:, 1])
        area += float(ds @ ((row[:-1, 2] + row[1:, 2]) * .5))
        length += float(ds.sum())
    if length <= 1.e-6:
        return float(np.mean([r[:, 2].mean() for r in strokes]))
    return area / length


class PenPath:
    def __init__(self, rows, nib):
        # No sensor channels are needed for printing. Keep a separate copy so
        # observations and later ink adjustments cannot affect model output.
        self.rows = tuple(np.array(r[:, :3], dtype="f", copy=True) for r in rows)
        self.mean = mean_width(self.rows)
        self.nib = float(nib)
        self.last = None

    def scaled(self, scale, slant, zoom):
        # Size the centreline separately from the nib. One multiplier for all
        # contacts preserves the relative thickness at every pressure sample.
        matrix = np.float32([[scale, slant], [0, scale]])
        points = [r[:, :2] @ matrix.T for r in self.rows]
        gain = self.nib * zoom / max(self.mean, 1.e-5)
        widths = [r[:, 2] * gain for r in self.rows]
        return points, widths

    def print_mask(self, scale, slant, zoom):
        key = (scale, slant, zoom)
        last = self.last
        if last is not None and last[0] == key:
            return last[1]
        points, widths = self.scaled(*key)
        radius = max(float(np.abs(p).max()) + .5*float(w.max())
                     for p,w in zip(points, widths))
        if not math.isfinite(radius) or radius > 2048:
            raise ValueError("字幅过大，请检查字号")
        half = math.ceil(radius) + 5
        # Draw once at the final size. Even the thinnest terminal is sampled
        # before reduction. No operation on the outline closes narrow gaps.
        result = render(points, widths, scale=max(1,min(6,768//half)),
                        softness=.22, half_side=half)
        if half <= 128:
            self.last = (key, result)
        return result


class StrokeTile(np.ndarray):
    """Original model pixels plus a pen path retained only on explicit copies."""
    path = None

    def __new__(cls, mask, rows, nib):
        value = np.asarray(mask).view(cls)
        value.path = PenPath(rows, nib)
        return value

    def copy(self, order="C"):
        out = super().copy(order)
        out.path = self.path
        return out
