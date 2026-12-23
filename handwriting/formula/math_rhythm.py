# SPDX-License-Identifier: AGPL-3.0-only
"""Learned size, baseline and pair spacing of single-line handwritten math."""
from functools import lru_cache
import json
from handwriting.formula.math_ink import MODEL, merge, resize
import numpy as np


PATH = MODEL.with_name('rhythm.json')
EM = 67.


@lru_cache(2)
def parameters(stamp):
    model = json.loads(PATH.read_bytes())
    if model['version'] != 1:
        raise ValueError('公式间距模型版本不符')
    return model


def eligible(tokens, cells):
    return cells is not None and 3 <= len(tokens) <= 28 and any(
        c.isascii() and c.isalnum() for c in tokens)


def pair_gap(c, d, params):
    by_letter = params['letters']
    l = by_letter[c][4] if c in by_letter else 0
    r = by_letter[d][3] if d in by_letter else 0
    prior = params['gap'] + (l+r)*.65
    return params['pairs'].get(c, {}).get(d, prior)


def letter_box(c, b, pen, params, shape, vertical):
    """Scale a simple cell before attaching limits, accents or indices."""
    letter = params['letters'].get(c)
    if letter is None:
        return b
    w, h, center, _, _, reliability = letter
    weight = shape*reliability
    # Preserve the aspect of a personal letter. Shift the overall scale
    # of each modelled symbol towards its usual size in equations.
    sx = np.log(w*EM/b.w)
    sy = np.log(h*EM/b.h)
    predicted = np.log(max(w, h)*EM/max(b.w, b.h))
    base = weight*np.clip(predicted, -.46, .42)
    aspect = 0 if c in pen.letters else weight*np.clip((sx-sy)*.38, -.20, .20)
    if c in ('.', r'\cdot', r'\bullet'):
        base, aspect = 0., 0.
    scaled = resize(b, np.exp(base+aspect), np.exp(base-aspect))
    pos = (b.h/2-b.axis)*(1-vertical*reliability) + EM*center*vertical*reliability
    scaled.axis = -round(pos-scaled.h/2)
    return scaled


def place(tokens, cells, pen, params):
    """Retain this hand's trajectories, movement and a bounded portion of
    its aspect and height scatter. No style conditioning on target pixels.
    """
    shape, vertical, space = params['blend']
    parts = []
    x = 0
    for i, (c, b) in enumerate(zip(tokens, cells)):
        scaled = letter_box(c,b,pen,params,shape,vertical)
        parts.append((scaled, x, -scaled.axis))
        if i+1 < len(tokens):
            gap = pair_gap(c, tokens[i+1], params)
            shifted = pen.spacing + space*EM*(gap-params['gap'])
            x += scaled.w + int(np.clip(round(shifted), 5, 39))
    return merge(parts)
