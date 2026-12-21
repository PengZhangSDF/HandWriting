# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen personal line criterion. No optimizer, OCR, writer classifier or training import.

A glyph is a list of strokes [x, y, milliseconds, pressure, measured width].
Continuous strokes spanning a boundary must retain their identity via joins.
"""
import numpy as np


def validate(glyphs,joins):
    if not glyphs or len(joins)!=len(glyphs)-1 or any(j not in (0,1) for j in joins):
        raise ValueError('Missing glyph or boundary')
    last=-np.inf
    for g in glyphs:
        if not g: raise ValueError('Empty glyph')
        for s in g:
            if s.ndim!=2 or s.shape[1]!=5 or len(s)<2 or not np.isfinite(s).all():
                raise ValueError('Missing motion channels')
            if s[0,2]<last or (np.diff(s[:,2])<0).any() or s[-1,2]<=s[0,2]:
                raise ValueError('Invalid timing')
            if (s[:,4]<=0).any() or (s[:,3]<0).any() or (s[:,3]>1).any():
                raise ValueError('Invalid pen measurement')
            last=s[-1,2]
