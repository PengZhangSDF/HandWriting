# SPDX-License-Identifier: AGPL-3.0-only
"""Retain simple repeated movements which have a clearly visible endpoint.

These rules only correct a genuine, isolated short mark or a missing return
after a long stroke. A continuous gesture is never cut to isolate the mark.
"""
from __future__ import annotations
import numpy as np
from .refine26 import end_piece,terminal_bend
from . import geometry as geo


def flourish(c,st,seq,level=1.):
    if not st.online:return seq
    original=end_piece(c,seq[-1])
    if original is None:return seq
    norm,rot,axis=original
    # A return is a change of direction after reaching the extremum.
    # The final tip must still be near the bottom to be eligible.
    if np.linalg.norm(norm[-1]-norm[11])>.12:return seq
    proposal=terminal_bend(c,seq,st)
    if proposal is seq:return seq
    end=proposal[-1]
    move=end[-1]-end[11]
    if np.linalg.norm(move)<4. or move@rot[:,1]>-.3:return seq
    # Keep the existing downstroke intact. The return remains part of
    # that same pen contact and cannot introduce a new lift.
    tip=seq[-1][-1]
    tail=tip+(end[12:]-end[11])*level
    attached=np.concatenate([seq[-1],tail])
    moved=geo.center([*seq[:-1],geo.smooth_line(attached,.18,1.25)],72.)
    return moved
