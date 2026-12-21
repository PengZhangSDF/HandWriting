# SPDX-License-Identifier: AGPL-3.0-only
"""Read paperink/1 from either recorder. Import never trains on an unlabelled page.

The recorder owns pencil/. This module only reads the supplied JSON. Device data
and the displayed brush width remain separate, including on the release event.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

SCHEMA = 'paperink/1'
FIELDS = ('x', 'y', 't', 'pressure', 'width', 'altitude', 'azimuth',
          'tiltX', 'tiltY', 'force', 'maxForce', 'rawTime', 'estimated', 'pending')
PHASES = ('down', 'move', 'up', 'cancel')
UNITS = {'uikit': 'pt', 'webkit-pointer': 'css-px', 'web-pointer': 'css-px'}
ROOT = Path(__file__).resolve().parents[1]


def guided_plan():
    plan = json.loads((ROOT/'pencil'/'plan.json').read_text('utf8'))
    if set(plan) != {'train', 'validation', 'test'}:
        raise ValueError('unknown guided recording split')
    chars = ''.join(plan.values())
    if not chars or len(chars) != len(set(chars)):
        raise ValueError('guided prompts must be disjoint')
    return plan


def check_task(data, transcript):
    task = data.get('task')
    if task is None:
        return
    plan = guided_plan()
    index = task.get('index')
    if (task.get('split') != 'train' or type(index) is not int or
            not 0 <= index < len(plan['train']) or plan['train'][index] != transcript
            or task.get('text') != transcript or data.get('label') != transcript):
        raise ValueError('guided prompt unavailable for training')


def _number(value, optional=False):
    if value is None and optional:
        return math.nan
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('expected a finite number')
    return float(value)


def _reading(p):
    corrections = p.get('corrections', [])
    if not isinstance(corrections, list):
        raise ValueError('invalid correction history')
    # Coordinates and pressures at the top level are the recorder's final values.
    # Hardware force, raw timestamp and pending estimates live in the reading.
    last = corrections[-1] if corrections else p.get('initial', {})
    if not isinstance(last, dict):
        raise ValueError('invalid hardware reading')
    row = [_number(p[k] if k in p else last.get(k), k not in ('x', 'y', 't', 'width'))
           for k in FIELDS]
    if not 0 < row[4] <= 100 or (math.isfinite(row[3]) and not 0 <= row[3] <= 1):
        raise ValueError('invalid pen width or pressure')
    return row


@dataclass
class Page:
    raw: bytes
    data: dict
    points: np.ndarray
    phase: np.ndarray
    stroke_id: np.ndarray
    offsets: np.ndarray
    complete: np.ndarray
    measured: np.ndarray
    velocity: np.ndarray

    @property
    def sha(self):
        return sha256(self.raw).hexdigest()

    @property
    def unit(self):
        return self.data['canvas'].get('unit', UNITS[self.data['source']])

    @property
    def ink(self):
        return self.complete[self.stroke_id]

    def channel(self, name):
        return self.points[:, FIELDS.index(name)]

    def tensors(self):
        """Ragged page, point-aligned masks and seconds, no synthetic pen-down edges."""
        ends = np.zeros(len(self.points), bool)
        ends[self.offsets[1:]-1] = True
        edges = self.ink & ~ends
        return dict(xy=self.points[:, :2].copy(),
                    t_seconds=(self.channel('t')-self.channel('t')[0])/1000,
                    next_down=edges, stroke_id=self.stroke_id.copy(),
                    valid=self.ink, velocity=self.velocity.copy(),
                    pressure=self.channel('pressure').copy(),
                    pressure_valid=self.measured.copy(),
                    angles=self.points[:, 5:9].copy(), phase=self.phase.copy())

    def summary(self):
        return dict(schema=SCHEMA, source=self.data['source'], sha256=self.sha,
                    unit=self.unit, points=len(self.points), strokes=len(self.complete),
                    usable_strokes=int(self.complete.sum()), hover=len(self.data.get('hover', [])),
                    pressure_samples=int(self.measured.sum()),
                    timed_segments=int(np.isfinite(self.velocity[:, 0]).sum()),
                    pen_down_edges=int(self.tensors()['next_down'].sum()))

    def training_example(self, transcript, *, hold):
        """A whole confirmed page is either admitted or withheld. No inferred segmentation."""
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError('an explicit transcript is required for training')
        check_task(self.data, transcript)
        if set(transcript) & set(hold):
            raise ValueError('held-out text in recording')
        if not self.complete.all():
            raise ValueError('unconfirmed, mouse or interrupted strokes in labelled page')
        if np.any(np.diff(self.channel('t')) < 0):
            raise ValueError('ambiguous page chronology')
        return dict(transcript=transcript, sha256=self.sha, unit=self.unit,
                    source=self.data['source'], **self.tensors())


def parse(raw: bytes) -> Page:
    """Keep the exact bytes, including estimates, corrections, hover, device and units."""
    def nonfinite(s):
        raise ValueError('nonfinite JSON token')
    data = json.loads(raw.decode('utf-8-sig'), parse_constant=nonfinite)
    if not isinstance(data, dict) or data.get('schema') != SCHEMA or data.get('source') not in UNITS:
        raise ValueError('unsupported paperink source or schema')
    try:
        canvas = data['canvas']
        expected = UNITS[data['source']]
        if canvas.get('unit', expected) != expected or not all(
                0 < _number(canvas[k]) <= 32768 for k in ('width', 'height')):
            raise ValueError('invalid canvas or coordinate units')
        if not isinstance(data.get('hover', []), list):
            raise ValueError('invalid hover data')
        strokes = data['strokes']
        if not isinstance(strokes, list) or not strokes:
            raise ValueError('empty page')
        rows, phases, offsets, usable = [], [], [0], []
        for s in strokes:
            pts = s['points']
            if not isinstance(pts, list) or not pts or s['tool'] not in ('pen', 'mouse'):
                raise ValueError('empty stroke or unsupported tool')
            seq = [PHASES.index(p['phase']) for p in pts]
            if seq[0] != 0 or any(k != 1 for k in seq[1:-1]):
                raise ValueError('ambiguous pen boundaries')
            block = [_reading(p) for p in pts]
            if any(a[2] > b[2] for a, b in zip(block, block[1:])):
                raise ValueError('time reversed inside stroke')
            usable.append(s['tool'] == 'pen' and not s.get('interrupted', False)
                          and seq[-1] == PHASES.index('up'))
            phases.extend(seq)
            rows.extend(block)
            offsets.append(len(rows))
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError('malformed paperink recording') from exc

    a = np.array(rows, dtype='f8')
    offsets = np.array(offsets, dtype='i8')
    ids = np.repeat(np.arange(len(strokes), dtype='i4'), np.diff(offsets))
    complete = np.array(usable, dtype=bool)
    phase = np.asarray(phases, dtype='u1')
    # Do not interpolate over an up, an interruption or duplicate timestamps.
    v = np.full((len(a), 2), np.nan)
    dt = np.diff(a[:, 2]) / 1000
    good = np.flatnonzero((np.diff(ids) == 0) & (dt > 0) & complete[ids[1:]])
    v[good+1] = (a[good+1, :2] - a[good, :2]) / dt[good, None]
    measured = (complete[ids] & (phase < 2) & np.isfinite(a[:, 3])
                & (np.nan_to_num(a[:, 12:14]) == 0).all(1))
    # A constant Pointer Events fallback (often 0.5 until up) is not dynamics.
    if measured.sum() and np.ptp(a[measured, 3]) < 1.e-5:
        measured[:] = False
    return Page(raw, data, a, phase, ids, offsets, complete, measured, v)


def read(path: str | Path) -> Page:
    return parse(Path(path).read_bytes())
