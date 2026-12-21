# SPDX-License-Identifier: AGPL-3.0-only
"""Writer-specific regularization of pen motion and inter-stroke spacing.

Only pooled statistics are kept in a checkpoint. Reference geometry is
computed from the same public paths as the component encoder.
"""
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np

from handwriting.pen import pen_model as pm
from handwriting.pen import pen_pressure
from handwriting.pen import pen_structure as geom
from handwriting.pen import pen_trace

_STATIONS = np.linspace(.02, .98, 11)
_SHIFTS = np.mgrid[-7:8, -7:8].reshape(2,-1).T.astype('float32')
_SHIFTS = _SHIFTS[np.linalg.norm(_SHIFTS,axis=1) <= 7]


class Run(NamedTuple):
    stroke: int
    start: int
    end: int
    axis: int  # horizontal 0, vertical 1

    def points(self, q):
        return q[self.stroke, self.start:self.end+1]


def separation(a, b, q):
    """Signed distance between facing runs at the same axial positions."""
    u, v = a.axis, 1-a.axis
    p, r = a.points(q), b.points(q)
    if p[-1, u] < p[0, u]:
        p = p[::-1]
    if r[-1, u] < r[0, u]:
        r = r[::-1]
    lo = max(p[0, u], r[0, u])
    hi = min(p[-1, u], r[-1, u])
    if hi-lo < 7 or np.any(np.diff(p[:, u]) <= 0) or np.any(np.diff(r[:, u]) <= 0):
        return None
    # Sample ends and interior together to distinguish a closing corner
    # from a pair of strokes written on top of one another.
    t = lo+(hi-lo)*_STATIONS
    return np.interp(t, r[:, u], r[:, v])-np.interp(t, p[:, u], p[:, v])


@lru_cache(10000)
def geometry(c):
    from handwriting.pen.pen_nib import sweeps
    p, _, _, _, axes = geom.describe(c)
    curved = sweeps(c)
    runs, pairs = [], []
    for axis in (0, 1):
        # Cuts at corners expose the individual legs of a folded stroke.
        flags = axes[:, :, axis].astype(np.int8)
        cuts = np.diff(flags, axis=1, prepend=0, append=0)
        group = []
        for (i, lo), (_, end) in zip(np.argwhere(cuts == 1), np.argwhere(cuts == -1)):
            if curved[i] or end-lo < 3 or abs(p[i, end-1, axis]-p[i, lo, axis]) < 10:
                continue
            run = Run(int(i), int(lo), int(end-1), axis)
            pts = run.points(p)
            group.append((float(pts[:, 1-axis].mean()), run))
        ordered = sorted(group)
        runs.extend(r for _, r in ordered)
        for idx, (pos, a) in enumerate(ordered):
            for other, b in ordered[idx+1:]:
                if other-pos > 40:
                    break
                if other-pos < 6 or a.stroke == b.stroke:
                    continue
                d = separation(a, b, p)
                if d is not None and d.min() >= 6:
                    pairs.append((a, b, float(d.mean())))
    return tuple(runs), tuple(pairs)


def collisions(c, q, guard):
    for a, b, span in geometry(c)[1]:
        d = separation(a, b, q)
        if d is None:
            continue
        gap = float(np.sort(d)[1])
        # Two or more samples too near, despite clear white space in
        # the content. A reversed ordering by a large distance suggests
        # unreliable correspondence. Never swap the two strokes blindly.
        if -2 < gap < min(.34*span, guard['width']):
            yield a, b, span, gap


def collapsed(c, path, guard):
    """Require clear loss of an open counter before touching a verified sample."""
    q, keep, _ = path
    omit = pm.omission(q, keep)
    width = guard['width']
    return [(a, b, span, gap) for a, b, span, gap in collisions(c, q, guard)
            if span >= 3*width and gap < min(.16*span, .5*width)
            and a.stroke not in omit and b.stroke not in omit]


def _improves(c, before, after, guard, clashes):
    """Do not trade a collapsed gap for a new one, or hide it by losing overlap."""
    if np.abs(after).max() > 43 or not np.isfinite(after).all():
        return False
    old = {(a, b):gap for a, b, _, gap in collisions(c, before, guard)}
    for a, b, _, gap in collisions(c, after, guard):
        if (a, b) not in old or gap < old[a, b]-.05:
            return False
    for a, b, span, gap in clashes:
        d = separation(a, b, after)
        if d is None or np.sort(d)[1] < min(.34*span, guard['width']):
            return False
    return True


def recover(c, path, parts, guard):
    """Anchor only the collapsed stems of a calibrated path to the component model.

    Keep the original pen, pressure, omissions, layout, and random stream.
    Ignore weak or contradictory evidence from the second network.
    """
    base, keep, width = path
    clashes = []
    for a, b, span, gap in collapsed(c, path, guard):
        ref = separation(a, b, parts)
        if ref is not None and np.median(ref) >= 3*guard['width']:
            clashes.append((a, b, span, gap))
    if not clashes:
        return path
    q = base.copy()
    for run in sorted({run for pair in clashes for run in pair[:2]}):
        if run.start != 0 or run.end != pm.K-1:
            continue
        # Project the stroke body onto its fitted direction. The independent
        # prediction pulls the axis away from a single extreme calibration.
        p = run.points(q)
        t = np.linspace(-1., 1., len(p))[:, None]
        line = p.mean(0)+t*(t.T @ p)/(t.T @ t)
        p[:] = .72*line+.28*run.points(parts)
    _solve(c, q, parts, guard, clashes, base)
    # Restoring an endpoint can itself introduce a kink at the join.
    # Recheck only the modified legs, leaving all other template ink intact.
    moved = np.any(q != base,axis=(1,2))
    _smooth_legs(c, q, guard, moved)
    if (_improves(c, base, q, guard, clashes)
            and pm.omission(q, keep) == pm.omission(base, keep)):
        return q, keep, width
    return path


def _join(q, source, runs, moved, previous):
    """Preserve contacts with moved stems, even at interior T junctions."""
    for run in runs:
        if run in moved:
            continue
        axis = run.axis
        old = run.points(source)
        new = run.points(q)
        endpoints = new[[0, -1]].copy()
        for side in (0, -1):
            best = 3.8
            for target in sorted(moved):
                if target.axis == axis or target.stroke == run.stroke:
                    continue
                distance = np.linalg.norm(target.points(source)-old[side], axis=1).min()
                line = target.points(q)
                if distance > best or abs(line[-1, 1-axis]-line[0, 1-axis]) < 1:
                    continue
                t = (new[side, 1-axis]-line[0, 1-axis])/(line[-1, 1-axis]-line[0, 1-axis])
                point = line[0]+np.clip(t, 0, 1)*(line[-1]-line[0])
                # Source proximity is insufficient. Preserve a pen lift if
                # there was no contact in the writer's own trajectory.
                contact = np.linalg.norm(target.points(previous)-run.points(previous)[side], axis=1).min()
                if contact > 4.8 and np.linalg.norm(point-new[side]) > 4.8:
                    continue
                if -.08 <= t <= 1.08 and np.linalg.norm(point-new[side]) <= 10:
                    endpoints[side] = point
                    best = distance
        if not np.array_equal(endpoints, new[[0, -1]]):
            new += np.linspace(*(endpoints-new[[0, -1]]), len(new))


def separate(c, q, parts, guard):
    """Solve simultaneous spacing constraints with a movement penalty."""
    clashes = list(collisions(c, q, guard))
    if not clashes:
        return
    trial = q.copy()
    active = _solve(c, trial, parts, guard, clashes, q)
    if active and _improves(c, q, trial, guard, active):
        q[:] = trial


def _solve(c, q, parts, guard, clashes, previous):
    runs, _ = geometry(c)
    source = geom.describe(c)[0]
    active = []
    for axis in (0, 1):
        equations, offsets, affected = [], [], set()
        for a, b, span, gap in clashes:
            if a.axis != axis:
                continue
            d = separation(a, b, q)
            independent = separation(a, b, parts)
            if d is None or independent is None:
                continue
            # The independent component network must agree that there
            # should be a gap. Do not turn a deliberate crossing into a lift.
            target = min(guard['spacing'][axis]*span, guard['width']*4, .84*independent.mean())
            deficit = target-np.sort(d)[1]
            if deficit <= 0 or target < 1.18*guard['width']:
                continue
            row = np.zeros(len(q))
            row[a.stroke], row[b.stroke] = -1, 1
            equations.append(row)
            offsets.append(min(deficit, 8.))
            affected.update((a, b))
            active.append((a, b, span, gap))
        if not equations:
            continue
        # Longer strokes are stronger anchors. Neighboring gaps sharing a
        # stroke are solved together rather than pushing it twice in order.
        weights = np.linalg.norm(np.diff(source, axis=1), axis=2).sum(1)
        cost = np.clip((weights/35)**3, .12, 6.)
        mat = np.stack(equations)
        shift = np.linalg.solve(mat.T @ mat+.065*np.diag(cost), mat.T @ offsets)
        q[:, :, 1-axis] += shift[:, None]
        _join(q, source, runs, affected, previous)
        _join(q, source, sorted(affected), [run for run in runs if run.axis != axis], previous)
    return active


@lru_cache(10000)
def diagonals(c):
    """Find shallow left-falling strokes, excluding hooks and sustained arcs."""
    candidates = []
    raw = pm.shape(c)
    for j in np.flatnonzero(pen_pressure.category(c) == 2):
        p = raw[j]
        k = int(p[:5, 0].argmax())  # rightmost point after the small entry
        d = p[-1]-p[k]
        span = np.linalg.norm(d)
        if k > 2 or span < 15 or d[1] < 6 or p[-1, 0]-p[0, 0] > -8:
            continue
        offset = (p[k:]-p[k]) @ np.array([-d[1], d[0]])/span
        if np.abs(offset).max() <= .06*span:
            candidates.append((int(j), k))
    return tuple(candidates)


def entry_motion(tile, guide):
    """Read a short rightward entry from an isolated upper endpoint."""
    trace = pen_trace.fit(tile)
    if trace is None:
        return None
    v = trace.numpy()
    xy = v[:, :2]
    ends = (v[:, 3] > 0) | (np.r_[v[1:, 3], 1] > 0)
    near = xy[ends & (np.linalg.norm(xy-guide[0], axis=1) < 11)]
    if not len(near):
        return None
    head = near[near[:, 1].argmin()]
    delta = xy-head
    region = ((np.linalg.norm(xy-guide[2], axis=1) < 12) &
              (delta[:, 1] > 1) & (delta[:, 1] < 11) & (delta[:, 0] > 3))
    if not region.any():
        return None
    edge = delta[region]
    dx, dy = edge[edge[:, 0].argmax()]
    if 4 < np.hypot(dx, dy) < 18:
        return (float(np.arctan2(dy, dx)), float(head[0]+dx), float(head[1]+dy))
    return None


def fit(pairs, labels, engine):
    """Learn shared priors, giving each training character at most one vote.

    Use only gaps supported by ink on both guides. Outlier shortcuts do
    not set a lower bound for spacing. A rightward start is estimated
    separately from the direction of the left-falling stroke itself.
    """
    labels = sorted(set(labels) & pm.medians().keys() & pairs.keys())
    paths = pm.predict(*engine, labels, return_paths=True, unmodified=True)
    widths, ratios, entries = [], [[], []], []
    from handwriting.training.train_pen import balance, ruled
    for c, (q, _, _) in zip(labels, paths):
        samples = [balance(t) for t in pairs[c] if not ruled(t)]
        if not samples:
            continue
        pressure = pen_pressure.measure(samples[0], q)
        supported = np.isfinite(pressure)
        if supported.any():
            widths.append(float(np.median(pressure[supported]))*2)
        per_axis = [[], []]
        for a, b, span in geometry(c)[1]:
            if not (supported[a.stroke, a.start:a.end+1].any() and
                    supported[b.stroke, b.start:b.end+1].any()):
                continue
            d = separation(a, b, q)
            if d is not None and d.min() > 1:
                per_axis[a.axis].append(float(d.mean()/span))
        for values, pool in zip(per_axis, ratios):
            if values:
                pool.append(float(np.median(values)))
        motions = []
        for j, k in diagonals(c):
            guide = pm.shape(c)[j]+47.5
            if k == 0 or guide[0, 1] > 32:
                continue
            for tile in samples[:6]:
                motion = entry_motion(tile, guide)
                if motion is not None:
                    motions.append([motion[0], *(motion[1:]-guide[k])])
        if motions:
            entries.append(np.median(motions, axis=0))
    # Use a conservative fraction of the lower quartile. The upper limit
    # leaves room for writers who compress a component substantially.
    spacing = [float(np.clip(.72*np.percentile(v, 25), .40, .65)) if len(v) >= 12 else .48
               for v in ratios]
    width = float(np.clip(np.median(widths), 2.2, 3.6)) if widths else 3.
    entry = np.median(entries, axis=0).tolist() if len(entries) >= 5 else None
    return dict(version=1, width=width, spacing=spacing, entry=entry,
                support=[len(widths), len(ratios[0]), len(ratios[1]), len(entries)])


@lru_cache(10000)
def straight_legs(c):
    """Require a straight leg in the raw path, before any line projection.

    A series of close bends can also look like one run in the axis mask.
    Exclude those, and keep the original knots at the two corners.
    """
    legs = []
    for run in geometry(c)[0]:
        if not 5 <= run.end-run.start < pm.K-1:
            continue
        p = run.points(pm.shape(c))
        dx, dy = p[-1]-p[0]
        dist = np.hypot(dx, dy)
        if dist < 16 or np.max(np.abs((p-p[0]) @ [-dy, dx])) > .036*dist**2:
            continue
        if np.min(np.diff(p,axis=0) @ [dx, dy]) > 0:
            legs.append(run)
    return tuple(legs)


@lru_cache(10000)
def isolated(c):
    """Small independent marks with clear space on every side in the source."""
    src, _, _, _, axes = geom.describe(c)
    out = []
    if len(src) > 1:
        for j in np.flatnonzero(pen_pressure.category(c) == 5):
            # The pressure class also contains short bars inside enclosures.
            # Moving them as dots breaks their alignment to the two stems.
            if axes[j,:,0].all():
                continue
            others = src[np.arange(len(src)) != j].reshape(-1, 2)
            gap = np.linalg.norm(src[j,:,None]-others, axis=-1).min()
            if gap >= 5.5:
                out.append((int(j), float(gap)))
    return tuple(out)


def detach(c, q, r, guard, keep=None, records=()):
    """Move a swallowed dot into free space while retaining its direction.

    Search all nearby directions simultaneously against the rendered ink
    of *all* other strokes. Pushing away from just one neighbour can send
    a dot across a second stroke. Never shorten below the public length.
    """
    from handwriting.pen.pen_nib import outline
    width = guard['width']
    visible = np.ones(len(q),bool) if keep is None else keep
    for j, span in isolated(c):
        if not visible[j]:
            continue
        mask = visible & (np.arange(len(q)) != j)
        other = q[mask].reshape(-1, 2)
        if records:
            other = np.vstack([other]+[rec.numpy()[:,:2]-47.5 for rec in records])
        if not len(other) or np.linalg.norm(q[j,:,None]-other, axis=-1).min() > width*1.25:
            continue
        ink = outline(q[mask],r[mask]) if mask.any() else np.zeros((96,96),np.uint8)
        for rec in records:
            np.maximum(ink,pen_trace.render(rec),out=ink)
        distances = cv2.distanceTransform(np.uint8(ink<90),cv2.DIST_L2,5)
        def clearance(paths):
            grid = np.float32(paths+47.5)
            d = cv2.remap(distances,grid,None,cv2.INTER_LINEAR)
            return np.min(d-r[j],axis=1)
        # Ignore a grazing, subpixel contact. It may be antialiasing or a
        # light pen connection rather than a mark buried in another stroke.
        if clearance(q[j:j+1])[0] > -max(1/3, np.median(r[j])/3):
            continue
        src = geom.describe(c)[0][j]
        length = np.linalg.norm(q[j,-1]-q[j,0])
        scale = np.clip(np.linalg.norm(src[-1]-src[0])/max(length,1.),.70,1.)
        center = q[j].mean(0)
        shapes = np.stack([q[j], center+(q[j]-center)*scale])
        trial = (shapes[:,None]+_SHIFTS[None,:,None]).reshape(-1,pm.K,2)
        # Penalize moving far away from the expected slot and shortening
        # the stroke. Avoid rewarding extra space beyond the writer's norm.
        target = min(.82*width, span*.42)
        gap = clearance(trial)
        move = np.square(trial-q[j]).sum(2).mean(1)
        # A mark already lost in a neighbouring stroke is a poor anchor.
        # Give the original slot equal weight during recovery.
        loss = move + np.square(trial.mean(1)-src.mean(0)).sum(1)
        loss[len(_SHIFTS):] += ((1-scale)*length)**2*.28
        loss += 8*np.maximum(0,target-gap)**2
        i = np.argmin(loss)
        if gap[i] >= 1 and np.abs(trial[i]).max() <= 43:
            q[j] = trial[i]


def reversal(body):
    """Return normalized progress, normal, deflection, excess turn in radians."""
    chord = body[-1]-body[0]
    size = np.linalg.norm(chord)
    if size < 13:
        return None
    direction = chord/size
    normal = np.array([-direction[1], direction[0]])
    delta = body-body[0]
    t = (delta @ direction)/size
    if np.any(np.diff(t) < .018):
        return None
    v = np.diff(body, axis=0)
    tilt = np.arctan2(v @ normal, v @ direction)
    # Total turn in excess of the net turn isolates reversals.
    excess = np.abs(np.diff(tilt)).sum()-abs(tilt[-1]-tilt[0])
    return t, normal, delta @ normal, excess


def _smooth_legs(c, q, guard, keep):
    trial = None
    for run in straight_legs(c):
        if keep is not None and not keep[run.stroke]:
            continue
        p = run.points(q)
        values = reversal(p)
        if values is None:
            continue
        _, normal, bend, excess = values
        if excess < np.deg2rad(30) or not .75 <= np.abs(bend).max() <= guard['width']:
            continue
        if trial is None:
            trial = q.copy()
        run.points(trial)[1:-1] -= .8*bend[1:-1,None]*normal
    if trial is not None and _improves(c, q, trial, guard, ()):
        q[:] = trial


def smooth(c, q, guard, keep=None):
    """Reduce repeated reversals in fold legs and near-straight diagonals."""
    _smooth_legs(c, q, guard, keep)
    for j, k in diagonals(c):
        if keep is not None and not keep[j]:
            continue
        body = q[j, k:]
        chord = body[-1]-body[0]
        size = np.linalg.norm(chord)
        if size < 13 or chord[0] > -6 or chord[1] < 4:
            continue
        values = reversal(body)
        if values is None:
            continue
        t, normal, bend, excess = values
        if excess < np.deg2rad(30) or np.abs(bend).max() < .75:
            continue
        basis = 4*t*(1-t)
        amplitude = np.clip(bend @ basis/(basis @ basis), -.055*size, .04*size)
        curve = body[0]+t[:, None]*chord+(basis*amplitude)[:, None]*normal
        shift = np.linalg.norm(curve-body, axis=1).max()
        if not .55 <= shift <= 2.5:
            continue
        body[1:-1] = curve[1:-1]
        entry = guard['entry']
        guide = pm.shape(c)[j]
        if k and entry and guide[0, 1] < -16:
            a = entry[0]
            length = np.linalg.norm(body[0]-q[j, 0])
            start = body[0]-length*np.array([np.cos(a), np.sin(a)])
            if np.linalg.norm(start-q[j, 0]) <= length and 3 <= length <= 11:
                q[j, :k] = np.linspace(start, body[0], k+1)[:-1]
                shift = guide[k]+entry[1:]-body[0]
                shift *= min(.8, 5/max(1., np.linalg.norm(shift)))
                q[j, :k] += shift
                body += (1-t[:, None])*shift
