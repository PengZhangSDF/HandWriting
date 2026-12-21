# SPDX-License-Identifier: AGPL-3.0-only
"""Per-writer calibration and guarded upgrades. Only pen trajectories and
rendering coefficients are persisted. No reference images are needed at use."""
import random
import numpy as np
import torch

from handwriting.pen import pen_model as pm

# Residuals relative to the network's own prediction. Slant is dx / dy.
DEFAULT = (1., 0., 1., .78, 0.)
NAMES = ('width_scale', 'slant', 'aspect_scale', 'exit_pressure', 'exit_extension')


def transform(path, params):
    p, keep, width = path
    scale, shear, aspect, taper, extension = params
    if shear or aspect != 1. or extension:
        p = p.copy()
        p[..., 0] = aspect*p[..., 0] + shear*p[..., 1]
        # Extend/retract the last two segments along the local tangent.
        edge = p[:, -1]-p[:, -3]
        tail = edge / np.maximum(3., np.linalg.norm(edge, axis=1, keepdims=True))
        p[:, -2] += .35*extension*tail
        p[:, -1] += extension*tail
        np.clip(p, -42, 42, out=p)
    return (p, keep, width), (scale, taper)


def render(item, rng=None):
    path, (scale, taper) = item
    return pm.draw(*path, rng=rng, scale=scale, exit_pressure=taper)


def pack(item):
    (p, keep, width), pressure = item
    # clone to avoid serializing the entire padded minibatch
    return (torch.from_numpy(np.column_stack((p.reshape(len(p), -1), keep, width))), pressure)


def unpack(entry):
    data, pressure = entry
    v = data.cpu().numpy()
    return (v[:, :-2].reshape(-1, pm.K, 2), v[:, -2], v[:, -1]), pressure


def resolve(policy, c, base):
    entry = policy['selected'].get(c)
    if entry is not None:
        return unpack(entry)
    if policy.get('travel') is not None and c not in policy.get('protected',''):
        from handwriting.pen.pen_transfer import travel
        return travel(base,policy['travel'])
    return transform(base, policy['default'])


def apply(policy, chars, paths, rng, return_paths, generated=None, adjusted=None):
    out = []
    for i,(c, base) in enumerate(zip(chars, paths)):
        if generated and i in generated:
            from handwriting.pen import pen_nib
            item,style = generated[i]
            if return_paths:
                # Canonical strokes before optional local trace substitution.
                p,r = pen_nib.shape(c,item,style)
                out.append((p,np.ones(len(p),np.float32),r.mean(1)))
            else:
                if rng is not None:
                    before = rng.bit_generator.state
                out.append(pen_nib.render(c,item,style,rng))
                if rng is not None:
                    rng.bit_generator.state = before
                    count = policy.get('consumes',{}).get(c,len(base[0])-len(pm.omission(*base[:2])))
                    for _ in range(count):
                        rng.normal(size=(3,2))
                        rng.uniform(.92,1.06)
            continue
        record = policy.get('traces',{}).get(c)
        item = (adjusted or {}).get(i)
        if item is None and (record is None or return_paths):
            item = resolve(policy, c, base)
        if return_paths:
            out.append(item[0])
            continue
        # A newly omitted dot must not change the random strokes of later glyphs.
        count = policy.get('consumes',{}).get(c)
        if count is None:
            count = len(base[0])-len(pm.omission(*base[:2]))
        sync = rng is not None and (record is not None or
                                    count != len(item[0][0])-len(pm.omission(*item[0][:2])))
        if sync:
            before = rng.bit_generator.state
        if record is not None:
            from handwriting.pen.pen_trace import render as draw_trace
            out.append(draw_trace(record,rng))
        else:
            image = render(item,rng)
            # The perturbed trajectory can approach a tile edge on rare seeds.
            if policy.get('travel') and max(image[0].max(),image[-1].max(),image[:,0].max(),image[:,-1].max())>=90:
                image = render(item)
            out.append(image)
        if sync:
            rng.bit_generator.state = before
            for _ in range(count):
                rng.normal(size=(3, 2))
                rng.uniform(.92, 1.06)
    return out


def pooled(images, q):
    a = np.asarray(images, dtype=np.float32).reshape(-1, 96//q, q, 96//q, q)
    return a.mean((2, 4)).reshape(len(a), -1)/255.


def scores(images, refs):
    columns = []
    for q in (4, 8):
        x, y = pooled(images, q), pooled(refs, q)
        columns.append((2*(x*y).sum(1)+.001)/((x*x+y*y).sum(1)+.001))
    return np.column_stack(columns)


def evaluate(paths, refs, params):
    return scores([render(transform(p, params)) for p in paths], refs)


def estimate(paths, refs):
    """Bounded coordinate search using the actual output renderer, not its
    differentiable surrogate. Use a disjoint confirmation set for transfer."""
    if len(paths) < 32:
        return DEFAULT, {'samples': len(paths), 'confirmed': False}
    ids = np.random.default_rng(763).permutation(len(paths))
    k = min(96, len(ids)*2//3)
    fit, test = ids[:k], ids[k:k+96]
    xs = [paths[i] for i in fit]
    ys = np.asarray(refs)[fit]
    def objective(params):
        return float(evaluate(xs, ys, params).mean())
    current = DEFAULT
    best = objective(current)
    for factor in (1., .5):
        for j, step in enumerate((.10, .032, .04, .16, 1.25)):
            origin = current
            for sign in (-1, 1):
                trial = list(origin)
                trial[j] += sign*step*factor
                score = objective(trial)
                if score > best + .00004:
                    best, current = score, tuple(trial)
    xs = [paths[i] for i in test]
    ys = np.asarray(refs)[test]
    diff = evaluate(xs, ys, current)-evaluate(xs, ys, DEFAULT)
    ok = bool(np.all(diff.mean(0) >= 0) and diff.mean() > .0001)
    meta = dict(samples=len(ids), fit=len(fit), check=len(test),
                estimated=dict(zip(NAMES, current)), confirmed=ok,
                check_delta=diff.mean(0).tolist())
    return current if ok else DEFAULT, meta


def summary(refs):
    from handwriting.pen.pen_metrics import traits
    import cv2
    features, widths = [], []
    for ref in refs:
        mask = (ref > 90).astype('uint8')
        if not mask.any():
            continue
        features.append(traits(ref))
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), 'uint8')))
        widths.append(float(2*np.median(dist[ridge])))
    if not features:
        return {}
    return dict(width_px=float(np.median(widths)),
                aspect=float(np.median([v['aspect'] for v in features])),
                tilt_deg=float(np.median([v['vertical_tilt'] for v in features])))


def variations(item):
    return [render(item)] + [render(item, np.random.default_rng(s)) for s in (23, 123, 7301)]


def choose(incumbent, candidates, ref):
    """Require gains at both resolutions, fixed and with three perturbations."""
    baseline = scores(variations(incumbent), [ref])
    best, winner = baseline, incumbent
    for item in candidates:
        images = variations(item)
        if any((a>90).sum() < 12 or max(a[0].max(), a[-1].max(), a[:,0].max(), a[:,-1].max()) >= 90
               for a in images):
            continue
        measured = scores(images, [ref])
        if (np.all(measured >= baseline) and measured[0, 1] > baseline[0, 1]+.0001
                and measured.mean() > best.mean()+.0001):
            best, winner = measured, item
    return winner, baseline, best


def geometry_adjustment(image, ref):
    """Estimate residual shear and aspect from second central ink moments."""
    import cv2
    def measure(a):
        m = cv2.moments(a)
        yy = max(m['mu02'], m['m00']*25, 1)
        return m['mu11']/yy, np.sqrt(max(m['mu20']/yy, .05))
    a, b = measure(image)
    c, d = measure(ref)
    return float(np.clip(.4*(c-a), -.045, .045)), float(np.clip(.4*(d/b-1), -.04, .04))


def check_sequences(labels, base, old, policy, refs):
    """Use continuous RNG streams too, including the editor's 32-glyph batches."""
    from handwriting.capture import sheets
    rejected = set()
    by_label = dict(zip(labels, base))
    references = dict(zip(labels, refs))
    pages = ''.join(sheets.PAGES)
    ordered = [c for c in pages if c in by_label]+sorted(set(labels)-set(pages))
    for seed, batch in ((123, False), (2026, False), (23, True), (123, True)):
        def generate(config):
            rng = random.Random(seed)
            size = 32 if batch else len(ordered)
            out = []
            for start in range(0, len(ordered), size):
                group = ordered[start:start+size]
                noise = np.random.default_rng(rng.getrandbits(64) if batch else seed)
                out.extend(apply(config, group, [by_label[c] for c in group], noise, False))
            return scores(out, [references[c] for c in ordered])
        diff = generate(policy)-generate(old)
        rejected.update(c for c, row in zip(ordered, diff) if np.any(row < 0))
    for c in rejected:
        if c in old['selected']:
            policy['selected'][c] = old['selected'][c]
        elif policy['default'] == old['default']:
            policy['selected'].pop(c, None)
        else:
            policy['selected'][c] = pack(resolve(old, c, by_label[c]))
    return rejected


def calibrate(engine, pairs, new, hold=(), incumbent=None):
    """Fit styles on training labels only. In upgrades the existing network
    continues to generate all glyphs without a verified replacement."""
    from handwriting.training.train_pen import balance, ruled
    labels = sorted((set(new)-set(hold)) & pm.medians().keys())
    if not labels:
        labels = sorted(c for c in pairs if c in pm.medians() and c not in hold
                        and len(pairs[c]) and not ruled(pairs[c][0]))
    if incumbent is not None and hold:
        raise ValueError('留出评估禁止载入正式模型')
    if not labels:
        return None, {'tested': 0, 'accepted': 0}
    refs = [pairs[c][0] for c in labels]
    balanced = [balance(a) for a in refs]
    trained = pm.predict(*engine, labels, return_paths=True, unmodified=True)
    raw = pm.predict(engine[0], None, labels, return_paths=True, unmodified=True)
    local, calibrated = estimate(trained, balanced)
    transfer, general = estimate(raw, balanced)
    print('逐笔校准参数', dict(zip(NAMES, local)), flush=True)
    print('未校准笔画参数', dict(zip(NAMES, transfer)), flush=True)
    if incumbent is not None:
        base = pm.predict(*incumbent, labels, return_paths=True, unmodified=True)
        previous = getattr(incumbent[0], 'adaptive', {'selected': {}, 'default': DEFAULT})
        policy = dict(default=previous['default'], selected=dict(previous['selected']))
    else:
        base = trained
        previous = {'selected': {}, 'default': DEFAULT}
        policy = dict(default=transfer, selected={})
    accepted, metrics = [], []
    for c, prior, fresh, ref in zip(labels, base, trained, refs):
        old = resolve(previous, c, prior)
        candidates = [transform(fresh, param) for param in dict.fromkeys((local, transfer, DEFAULT))]
        # Adapt pen width to intra-writer variation without using raw intensity
        # as pressure. Faint scans are balanced for fitting, not for scoring.
        target = balance(ref)
        image = render(candidates[0])
        shear, aspect = geometry_adjustment(image, target)
        ratio = float(np.clip(target.sum()/max(1., image.sum()), .78, 1.22))
        for scale in (ratio, .5*(1+ratio)):
            params = (float(np.clip(local[0]*scale, .76, 1.24)), *local[1:])
            candidates.append(transform(fresh, params))
        candidates.append(transform(fresh, (local[0], local[1]+shear, local[2]+aspect, *local[3:])))
        if incumbent is not None:
            candidates.append(transform(old[0], local))
        winner, before, after = choose(old, candidates, ref)
        if winner is not old:
            accepted.append(c)
            policy['selected'][c] = pack(winner)
        elif incumbent is None and transfer != DEFAULT:
            policy['selected'][c] = pack(old)
        metrics.append([before, after])
    rejected = check_sequences(labels, base, previous, policy, refs)
    accepted = sorted(set(accepted)-rejected)
    for c, row in zip(labels, metrics):
        if c in rejected:
            row[1] = row[0]
    mean = np.mean(metrics, axis=0)
    info = dict(tested=len(labels), accepted=len(accepted), measured=summary(balanced),
                calibrated=calibrated, transfer=general, preserve_unverified=incumbent is not None,
                sequence_fallbacks=len(rejected),
                fixed_dice8=mean[:, 0, 1].tolist(), fixed_dice4=mean[:, 0, 0].tolist(),
                varied_dice8=mean[:, 1:, 1].mean(1).tolist(),
                balanced=sum(a is not b for a,b in zip(refs, balanced)))
    print('逐字复核', len(accepted), '/', len(labels), '固定轮廓', info['fixed_dice8'], flush=True)
    return policy, info
