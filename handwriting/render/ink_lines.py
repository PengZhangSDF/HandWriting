# SPDX-License-Identifier: AGPL-3.0-only
"""Writer-specific horizontal Han layout from reviewed, continuous pen recordings."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import random
from statistics import median

import numpy as np

from handwriting import profiles


# Match the native 70 px character extent and the studio's 1.21 print scale.
EM = 70 * 1.21
_active = ContextVar("author_lines", default=None)


@dataclass(frozen=True)
class Observation:
    text: str
    sizes: tuple
    offsets: tuple
    gaps: tuple
    joins: tuple


def measure(text, glyphs, joins):
    """Retain common coordinates before normalizing any individual glyph."""
    if len(text) < 2 or len(text) != len(glyphs) or len(joins) != len(text)-1:
        raise ValueError("整句字数与分界不一致")
    points = [np.vstack(g)[:, :2] for g in glyphs]
    lo = np.stack([p.min(0) for p in points])
    hi = np.stack([p.max(0) for p in points])
    sizes = (hi-lo).max(1)
    if not np.isfinite([lo, hi]).all() or sizes.min() <= 0:
        raise ValueError("整句包含无效字幅")
    em = np.median(sizes)
    centers = (hi[:, 1]+lo[:, 1])/2
    return Observation(text, tuple(sizes/em), tuple((centers-np.median(centers))/em),
                       tuple((lo[1:, 0]-hi[:-1, 0])/em), tuple(joins))


@lru_cache(maxsize=120)
def _reviewed(root, profile_id, name, text, annotation, source_hash, manifest_hash):
    # Both hashes are cache keys. The adapter independently checks provenance,
    # the recording hash, original point indices, timing and pressure.
    from inkmotion.point_alignment import adapt_reviewed_sidecar
    record = json.loads(annotation)
    if record.get("text") != text or record["source"]["sha256"] != source_hash:
        raise ValueError("录入内容已变更")
    glyphs, joins = adapt_reviewed_sidecar(record, name, root=root, profile_id=profile_id)
    return measure(text, glyphs, joins)


def observations(profile, check=lambda: None):
    from pencil.collection import LINES
    from pencil.sentence_alignment import annotation_directory, sentence_directory

    folder = sentence_directory(profile.root)
    labels = annotation_directory(profile.root)
    rows, skipped = [], []
    manifest = None
    for i, (_, text) in enumerate(LINES, 1):
        check()
        stem = f"line-{i:04d}"
        path = labels/(stem+".align.json")
        if not path.is_file():
            continue
        try:
            annotation = path.read_bytes()
            record = json.loads(annotation)
            if not isinstance(record, dict):
                raise ValueError("分界格式错误")
            if record.get("status") == "draft":
                continue
            if manifest is None:
                manifest = sha256((folder/"manifest.json").read_bytes()).digest()
            name = stem+".json"
            digest = sha256((folder/name).read_bytes()).hexdigest()
            rows.append(_reviewed(profile.root, profile.id, name, text, annotation, digest, manifest))
        except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
            skipped.append(f"第 {i} 句 · {exc}")
    return rows, skipped


def _shrink(samples, prior, strength):
    # A single rare character/pair should not set the entire prediction.
    if not samples:
        return prior
    return prior + len(samples)/(len(samples)+strength)*(median(samples)-prior)


@dataclass(frozen=True)
class Placement:
    extent: float
    center: float
    gap: float | None


class LineModel:
    def __init__(self, profile, rows):
        if not rows:
            raise ValueError("请先复核整句")
        self.owner = (profile.id, profile.root)
        self.rows = tuple(rows)
        self.sizes = defaultdict(list)
        self.offsets = defaultdict(list)
        self.pairs = defaultdict(list)
        self.before = defaultdict(list)
        self.after = defaultdict(list)
        self.contacts = defaultdict(list)
        gaps = []
        for row in self.rows:
            for i, c in enumerate(row.text):
                self.sizes[c].append(row.sizes[i])
                self.offsets[c].append(row.offsets[i])
            for i, gap in enumerate(row.gaps):
                pair = row.text[i:i+2]
                self.contacts[pair].append(row.joins[i])
                if row.joins[i]:
                    continue
                gaps.append(gap)
                self.pairs[pair].append(gap)
                self.after[pair[0]].append(gap)
                self.before[pair[1]].append(gap)
        self.gap = median(gaps) if gaps else 7.5/EM
        self.boundaries = sum(map(len, self.contacts.values()))
        self.joins = sum(map(sum, self.contacts.values()))

    def gap_for(self, pair):
        left = _shrink(self.after.get(pair[0]), self.gap, 3)
        right = _shrink(self.before.get(pair[1]), self.gap, 3)
        return _shrink(self.pairs.get(pair), (left+right)/2, 2)

    def plan(self, text, rng, jitter, extents, extended=()):
        """Sample consecutive residuals together so size, gap and height co-vary."""
        # Clone the stream to preserve unrelated Latin, punctuation and page jitter.
        from handwriting.render import neural
        sample = random.Random(0)
        sample.setstate(rng.getstate())
        result = {}
        remaining = 0
        for i, c in enumerate(text):
            following = i+1 < len(text) and (neural.han(text[i+1]) or text[i+1] in extended)
            if not (neural.han(c) or c in extended) or not (following or i-1 in result):
                remaining = 0
                continue
            if not remaining:
                row = sample.choice(self.rows)
                remaining = len(row.text)
            j = len(row.text)-remaining
            remaining -= 1
            ref = row.text[j]
            base = _shrink(self.sizes.get(c), extents.get(c, 1.), 1)
            residual = row.sizes[j]-median(self.sizes[ref])
            size = base + .65*jitter*residual
            center = _shrink(self.offsets.get(c), 0., 2)
            center += .75*(row.offsets[j]-_shrink(self.offsets[ref], 0., 2))
            gap = None
            if following:
                gap = self.gap_for(text[i:i+2])
                if j < len(row.gaps) and not row.joins[j]:
                    gap += .75*jitter*(row.gaps[j]-self.gap_for(row.text[j:j+2]))
                # Overlapping boxes alone are not a continuous pen stroke.
                gap = max(2., min(.55*EM, EM*gap))
            result[i] = Placement(max(.30, min(1.48, size)),
                                  EM*max(-.25, min(.25, jitter*center)), gap)
        return result


def fit(profile=None, check=lambda: None):
    profile = profile or profiles.current
    rows, skipped = observations(profile, check)
    return (LineModel(profile, rows) if rows else None), skipped


@contextmanager
def use(model):
    """Scope layout to one render job, including the signed host's pagination."""
    token = _active.set(model)
    try:
        yield
    finally:
        _active.reset(token)


def placements(text, rng, jitter, style):
    model = _active.get()
    if model is None:
        return {}
    if model.owner != (profiles.current.id, profiles.current.root):
        raise ValueError("行笔迹与当前档案不一致，请重新生成")
    return model.plan(text, rng, jitter, (style or {}).get("native_extent", {}),
                      (style or {}).get("extended", ()))


def handwriting(text, seed=42, **options):
    """Return a PIL ink mask with the current profile's layout, if available."""
    from handwriting.assistant import ink_tools
    model, _ = fit()
    with use(model):
        return ink_tools.handwriting(text, seed, **options)
