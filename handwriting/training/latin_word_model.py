# SPDX-License-Identifier: AGPL-3.0-only
"""Word-level English handwriting adaptation.

The character adapter in :mod:`latin_model` intentionally learns isolated
cells.  This module keeps the continuous-writing evidence separately.  It
learns conservative layout statistics for unseen words and retains reviewed
word crops as exact candidates for the words that were actually recorded.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image
import torch

from handwriting.capture import code_sheet
from handwriting import profiles

FORMAT = "handwritten-word-v1"
WORDS = tuple(code_sheet.WORDS)


@profiles.bind
def _profile(profile):
    global CHECKPOINT, META
    CHECKPOINT = profile.models / "latin-words.pt"
    META = CHECKPOINT.with_suffix(".json")


def _files():
    root = profiles.current.practice / "code"
    return {int(p.stem[5:]): p for p in root.rglob("word-*.png")
            if p.stem[5:].isdigit() and int(p.stem[5:]) < len(WORDS)}


def _crop(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L"))
    # Imported word cells are black outside the writing and bright inside it.
    mask = np.uint8(a > 40)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    valid = np.zeros(n, bool)
    valid[1:] = stats[1:, 4] >= 3
    mask = np.where(valid[labels], a, 0).astype("uint8")
    box = cv2.boundingRect(np.uint8(mask > 40))
    if not box[2] or not box[3]:
        raise ValueError(f"空白连续书写样本 {path}")
    x, y, w, h = box
    return mask[y:y + h, x:x + w]


def collect():
    files = _files()
    samples = []
    for index, path in sorted(files.items()):
        samples.append((WORDS[index], _crop(path), path))
    return samples


def _projection_gaps(a):
    active = (a > 40).any(0)
    runs = []
    start = None
    for i, on in enumerate(np.r_[active, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append((start, i))
            start = None
    return runs


def fit():
    samples = collect()
    if not samples:
        raise ValueError("当前档案没有连续英文词样本")
    heights = []
    widths = []
    gap_ratios = []
    connected = []
    drift_values = []
    for word, a, _ in samples:
        heights.append(a.shape[0])
        widths.append(a.shape[1] / max(1, len(word.replace(" ", ""))))
        runs = _projection_gaps(a)
        gaps = [b[0] - c[1] for c, b in zip(runs, runs[1:])]
        if gaps:
            gap_ratios.extend(np.asarray(gaps) / max(1, np.median([b - a for a, b in runs])))
        if len(runs) >= 3:
            lengths = np.asarray([b - a for a, b in runs], dtype=float)
            x = np.linspace(-1., 1., len(lengths))
            slope = np.polyfit(x, lengths / max(1., np.median(lengths)), 1)[0]
            drift_values.append(float(np.clip(slope, -.18, .18)))
        connected.append(len(runs) / max(1, len(word.replace(" ", ""))))
    # These are deliberately bounded.  A small word sample must not distort
    # isolated-letter generation or make unrelated words unreadable.
    stats = {
        "height": float(np.median(heights)),
        "char_width": float(np.median(widths)),
        "gap_ratio": float(np.clip(np.median(gap_ratios) if gap_ratios else .18, .04, .65)),
        "components_per_char": float(np.median(connected)),
        "spacing_scale": float(np.clip(.84 + .24 * (np.median(gap_ratios) if gap_ratios else .18), .82, 1.0)),
        "bridge_alpha": float(np.clip(1.12 - .42 * np.median(connected), .35, .85)),
        "size_drift": float(np.median(drift_values) if drift_values else 0.),
        # Until boundary-level stroke annotations are available, do not draw
        # synthetic connectors for unseen words.  It is safer to preserve a
        # genuine gap than to invent a repeated diagonal stroke.
        "bridge_mode": "observed-only",
    }
    labels = [word for word, _, _ in samples]
    digest = sha256("\n".join(labels).encode() + b"\n" +
                   b"".join(a.tobytes() for _, a, _ in samples)).hexdigest()
    state = {
        "format": FORMAT,
        "labels": labels,
        # Tensors keep the checkpoint compatible with torch.load's safe
        # weights-only mode used by the rest of the project.
        "samples": [torch.from_numpy(a) for _, a, _ in samples],
        "stats": stats,
        "sha256": digest,
    }
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(CHECKPOINT)
    META.write_text(json.dumps({"format": FORMAT, "samples": len(samples),
                                "words": labels, "stats": stats,
                                "sha256": digest}, ensure_ascii=False, indent=2), "utf8")
    return state


def load():
    if not CHECKPOINT.is_file():
        return None
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError("英文词级模型版本不兼容")
    return state


def style():
    state = load()
    if not state:
        return None
    return {"latin_words": dict(state["stats"])}


def known(word):
    state = load()
    return bool(state and word in state["labels"])


def render(word, seed=0, height=76):
    """Return a reviewed word crop, scaled to the editor's Latin em height."""
    state = load()
    if not state or word not in state["labels"]:
        return None
    a = np.asarray(state["samples"][state["labels"].index(word)], dtype=np.uint8)
    scale = height / max(1, a.shape[0])
    width = max(1, round(a.shape[1] * scale))
    out = cv2.resize(a, (width, max(1, round(a.shape[0] * scale))),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    # Match hand_layout's small natural size variation without changing the
    # reviewed topology or adding synthetic pen strokes.
    rng = random.Random(seed)
    factor = rng.uniform(.97, 1.03)
    out = cv2.resize(out, (max(1, round(out.shape[1] * factor)), out.shape[0]),
                     interpolation=cv2.INTER_AREA)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()
    if args.profile:
        data = profiles.registry.read()
        key = next(k for k, v in data["names"].items() if v == args.profile)
        profiles.activate(profiles.registry.get(key))
    result = fit()
    print(json.dumps({"profile": profiles.current.name, "samples": len(result["labels"]),
                      "stats": result["stats"]}, ensure_ascii=False))
