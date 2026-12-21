# SPDX-License-Identifier: AGPL-3.0-only
"""One fixed character list per dataset. Committed JSON is authoritative for resume."""
from hashlib import sha256
import json
import math
from pathlib import Path
import threading
import os
if __package__:
    from .latin_plan import PLANS
else:
    from latin_plan import PLANS

PLAN = json.loads(Path(__file__).with_name("plan.json").read_text(encoding="utf8"))
ITEMS = [(split, c) for split, chars in PLAN.items() for c in chars]
# Keep studio data separate from historical experiments and their held-out prompts.
STUDIO = {"han": [("train", c) for c in PLAN["train"]], "symbols": PLANS["glyphs"]}
SENTENCES = json.loads(Path(__file__).with_name("sentences.json").read_text(encoding="utf8"))
LINES = [("sentence", text) for text in SENTENCES]
SENTENCE_BATCH2 = json.loads(Path(__file__).with_name("sentence_batch2.json").read_text(encoding="utf8"))
TARGETED_LINES = [("sentence", text) for text in SENTENCE_BATCH2]
SENTENCE_BATCH3 = json.loads(Path(__file__).with_name("sentence_batch3.json").read_text(encoding="utf8"))
BATCH3_LINES = [("batch3", text) for text in SENTENCE_BATCH3]
BLIND = [("blind", text) for text in json.loads(Path(__file__).with_name("blind.json").read_text("utf8"))]
assert all(len(text)>10 and text not in SENTENCES for _,text in BLIND)
assert len(SENTENCE_BATCH2) == len(set(SENTENCE_BATCH2)) == 20
assert all(11 <= len(text) <= 15 and text not in SENTENCES for text in SENTENCE_BATCH2)
assert len(SENTENCE_BATCH3) == len(set(SENTENCE_BATCH3)) == 60
assert all(16 <= len(text) <= 25 for text in SENTENCE_BATCH3)
assert len(ITEMS) == len({c for _, c in ITEMS}) == 400
LOCK = threading.Lock()


def destination(folder, index, *, sentences=False):
    if sentences in STUDIO:
        return folder / "studio" / sentences / f"{index+1:04d}.json"
    if sentences in PLANS:
        split, _ = PLANS[sentences][index]
        return folder / "latin-v1" / split / f"{index+1:04d}.json"
    if sentences == "blind":
        return folder / "blind" / f"line-{index+1:04d}.json"
    if sentences == "batch3":
        return folder / "sentences_batch3" / f"line-{index+1:04d}.json"
    if sentences == "targeted":
        return folder / "sentences" / f"line-{len(SENTENCES)+index+1:04d}.json"
    if sentences:
        return folder / "sentences" / f"line-{index+1:04d}.json"
    split, char = ITEMS[index]
    return folder / "guided" / split / f"{index + 1:04d}-{ord(char):04x}.json"


def prompts(sentences):
    return STUDIO.get(sentences) or PLANS.get(sentences) or (BLIND if sentences=="blind" else BATCH3_LINES if sentences=="batch3" else
             TARGETED_LINES if sentences=="targeted" else LINES if sentences else ITEMS)


def progress(folder, *, sentences=False):
    items = prompts(sentences)
    if sentences in PLANS or sentences in STUDIO:
        # A power loss after the recording but before the manifest must allow retry.
        recorded = set()
        directories = ({folder / 'studio' / sentences} if sentences in STUDIO else
                       {folder / 'latin-v1' / split for split, _ in items})
        for directory in directories:
            manifest = directory / 'manifest.json'
            if manifest.exists():
                recorded.update(manifest.parent / r['path'] for r in json.loads(manifest.read_text('utf8')))
        complete = lambda path: path in recorded and path.is_file()
    else:
        complete = Path.exists
    index = next((i for i in range(len(items)) if not complete(destination(folder, i, sentences=sentences))), len(items))
    split, char = items[index] if index < len(items) else ("done", "")
    return dict(index=index, split=split, text=char, total=len(items))


def commit(folder, doc, *, sentences=False, profile=None):
    items = prompts(sentences)
    bound = sentences in PLANS or sentences in STUDIO
    line = sentences and sentences != "glyphs" and sentences not in STUDIO
    task = doc["sentence" if line else "task"]
    index = task["index"]
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError("bad index")
    split, char = items[index]
    if (bound or profile is not None) and (not profile or task.get("profile") != profile):
        raise ValueError("wrong writer")
    if sentences and (("task" if line else "sentence") in doc or task.get("total") != len(items)):
        raise ValueError("invalid sentence")
    if task.get("text") != char or task.get("split") != split or doc["label"] != char:
        raise ValueError("wrong label")
    last_t = None
    pressure = set()
    web = doc.get("source") == "web-pointer"
    for stroke in doc["strokes"]:
        pts = stroke["points"]
        if (stroke.get("interrupted") or stroke["tool"] != "pen" or pts[0]["phase"] != "down"
                or pts[-1]["phase"] != "up" or any(p["phase"] != "move" for p in pts[1:-1])):
            raise ValueError("incomplete stroke")
        if web and sentences in ("han", "sentence") and pts[-1]["t"] <= pts[0]["t"]:
            raise ValueError("invalid stroke duration")
        for p in pts:
            if last_t is not None and p["t"] < last_t:
                raise ValueError("time reversal")
            last_t = p["t"]
            if web and (type(p.get("rawTime")) not in (int, float) or not math.isfinite(p["rawTime"])
                        or (p["phase"] != "up" and p.get("pressure") is None)):
                raise ValueError("missing pen reading")
            if p["phase"] != "up" and p.get("pressure") is not None:
                pressure.add(p["pressure"])
    dot = sentences in ("glyphs", "symbols") and char in ".,:;'\"`" and any(pressure)
    if not dot and (len(pressure) < 2 or (web and max(pressure)-min(pressure) < 1e-5)):
        raise ValueError("no pressure variation")

    raw = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    path = destination(folder, index, sentences=sentences)
    with LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest = path.parent / "manifest.json"
        if path.exists():
            if path.read_bytes() != raw:
                raise FileExistsError("already submitted")
        elif progress(folder, sentences=sentences)["index"] != index:
            raise FileExistsError("unexpected next prompt")
        else:
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
        rows = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else []
        if not any(row["path"] == path.name for row in rows):
            writer = "unverified-batch3" if sentences == "batch3" else "ipad"
            if bound:
                writer = profile
            rows.append(dict(path=path.name, text=char, writer=writer, sha256=sha256(raw).hexdigest()))
            tmp = manifest.with_suffix(".part")
            tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
            tmp.replace(manifest)
        return progress(folder, sentences=sentences)
