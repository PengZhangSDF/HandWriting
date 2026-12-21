# SPDX-License-Identifier: AGPL-3.0-only
"""Compile a single personal reference stream for the installed 24 or 27 decoder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from handwriting.capture import ink_recorder
from handwriting.render import ink_release
from handwriting import profiles
from .studio_ink import Copybook, FOLDS, RELEASE, SCHEMA, StudioInk, compile_stream, shared, unpack
from .universal_cli import example, manifest, trace_example


def reviewed_examples(profile, exclude=()):
    """Read the first sentence batch only. Never infer character labels from unreviewed lines."""
    from pencil.collection import LINES
    from pencil.sentence_alignment import annotation_directory
    from .point_alignment import adapt_reviewed_sidecar
    from handwriting.pen.pen_model import medians

    folder = annotation_directory(profile.root)
    choices = {}
    for i, (_, text) in enumerate(LINES, 1):
        name = f"line-{i:04d}"
        path = folder / (name + ".align.json")
        if not path.is_file():
            continue
        try:
            alignment = json.loads(path.read_bytes())
            if not isinstance(alignment,dict) or alignment.get("status") != "reviewed":
                continue
            if alignment.get("text") != text:
                raise ValueError("题目与 40 句字表不一致")
            glyphs, _ = adapt_reviewed_sidecar(alignment, name+".json", root=profile.root,
                                                profile_id=profile.id)
            for char, strokes in zip(text, glyphs, strict=True):
                if char not in exclude and char in medians():
                    e = trace_example(char,strokes)
                    e.source_group = "line"
                    choices.setdefault(char,[]).append(e)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"跳过第 {i} 句，请重新复核字界：{exc}",flush=True)
    # Keep one observed example per label, choosing the most representative
    # outline for a character repeated across several sentences.
    result = {}
    for c, variants in choices.items():
        images = np.stack([e.image for e in variants]).astype(float)
        distance = ((images-images.mean(axis=0))**2).mean(axis=(1,2))
        result[c] = variants[int(distance.argmin())]
    if result:
        print(f"已复核整句提供 {len(result)} 个不同汉字",flush=True)
    return result


def static_examples(profile, refs):
    folder = profile.practice / "approved"
    if any(folder.glob("0[1-5]/*.png")) or any(folder.glob("*.png")):
        exclude = set()
        refs.update((e.label,e) for e in manifest(folder,"photo",exclude,5000))
    if refs:
        return refs, "profile photo"

    # A tablet-only profile can also request a static model. Discard trajectory
    # channels after rasterization so the static encoder only sees pixels.
    tablet = reviewed_examples(profile)
    if ink_recorder.records(profile,"han"):
        for e in manifest(ink_recorder.manifest(profile,"han"),"ipad",set(),5000):
            e.source_group = "studio"
            tablet[e.label] = e
    if tablet:
        from .geometry import render
        from .universal import Example
        for e in tablet.values():
            image = render(e.lines,[np.full(len(line),2.35) for line in e.lines])
            flat = Example.photo(e.label,image)
            flat.source_extent = e.source_extent
            flat.source_group = "reviewed-lines" if e.source_group == "line" else e.source_group
            refs[e.label] = flat
        return refs, "rasterized tablet"
    index = profile.notes/"index.json"
    if index.is_file():
        from handwriting.pen.pen_model import medians
        for c, files in json.loads(index.read_bytes()).items():
            if c in medians() and files:
                path = profile.notes/files[-1]
                if path.resolve().parent == profile.notes and path.suffix==".png":
                    refs[c] = example(c,path,"photo")
    if not refs:
        raise ValueError("请导入汉字表、笔记、平板单字，或在「复核整句」中确认字界")
    return refs, "profile notes"


def load_examples(profile, mode, source=None):
    kind = mode.split("-")[-1]
    if source is not None:
        return {r.label:r for r in manifest(source, kind, set(), 5000)}, "custom " + kind

    # Start with the installed references when available. Tablet uploads replace
    # matching glyphs, while keeping complementary examples such as reviewed lines.
    refs = {}
    file = profile.models / "writer.pt"
    if file.is_file():
        state = torch.load(file, map_location="cpu", weights_only=True)
        stream = state.get("universal_ink", {}).get("streams", {}).get(kind)
        if stream:
            refs.update(unpack(stream["examples"]))
        del state
    if kind == "photo":
        return static_examples(profile,refs)
    refs.update(reviewed_examples(profile))
    if ink_recorder.records(profile, "han"):
        # R27 prioritizes all-line collections when enough are present.
        # A mixed collection must keep the new single-character evidence.
        for e in refs.values():
            if e.source_group == "line":
                e.source_group = "archived-lines"
        for e in manifest(ink_recorder.manifest(profile,"han"),kind,set(),5000):
            e.source_group = "studio"
            refs[e.label] = e
    elif (legacy := profile.root / "pencil" / "single-glyphs.json").is_file():
        refs.update((e.label,e) for e in manifest(legacy,kind,set(),5000))
    if not refs:
        raise ValueError("请在平板上录入汉字单字，或在「复核整句」中确认字界后再训练")
    return refs, "profile " + kind


def decoder(state):
    kind = state["mode"].split("-")[-1]
    # The frozen two-input reader requires both keys. There is only one real
    # stream here and the caller always dispatches by the verified mode.
    streams = dict.fromkeys(("photo", "ipad"))
    streams[kind] = state["stream"]
    return StudioInk(dict(schema=SCHEMA, sha=state["sha"], split_sha=state["split_sha"],
                          streams=streams, default=kind))


def train(profile, mode, dest, source=None):
    torch.set_num_threads(3)
    kind = mode.split("-")[-1]
    newer = mode in ink_release.OFFICIAL
    hashes = json.loads((RELEASE/"sha256.json").read_bytes())
    if newer:
        ink_release.checked_renderer()
    refs, origin = load_examples(profile,mode,source)
    model = shared(hashes["universal.pt"], hashes["public-split.json"])
    with Copybook(folder=RELEASE/"casia") as book:
        examples = [e for c,e in sorted(refs.items()) if c in book.spans]
        if len(examples) < FOLDS:
            raise ValueError(f"至少需要 {FOLDS} 个不同的有效汉字，当前有 {len(examples)} 个")
        if any((e.lines is not None) != (kind == "ipad") for e in examples):
            raise ValueError("参考笔迹类型不匹配")
        print(f"提取 {len(examples)} 个单字的风格特征，分组排除同字参考",flush=True)
        stream = compile_stream(model, book, examples)
    if newer:
        # Keep exactly the context fields used by the official R27 reader.
        stream["contexts"] = [(labels,dict(online=d["online"],width=d["width"],nib=d["nib"],pen=None))
                              for labels,d in stream["contexts"]]
    state = dict(schema=ink_release.PERSONAL,mode=mode,sha=model.sha,split_sha=hashes["public-split.json"],
                 release=ink_release.VERSION if newer else None,stream=stream)
    dest.mkdir(exist_ok=True,parents=True)
    file = dest/(ink_release.STEMS[mode]+".pt")
    torch.save(state,file)
    reader = decoder(torch.load(file,map_location="cpu",weights_only=True))
    print("校验个人配置并试写",flush=True)
    tiles = ink_release.render(reader,"山",kind) if newer else reader.generate("山",kind)
    if "山" not in tiles or not np.isfinite(tiles["山"]).all() or not tiles["山"].any():
        raise ValueError("模型试写未通过")
    meta = dict(schema=state["schema"],mode=mode,origin=origin,samples=len(examples),
                release=state["release"],shared_sha256=model.sha,sha256=sha256(file.read_bytes()).hexdigest())
    file.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),"utf8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",required=True,choices=ink_release.STEMS)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--dest",type=Path,required=True)
    args = parser.parse_args()
    train(profiles.current,args.mode,args.dest,args.source)
