# SPDX-License-Identifier: AGPL-3.0-only
"""Studio integration for frozen, cross-character universal handwriting."""
from collections import OrderedDict
from functools import lru_cache
from threading import RLock
import numpy as np
import torch
from handwriting.render.ink_modes import SCHEMA
from .corpus import digest
from .geometry import render
from .print_ink import StrokeTile
from .online import Copybook, ROOT
from .universal import Example, GeneralModel

RELEASE = ROOT / "shared_models" / "ink24"
LOCK = RLock()
FOLDS = 4


def pack(value):
    """Only plain containers, scalars and CPU tensors go in a weights-only file."""
    if isinstance(value, np.ndarray):
        return {"$array": torch.from_numpy(value.copy())}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Example):
        return {"$example": pack(vars(value))}
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().clone()
        return {"$cuda": t} if value.is_cuda else t
    if isinstance(value, dict):
        return {k: pack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(pack(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return {"$set": sorted(value)}
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise TypeError(type(value))
    return value


def unpack(value):
    if isinstance(value, (tuple, list)):
        return type(value)(unpack(v) for v in value)
    if not isinstance(value, dict):
        return value
    if "$array" in value:
        return value["$array"].numpy()
    if "$example" in value:
        return Example(**unpack(value["$example"]))
    if "$cuda" in value:
        return value["$cuda"].cuda()
    if "$set" in value:
        return set(value["$set"])
    return {k: unpack(v) for k, v in value.items()}


def compile_stream(model, book, examples, progress=print):
    """Use a complementary reference subset for glyphs present in the input bank.

    The full submitted set is used for every other glyph. One target is never
    allowed to match itself, including when writing a mixed passage.
    """
    if model.chains is not None or model.analogy is None:
        raise ValueError("This bundle requires the cross-character, independent decoder")
    labels = [e.label for e in examples]
    if len(set(labels)) != len(labels) or len(labels) < FOLDS:
        raise ValueError("Need distinct reference glyphs")
    # Interleave sorted labels so the four groups cover diverse structures.
    held = {c: 1 + i % FOLDS for i, c in enumerate(sorted(labels))}
    contexts = []
    for i in range(FOLDS + 1):
        use = [e for e in examples if held[e.label] != i]
        ep = model.describe(use, book)
        members = list(ep.pop("analogy"))
        if not set(ep["labels"]).issubset(members) or any(held[c] == i for c in members):
            raise ValueError("Reference split mismatch")
        contexts.append((members, pack(ep)))
        progress(f"  context {i} / {FOLDS}, {len(members)} refs")
    return dict(examples=pack({e.label: e for e in examples}), held=held, contexts=contexts)


@lru_cache(maxsize=1)
def shared(sha, split_sha):
    if digest((RELEASE/"public-split.json").read_bytes()) != split_sha:
        raise RuntimeError("通用模型字库划分不匹配，请恢复部署文件")
    model = GeneralModel(RELEASE/"universal.pt")
    if model.sha != sha or model.chains is not None or model.analogy is None:
        raise RuntimeError("个人档案与通用模型版本不匹配，请恢复同一版共享权重")
    return model


class StudioInk:
    def __init__(self, bundle):
        if bundle["schema"] != SCHEMA or set(bundle["streams"]) != {"photo", "ipad"}:
            raise ValueError("静态或动态个人配置缺失")
        self.bundle = bundle
        self.contexts = {}
        self.scale = {}
        self.tiles = OrderedDict()

    def sizes(self, mode):
        if mode not in self.scale:
            from .studio_scale import measured
            self.scale[mode] = measured(unpack(self.bundle["streams"][mode]["examples"]))
        return self.scale[mode]

    def nib(self, mode):
        # Always take the same reference for a whole source, regardless of the
        # complementary subset used to generate a particular character.
        _, full = self.bundle["streams"][mode]["contexts"][0]
        return float(full["width"]) * (84.7/76. if mode == "ipad" else 1.)

    def style(self, mode, c):
        stream = self.bundle["streams"][mode]
        index = stream["held"].get(c, 0)
        if (mode, index) not in self.contexts:
            labels, data = stream["contexts"][index]
            ep = unpack(data)
            if ep["online"] != (mode == "ipad"):
                raise ValueError("参考类型不一致")
            ep["analogy"] = {k: unpack(stream["examples"][k]) for k in labels}
            self.contexts[mode, index] = ep
        return self.contexts[mode, index]

    @torch.inference_mode()
    def generate(self, text, mode, *, observe=None):
        """Decode distinct covered glyphs. Return no entry for missing templates."""
        if mode not in self.bundle["streams"]:
            raise ValueError("没有安装所选笔迹类型")
        out = {}
        with LOCK:
            missing = []
            for c in dict.fromkeys(text):
                if observe is None and (mode, c) in self.tiles:
                    self.tiles.move_to_end((mode, c))
                    out[c] = self.tiles[mode, c].copy()
                else:
                    missing.append(c)
            if not missing:
                return out
            model = shared(self.bundle["sha"], self.bundle["split_sha"])
            old_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(3)
                with Copybook(folder=RELEASE/"casia") as book:
                    for c in missing:
                        if c not in book.spans:
                            continue
                        episode = self.style(mode, c)
                        options = model.encode_candidates(c, book)
                        lines, detail = model.choose(c, episode, options)
                        rows = model.render(episode, lines)
                        image = render([r[:, :2] for r in rows], [r[:, 2] for r in rows],
                                       scale=8, softness=.16)
                        if image.shape != (96, 96) or not image.any():
                            raise ValueError(f"通用模型生成了空白字 {c}")
                        if observe is not None:
                            observe(c, image, rows, detail)
                        tile = StrokeTile(image, rows, self.nib(mode))
                        out[c] = tile
                        self.tiles[mode, c] = tile.copy()
                        if len(self.tiles) > 1024:
                            self.tiles.popitem(last=False)
                        # The population caches hold the whole public pool on the GPU.
                        # Release per-target entries after decoding long documents.
                        for module in (model.motion, model.relations):
                            module.cache.pop(c, None)
                        del options
            finally:
                torch.set_num_threads(old_threads)
        return out
