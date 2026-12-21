# SPDX-License-Identifier: AGPL-3.0-only
"""SDT Chinese generation with a shared frozen generator and fitted style memories.

The upstream style encoder consumes only images. The tablet model additionally
fits both style memories against observed coordinates and contact transitions.
"""
from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
import numpy as np
import torch
from . import geometry as geo
from .sdt_vendor.model import SDT_Generator, generate_square_subsequent_mask
from .studio_ink import LOCK, ROOT
from .print_ink import StrokeTile, taper_stroke

BASE = ROOT / "shared_models/sdt-zh"
SCHEMA = "studio/sdt-memory/1"
MAX_LEN = 120


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def base():
    checks = json.loads((BASE/"sha256.json").read_bytes())
    for name in ("generator.pth", "content.npz"):
        if sha(BASE/name) != checks[name]:
            raise ValueError("SDT 基础文件校验失败 "+name)
    net = SDT_Generator()
    state = torch.load(BASE/"generator.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("state", state), strict=True)
    with np.load(BASE/"content.npz", allow_pickle=False) as a:
        content = dict(zip(a["chars"].tolist(), a["images"], strict=True))
    return net.eval().requires_grad_(False).cuda(), content, checks["generator.pth"]


def content_batch(content, text):
    return torch.as_tensor(np.stack([content[c] for c in text]), device="cuda").float()[:, None]/255.


def encode_style(model, image):
    n = len(image)
    seq = model.Feat_Encoder(image).reshape(n, 512, 4).permute(2, 0, 1)
    z = model.base_encoder(model.add_position(seq))
    # [N, two heads, four spatial locations, 512 channels]
    return torch.stack([model.writer_head(z), model.glyph_head(z)], dim=2).permute(1, 2, 0, 3)


def memory_bank(tokens, n):
    return [branch.transpose(0, 1).reshape(-1, 1, 512).expand(-1, n, -1).contiguous()
            for branch in tokens.unbind(1)]


def decode(model, memories, seq, mask):
    a = model.wri_decoder(seq, memories[0], tgt_mask=mask)[-1]
    return model.gly_decoder(a, memories[1], tgt_mask=mask)[-1]


def trace(seq):
    end = np.flatnonzero(seq[:, 4] > .5)
    a = seq[:end[0]] if len(end) else seq
    points = np.vstack((np.zeros((1, 2)), a[:, :2].cumsum(0)))
    ends = np.flatnonzero(a[:, 3] > .5)+2
    parts = [s.astype("f") for s in np.split(points, ends) if len(s) > 1]
    if not parts or not np.isfinite(points).all() or np.ptp(points, axis=0).max() < 1.e-5:
        raise ValueError("SDT 未能解码完整字形")
    return geo.center(parts, 73.)


@torch.inference_mode()
def predict(model, content, tokens, text):
    # Same autoregressive rule as SDT.inference. Restrict self-attention to
    # the visible prefix and reuse the two precomputed reference memories.
    n = len(text)
    h = model.content_encoder(content_batch(content, text)).mean(0)
    block = h.new_empty(MAX_LEN, n, 512)
    records = h.new_zeros(n, MAX_LEN, 5)
    mask = generate_square_subsequent_mask(MAX_LEN).to(h)
    mem = memory_bank(tokens, n)
    finished = torch.zeros(n, dtype=torch.bool, device=h.device)
    for i in range(MAX_LEN):
        block[i] = model.add_position(h, step=i)
        hidden = decode(model, mem, block[:i+1], mask[:i+1, :i+1])[-1]
        g = model.EmbtoSeq(hidden)
        k = g[:, 3:23].argmax(1, keepdim=True)
        pen = g[:, :3].argmax(1, keepdim=True)
        step = records[:, i]
        step[:, 0:1] = g[:, 23:43].gather(1, k)
        step[:, 1:2] = g[:, 43:63].gather(1, k)
        step[:, 2:].scatter_(1, pen, 1.)
        finished |= pen[:, 0] == 2
        if i % 8 == 7 and finished.all():
            break
        h = model.SeqtoEmb(step)
    return [trace(row) for row in records.cpu().numpy()]


def render(lines, width):
    return geo.render(lines, [np.full(len(s), width, dtype="f") for s in lines],
                      scale=6, softness=.19)


def read_bundle(path, mode):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["schema"] != SCHEMA or state["mode"] != mode or
            state["tokens"].shape[1:] != (2, 4, 512) or not torch.isfinite(state["tokens"]).all()):
        raise ValueError("SDT 风格记录不完整或类型不匹配")
    return state


class Decoder:
    def __init__(self, path, mode):
        meta = json.loads(path.with_suffix(".json").read_bytes())
        if (meta.get("schema") != SCHEMA or meta.get("mode") != mode
                or meta.get("sha256") != sha(path)):
            raise ValueError("SDT 个人模型与训练记录不匹配，请恢复同一版文件")
        state = read_bundle(path, mode)
        self.net, self.content, checkpoint = base()
        if state["base_sha"] != checkpoint:
            raise ValueError("SDT 风格记录与共享权重不匹配")
        self.tokens = state["tokens"].cuda()
        self.width = state["width"]
        self.scale = state["scale"]
        self.cache = OrderedDict()

    @torch.inference_mode()
    def generate(self, text, *, observe=None):
        with LOCK:
            eligible = list(dict.fromkeys(c for c in text if c in self.content))
            missing = [c for c in eligible if observe or c not in self.cache]
            result = {c:self.cache[c].copy() for c in eligible if c not in missing}
            for i in range(0, len(missing), 32):
                group = missing[i:i+32]
                paths = predict(self.net, self.content, self.tokens, group)
                for c, lines in zip(group, paths, strict=True):
                    image = render(lines, self.width)
                    if not image.any():
                        raise RuntimeError("SDT 空白输出 "+c)
                    if observe:
                        observe(c, image, lines)
                    rows = [taper_stroke(s, self.width) for s in lines]
                    tile = StrokeTile(image, rows, self.width)
                    self.cache[c] = tile.copy()
                    result[c] = tile
                    if len(self.cache) > 1024:
                        self.cache.popitem(last=False)
            return result


@lru_cache(maxsize=2)
def loaded(path, mode, stamp):
    return Decoder(path, mode)


def decoder(folder, mode):
    from handwriting.render.ink_modes import SDT, local_file
    if mode not in SDT:
        raise ValueError("未知的 SDT 输入模式")
    path = folder / (mode+".pt")
    meta = path.with_suffix(".json")
    with LOCK:
        if not local_file(path) or not local_file(meta):
            raise ValueError("当前档案缺少本地 SDT 文件，请重新训练")
        return loaded(path, mode, (path.stat().st_mtime_ns, meta.stat().st_mtime_ns))
