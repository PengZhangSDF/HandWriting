# SPDX-License-Identifier: AGPL-3.0-only
"""Use the installed R4 renderer for all studio, classic and mixed-text calls."""
import random
import cv2
import numpy as np

from handwriting import profiles
from handwriting.render import ink_modes
from handwriting.render import ink_release
from handwriting.render import ink_preload


class PrintMask:
    """Preserve the sealed pen's varying black coverage at layout resolution."""
    def __init__(self, mask):
        self.mask = mask

    def print_mask(self, scale, slant, zoom):
        if not np.isfinite([scale, slant]).all() or not 0 < scale <= 18 or abs(slant) > 18:
            raise ValueError('字幅过大，请减小字号或倾斜度')
        half = int(np.ceil(48*(scale+abs(slant))))+5
        # Downsample after applying the author's size and the user's lean.
        up = 3 if half < 160 else 1
        transform = np.array([[scale,slant],[0.,scale]],np.float64)
        origin = np.array([half,half])-transform @ np.array([48.,48.])
        matrix = np.float32(np.column_stack((transform/4, origin)) * up)
        side = 2*half
        image = cv2.warpAffine(self.mask,matrix,(side*up,side*up),flags=cv2.INTER_CUBIC)
        return cv2.resize(image,(side,side),interpolation=cv2.INTER_AREA) if up > 1 else image


class Tile(np.ndarray):
    def __new__(cls, mask):
        tile = cv2.resize(mask,(96,96),interpolation=cv2.INTER_AREA).view(cls)
        tile.path = PrintMask(mask)
        return tile

    def __array_finalize__(self, other):
        self.path = getattr(other,'path',None)


def layout():
    return dict(native_extent={}, pencil=True, r4_black=True)


def inputs(text, seed, mode=None):
    if not text.strip() or len(text) > 10000:
        raise ValueError('每段请输入 1 至 10,000 个字符')
    from handwriting.render import hand_layout
    from handwriting.training import latin_model
    from handwriting.render import neural
    profile = profiles.current
    mode = ink_modes.normalize(mode or ink_modes.current(profile))
    if '$' in text:
        from handwriting.formula import ink_math
        mixed = ink_math.prepare(text,seed,mode,lambda body: inputs(body,seed,mode))
        if mixed is not None:
            return mixed
    path = ink_release.require_personal(profile, mode)
    labels = [c for c in text.translate(hand_layout.MAP) if not c.isspace()]
    symbols = [c for c in labels if c in latin_model.CHARS]
    if symbols and not latin_model.CHECKPOINT.is_file():
        raise ValueError('当前档案缺少英文、数字与符号模型，请先训练英文静态')
    rng = random.Random(seed)
    letters = iter([tile for i in range(0,len(symbols),32)
                    for tile in latin_model.predict(symbols[i:i+32],rng)])
    chars = list(dict.fromkeys(c for c in labels if neural.han(c)))
    generated = {}
    if chars:
        masks = ink_preload.images(path, mode, chars)
        generated = {c:Tile(a) for c,a in masks.items()}
    if profiles.current != profile:
        raise ValueError('生成期间已切换档案，请重新生成')
    tiles = [next(letters) if c in latin_model.CHARS else
             generated[c].copy() if c in generated else neural.glyph(c) for c in labels]
    return iter(tiles), layout() if chars else None


def generate(text, seed, *, mode=None, tiles_only=False):
    from handwriting.render import hand_layout
    text = text.expandtabs(4)
    lines = text.split('\n')
    if (max(map(len,lines))*140+48)*(len(lines)*160+48)>16000000:
        raise ValueError('文字过长，请分段插入')
    tiles, style = inputs(text,seed,mode)
    if tiles_only:
        if style and 'formulas' in style:
            raise ValueError('二维公式请使用整行生成')
        return list(tiles)
    return hand_layout.compose(lines,tiles,random.Random(seed),style=style)
