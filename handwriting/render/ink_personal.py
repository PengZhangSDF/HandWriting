# SPDX-License-Identifier: AGPL-3.0-only
"""Use the installed R4 renderer for all studio, classic and mixed-text calls."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
import random
import unicodedata
import cv2
import numpy as np

from handwriting import profiles
from handwriting.render import ink_modes
from handwriting.render import ink_release
from handwriting.render import ink_preload

_preview = ContextVar('mini_preview_sources',default=None)


@contextmanager
def preview_sources():
    """Collect actual misses across this preview's pages and inline formulas only."""
    record = {}
    token = _preview.set(record)
    try:
        yield record
    finally:
        _preview.reset(token)


def source_note(record):
    notes = []
    for generated,kind in ((True,'缺字推理'),(False,'字体回退')):
        chars = [c for c,used in record.items() if used==generated]
        if chars:
            shown = '、'.join(chars[:8])+('…' if len(chars)>8 else '')
            notes.append(f'{kind} {len(chars)} 种（{shown}）')
    return ' · '.join(notes)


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


def _extra_han(c):
    return c=='〇' or (ord(c)>=0xf900 and unicodedata.name(c,'').startswith(
        ('CJK UNIFIED IDEOGRAPH-', 'CJK COMPATIBILITY IDEOGRAPH-')))


def _extension_enabled(variant):
    return variant=='mini' and os.environ.get('INK_R4_EXTENSION')!='0'


def has_han_pair(text):
    """Check whether author spacing can apply, without loading any glyph weights."""
    extend = _extension_enabled(ink_release.VARIANT)
    previous = False
    for c in text:
        current = '\u3400'<=c<='\u9fff' or (extend and _extra_han(c))
        if previous and current:
            return True
        previous = current
    return False


def _extend(path, mode, missing, stamp):
    try:
        from handwriting.ink_extension import runtime
    except (ImportError,OSError) as exc:
        logging.getLogger(__name__).warning('未安装字扩展，保留原来的缺字处理。%s', exc)
        return {}
    try:
        return runtime.images(path, mode, missing, stamp)
    except runtime.Unavailable as exc:
        logging.getLogger(__name__).warning('字扩展不可用，保留原来的缺字处理。%s', exc)
        return {}


def inputs(text, seed, mode=None, *, small_symbols=False):
    if not text.strip() or len(text) > 10000:
        raise ValueError('每段请输入 1 至 10,000 个字符')
    from handwriting.render import hand_layout
    from handwriting.training import latin_model
    from handwriting.render import neural
    profile = profiles.current
    mode = ink_modes.normalize(mode or ink_modes.current(profile))
    from handwriting.formula import ink_math
    mixed = ink_math.prepare(text,seed,mode,lambda body: inputs(body,seed,mode,small_symbols=small_symbols))
    if mixed is not None:
        return mixed
    labels = [c for c in text.translate(hand_layout.MAP) if not c.isspace()]
    symbols = [c for c in labels if c in latin_model.CHARS]
    rng = random.Random(seed)
    if symbols and not latin_model.CHECKPOINT.is_file():
        if not latin_model.available_samples():
            raise ValueError('当前档案缺少英文、数字与符号模型，请先导入笔记英数或训练英文静态')
        letters=iter(latin_model.note_tiles(symbols,rng))
        if len(symbols)==len(labels):
            return letters,{'small_symbols':True} if small_symbols else None
    else:
        predict = latin_model.predict_small if small_symbols else latin_model.predict
        letters = iter([tile for i in range(0,len(symbols),32)
                        for tile in predict(symbols[i:i+32],rng)])
    path = ink_release.require_personal(profile, mode)
    variant = ink_release.VARIANT
    extend = _extension_enabled(variant)
    chars = list(dict.fromkeys(c for c in labels if neural.han(c) or (extend and _extra_han(c))))
    generated = {}
    extra = {}
    missing = []
    if chars:
        if extend:
            from handwriting.render import ink_r4_refs
            alphabet = ink_r4_refs.alphabet()
            missing = [c for c in chars if c not in alphabet and not '\u4dc0'<=c<='\u4dff']
        if missing:
            stamp = ink_r4_refs.stamp(path)
            known = [c for c in chars if c in alphabet]
            if known:
                masks = ink_preload.images(path, mode, known)
            else:
                # Preserve Mini's active-package check without warming the renderer.
                ink_release.manifest()
                ink_r4_refs.load(path,mode,stamp)
                masks = {}
            extra = _extend(path, mode, missing, stamp)
            if ink_r4_refs.stamp(path)!=stamp:
                raise ValueError('生成期间个人参考发生变化，请重新预览')
            masks = {**masks, **{c:extra[c] for c in missing if c in extra}}
        else:
            masks = ink_preload.images(path, mode, chars)
        generated = {c:Tile(a) for c,a in masks.items()}
    if profiles.current != profile or variant != ink_release.VARIANT:
        raise ValueError('生成期间已切换档案或模型，请重新生成')
    tiles = [next(letters) if c in latin_model.CHARS else
             generated[c].copy() if c in generated else neural.glyph(c) for c in labels]
    style=layout() if chars else {}
    if extra:
        style['extended'] = tuple(extra)
    record = _preview.get()
    if record is not None and missing:
        record.update((c,c in extra) for c in missing)
    if small_symbols:
        style['small_symbols']=True
    return iter(tiles), style or None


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
