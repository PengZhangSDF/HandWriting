# SPDX-License-Identifier: AGPL-3.0-only
"""Turn text or an arbitrary glyph image into spatial content. No target handwriting."""
from functools import lru_cache
from pathlib import Path
import os
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from fontTools.ttLib import TTFont, TTLibError

from handwriting import PROJECT_ROOT as BASE
MODEL = BASE / "shared_models/ink-extension"
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
PRIMARY = FONTS / "NotoSansSC-VF.ttf"
FALLBACKS = ("msyh.ttc","simhei.ttf","simsun.ttc","simsunb.ttf","mingliub.ttc","msjh.ttc")


def is_han(c):
    if len(c)!=1:
        return False
    n = ord(c)
    return (0x3400<=n<=0x4dbf or 0x4e00<=n<=0x9fff or n==0x3007
            or (n>=0xf900 and unicodedata.name(c,'').startswith(('CJK UNIFIED IDEOGRAPH-', 'CJK COMPATIBILITY IDEOGRAPH-'))))


@lru_cache(16)
def available(path):
    if not path.is_file():
        return frozenset()
    try:
        with TTFont(path,fontNumber=0,lazy=True) as f:
            return frozenset(f.getBestCmap() or ())
    except (OSError, ValueError, TTLibError):
        return frozenset()


def source(c, path=None):
    files = [Path(path)] if path else [PRIMARY,*(FONTS/k for k in FALLBACKS)]
    for name in files:
        if ord(c) in available(name):
            return name
    return None


@lru_cache(12)
def _font(path):
    face = ImageFont.truetype(str(path),184,layout_engine=ImageFont.Layout.BASIC)
    if path==PRIMARY:
        face.set_variation_by_axes([290])
    return face


def center(ink, side=96, extent=74):
    """Crop and center a positive ink image, keeping true aspect and margins."""
    a = np.asarray(ink,dtype=np.uint8)
    if a.ndim!=2:
        raise ValueError('需要单通道字形')
    x,y,w,h = cv2.boundingRect((a>64).astype('u1'))
    if not w or not h:
        raise ValueError('单字图没有可用的笔画')
    if w>side or h>side:
        kind = cv2.INTER_AREA
    else:
        kind = cv2.INTER_CUBIC
    z = extent / max(w,h)
    sw,sh = min(side,max(1,round(w*z))),min(side,max(1,round(h*z)))
    tile = np.zeros((side,side),'u1')
    i,j = (side-sh)//2,(side-sw)//2
    tile[i:i+sh,j:j+sw] = cv2.resize(a[y:y+h,x:x+w],(sw,sh),interpolation=kind)
    return tile


def glyph(c, path=None):
    """Read a content mask at run time. A caller can instead provide its own bitmap."""
    files = (Path(path),) if path else (PRIMARY,*(FONTS/k for k in FALLBACKS))
    for file in files:
        if ord(c) not in available(file):
            continue
        try:
            image = Image.new('L',(300,300))
            ImageDraw.Draw(image).text((150,150),c,255,_font(file),anchor="mm")
            return center(image)
        except (OSError, ValueError):
            # A font may advertise a codepoint with a blank or unreadable glyph.
            continue
    raise ValueError(f'本机缺少“{c}”的结构字形，可换用包含该字的字体或单字图')


def bitmap(path):
    with Image.open(path) as orig:
        img = ImageOps.exif_transpose(orig).convert('RGBA')
        paper = Image.alpha_composite(Image.new('RGBA',img.size,'white'),img).convert('L')
    a = np.asarray(paper)
    if np.median(np.r_[a[0],a[-1],a[:,0],a[:,-1]])>127:
        paper = ImageOps.invert(paper)
    return center(ImageOps.autocontrast(paper))
