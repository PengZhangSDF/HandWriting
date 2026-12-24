# SPDX-License-Identifier: AGPL-3.0-only
"""Inline formula adapter. Source indices are preserved for studio span formatting."""
import random
import re
import string
from contextlib import contextmanager
from contextvars import ContextVar

import cv2
import numpy as np
from handwriting import profiles
from handwriting.formula import math_input
from handwriting.formula.math_style import reference,baseline
from handwriting.formula import math_transfer
from handwriting.formula.math_ink import Pen
from handwriting.formula.math_fit import write

INLINE = re.compile(r'(?<![\\$])(?P<delim>\${1,2})(?!\$)(?P<body>[^$\n]+?)(?P=delim)(?!\$)')
_reference = ContextVar('temporary_formula_style',default=None)


@contextmanager
def page_reference(features):
    """Limit a temporary page style to one local preview and its formulas."""
    token = _reference.set(features)
    try:
        yield
    finally:
        _reference.reset(token)


def writer(profile,mode,seed,calibrated=True):
    letters = {}
    if (profile.models/'latin.pt').is_file():
        from handwriting.training import latin_model
        from handwriting.render import ink_release
        if not ink_release.local_file(profile.models/'latin.pt'):
            raise ValueError('请检查档案中的英数模型路径')
        chars = string.digits+string.ascii_letters
        rng = random.Random(seed)
        for i in range(0,len(chars),32):
            chunk = chars[i:i+32]
            if profile!=profiles.current or latin_model.CHECKPOINT!=profile.models/'latin.pt':
                raise ValueError('生成期间已切换档案')
            letters.update(zip(chunk,latin_model.predict(chunk,rng)))
    else:
        from handwriting.training import latin_model
        if latin_model.available_samples():
            letters={c:a for c,a in latin_model.partial_samples(random.Random(seed)).items() if c.isalnum()}
    old,cn = reference(profile,mode)
    pen = Pen(seed,baseline(old,letters),letters)
    if calibrated:
        math_transfer.apply(pen,cn,{c:math_transfer.describe(a) for c,a in letters.items()},
                            tablet=mode=='inkr4-ipad',encoded=True)
    if profile!=profiles.current: raise ValueError('生成期间已切换档案')
    return pen


def prepare(text,seed,mode,plain):
    if len(text)>10000: raise ValueError('每段最多 10,000 个字符')
    reading = math_input.current(text)
    if not reading.spans: return None
    profile = profiles.current
    ref = _reference.get()
    if ref is None:
        pen = writer(profile,mode,seed)
    else:
        from handwriting.formula import math_page
        pen = math_page.writer(ref,seed)
    formulas = {}
    area = 0
    for item in reading.spans:
        if not item.expr: raise ValueError('请在公式标记之间输入公式')
        try:
            b = write(item.expr,pen)
        except ValueError as exc:
            line = text.count('\n',0,item.start)+1
            tip = '。若是正文，可取消「自动识别公式」' if item.automatic else ''
            raise ValueError(f'第 {line} 行公式 · {exc}{tip}') from exc
        area += b.a.size
        if area>24000000: raise ValueError('公式过多，请分段插入')
        formulas[item.start] = (item.end,b)
    body = reading.plain()
    with math_input.use(math_input.Reading(body,())):
        masks,style = plain(body) if body.strip() else (iter(()),None)
    if profile!=profiles.current: raise ValueError('生成期间已切换档案')
    result = dict(style or {},formulas=formulas)
    displays = {item.start:item.end for item in reading.spans if item.display}
    if displays:
        result['display_math'] = displays
    layout = reading.layout()
    if layout!=text:
        result['formula_text'] = layout
    return masks,result


def format_box(b,fmt):
    size = fmt.get('size',1.)
    tilt = np.tan(np.deg2rad(fmt.get('tilt',0)))
    w,h = round(size*(b.w+abs(tilt)*b.h)),round(size*b.h)
    if not 0<w*h<=12000000: raise ValueError('请减小公式字号或倾斜度')
    a = b.a
    if size!=1 or tilt:
        m = np.float32([[size,size*tilt,max(0,-size*tilt*b.h)],[0,size,0]])
        a = cv2.warpAffine(a,m,(w,h),flags=cv2.INTER_CUBIC)
    weight = fmt.get('weight',0)
    if weight:
        op = cv2.dilate if weight>0 else cv2.erode
        kernel = np.ones((3,3),np.uint8)
        for i in range(int(abs(weight))): a = op(a,kernel)
        frac = abs(weight)%1
        a = cv2.addWeighted(a,1-frac,op(a,kernel),frac,0)
    return a,round(99-b.axis*size)
