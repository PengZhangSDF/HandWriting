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
    old,cn = reference(profile,mode)
    pen = Pen(seed,baseline(old,letters),letters)
    if calibrated:
        math_transfer.apply(pen,cn,{c:math_transfer.describe(a) for c,a in letters.items()},
                            tablet=mode=='inkr4-ipad',encoded=True)
    if profile!=profiles.current: raise ValueError('生成期间已切换档案')
    return pen


def prepare(text,seed,mode,plain):
    spans = list(INLINE.finditer(text))
    if not spans: return None
    if len(text)>10000: raise ValueError('每段最多 10,000 个字符')
    profile = profiles.current
    ref = _reference.get()
    if ref is None:
        pen = writer(profile,mode,seed)
    else:
        from handwriting.formula import math_page
        pen = math_page.writer(ref,seed)
    body = list(text)
    formulas = {}
    area = 0
    for m in spans:
        expr = m['body'].strip()
        if not expr: raise ValueError('请在 $ 之间输入公式')
        b = write(expr,pen)
        area += b.a.size
        if area>24000000: raise ValueError('公式过多，请分段插入')
        formulas[m.start()] = (m.end(),b)
        body[m.start():m.end()] = ' '*(m.end()-m.start())
    body = ''.join(body)
    masks,style = plain(body) if body.strip() else (iter(()),None)
    if profile!=profiles.current: raise ValueError('生成期间已切换档案')
    return masks,dict(style or {},formulas=formulas)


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
