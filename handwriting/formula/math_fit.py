# SPDX-License-Identifier: AGPL-3.0-only
"""Apply fitted aspect and spacing corrections to a rendered formula."""
from functools import lru_cache
import json
import numpy as np
from handwriting.formula.math_layout import Formula, resize
from handwriting.formula.math_ink import MODEL

FIT = MODEL.with_name('layout.json')


def features(ts,b):
    return np.array([1,np.log(max(1,len(ts))),np.log(b.w/b.h),np.log(b.h/70),
                     *[float(t in ts) for t in ('^','_',r'\frac',r'\sqrt',r'\sum',r'\int','(', '=', '+')],
                     float(any(t.startswith(r'\begin') for t in ts)),
                     sum(t.isdigit() for t in ts)/len(ts),sum(t.islower() for t in ts)/len(ts)])


@lru_cache(2)
def coefficients(stamp):
    return np.array(json.loads(FIT.read_bytes())['coef'])


def factor(x,coef):
    return np.clip(np.exp(x@coef),.78,1.31)


def write(expression,pen):
    pen.repetitions.clear()
    f = Formula(expression,pen)
    b = f.render()
    if not FIT.is_file(): raise ValueError('未安装 MathWriting 公式排版参数')
    if f.rules and 'coef' in pen.structure:
        from handwriting.formula import math_structure
        mode = 'both' if pen.letters else 'chinese'
        x = math_structure.features(f.ts,b.w,b.h)
        return resize(b,factor(x,pen.structure['coef'][mode]),1)
    coef=coefficients(FIT.stat().st_mtime_ns) if pen.layout_coef is None else np.asarray(pen.layout_coef)
    k = factor(features(f.ts,b),coef)
    if pen.placement is not None:
        from handwriting.formula.math_rhythm import eligible, place
        # The aspect regressor was trained on the original cell sizes.
        # Estimate its correction first, then adjust the relative placement.
        if eligible(f.ts, f.flat):
            b=place(f.ts, f.flat, pen, pen.placement)
    return resize(b,k,1)
