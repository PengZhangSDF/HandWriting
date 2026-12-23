# SPDX-License-Identifier: AGPL-3.0-only
"""Learned, constrained layout for fractions, roots and attached scripts."""
from functools import lru_cache
import json
import numpy as np

from handwriting.formula.math_ink import MODEL, merge
from handwriting.formula.math_rhythm import EM, pair_gap

PATH = MODEL.with_name('structure.json')
MARKS = ('^', '_', r'\frac', r'\sqrt')
# Limit the search to legible offsets. All gaps are in the same 67 px em.
BOUNDS = dict(size=(.0,1.), center=(.0,1.), gaps=(.0,1.), space=(.65,1.35),
              sup=(.50,.84), sub=(.50,.84), up=(3,28), down=(3,28),
              offset=(3,12), frac=(.73,1.0), pad=(5,17), extra=(8,32),
              hook=(.31,.70), noise=(.25,1.))


@lru_cache(2)
def parameters(stamp):
    model = json.loads(PATH.read_bytes())
    r = model['rules']
    if (model.get('version') != 1 or set(r) != set(BOUNDS) or
            not all(a<=r[k]<=b for k,(a,b) in BOUNDS.items())):
        raise ValueError('复合公式排版模型参数异常')
    if 'nib' in model:
        nib=model['nib']
        if (set(nib)!={'few','full'} or any(not .45 <= v <= 1.35 for mode in nib.values()
                                         for v in mode.values())):
            raise ValueError('复合公式笔宽参数异常')
    for key in ('both','chinese'):
        values = np.asarray(model['coef'][key])
        if values.shape!=(len(features([],1,1)),) or not np.isfinite(values).all():
            raise ValueError('复合公式宽高校正参数异常')
    return model


def needed(tokens):
    return any(s in tokens for s in MARKS)


def compose(items, labels, pen, rules):
    if len(items)==1:
        return items[0]
    params=pen.placement
    parts=[]
    x=0
    for i,b in enumerate(items):
        if i:
            gap=pair_gap(labels[i-1],labels[i],params)
            width=pen.spacing*rules['space']+rules['gaps']*EM*(gap-params['gap'])
            x += int(np.clip(round(width),5,39))
        parts.append((b,x,-b.axis))
        x += b.w
    return merge(parts)


def features(ts,w,h):
    """Residual log-aspect features for the composite bounding box."""
    n=max(1,len(ts))
    depth=deepest=0
    for t in ts:
        depth+=int(t=='{')-int(t=='}')
        deepest=max(deepest,depth)
    keys=(*MARKS,r'\sum',r'\int','(', '=', '+', '-', '/',r'\prod')
    counts=[ts.count(t) for t in keys]
    area=np.log(max(1,w*h)/(EM*EM))
    ratio=np.log(max(1,w)/max(1,h))
    return np.array([1,np.log(n),ratio,np.log(h/EM),area/n,ratio**2,deepest,
                     *[1. if x else 0. for x in counts], *np.log1p(counts),
                     sum(len(t)==1 and t.isdigit() for t in ts)/n,
                     sum(len(t)==1 and t.islower() for t in ts)/n,
                     sum(len(t)==1 and t.isupper() for t in ts)/n,
                     float(any(t.startswith(r'\begin') for t in ts))])
