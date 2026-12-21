# SPDX-License-Identifier: AGPL-3.0-only
"""Correct misplaced inserts only with independent content and writer evidence."""
import numpy as np
from .universal_clearance import inside
from .universal_structure import roles
from .universal_analogy_reader import same_slot


def relative(prior,key,ratio):
    q=np.array(prior[key]['quantiles'])[:,2]
    return float((ratio-q[2])/max(.05,q[3]-q[1]))


def position(c,lines,refs,prior,details):
    if c in refs:raise ValueError('Query in enclosure memory')
    if roles(c)[0]!='⿴' or c not in prior:return lines
    obs=inside(lines)
    if not obs:return lines
    a,b,ratio=obs
    q=np.array(prior[c]['quantiles'])
    # A normal amount of clearance on both sides is not a fault, even
    # when this writer tends to prefer a somewhat different proportion.
    if a>=q[1,0] and b>=q[1,1]:return lines
    if q[1,2]<=ratio<=q[3,2]:return lines
    evidence={}
    for i,k in same_slot(c,refs):
        if i or k not in prior:continue
        here=inside(refs[k].lines)
        if here and min(here[:2])>=0:evidence[k]=relative(prior,k,here[2])
    if len(evidence)<3:return lines
    observed=relative(prior,c,ratio)
    lo,mid,hi=np.quantile(list(evidence.values()),[.25,.5,.75])
    if lo<=observed<=hi:return lines
    # Require agreement on direction. Restore only until the target lies
    # between the writer-adjusted centre and the neighbouring quartile.
    width=q[3,2]-q[1,2]
    center=q[2,2]+mid*width
    if (center-ratio)*(q[2,2]-ratio)<=0:return lines
    bound=q[1,2] if ratio<center else q[3,2]
    target=.5*(center+bound)
    move=(target-ratio)*(a+b)
    if abs(move)<1:return lines
    out=[*lines[:2],*[p+np.float32([0,move]) for p in lines[2:-1]],lines[-1]]
    after=inside(out)
    if not after or min(after[:2])<=max(1.,min(a,b)):return lines
    details['relative_spacing']=dict(sources=evidence,public_observations=prior[c]['n'],
        before=[a,b],after=list(after[:2]),delta_y=float(move),expected=float(center))
    return out
