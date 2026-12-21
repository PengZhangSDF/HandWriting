# SPDX-License-Identifier: AGPL-3.0-only
"""Find shared positions of a gesture in two distinct characters.

Correspondences use standard medians, component identity, a character's
public motion distribution and the interval's role (initial, medial or final).
A role may have no convincing analogue. Never require a match.
"""
from __future__ import annotations
from functools import lru_cache
from collections import defaultdict
import numpy as np
from .token27 import partition, median
from .analogy26 import kin
from . import geometry as geo


@lru_cache(8192)
def labels(c):
    poly=median(c)
    codes=kin(c)[:,:2].astype('i')
    n=len(poly)
    desc=[]
    for s,e in partition(c):
        a=poly[s:e,::2,:]
        x=a.reshape(-1,2)
        lo=x.min(0)
        hi=x.max(0)
        centre=(lo+hi)*.5
        size=hi-lo
        span=np.linalg.norm(np.diff(a,axis=1),axis=2).sum()
        delta=geo.unit(np.diff(a,axis=1).reshape(-1,2))
        xy=(x-centre)/np.maximum(.68*size+.32*np.max(size),6.)
        edge=(s==0,e==n)
        desc.append((s,e,n,centre,size,span,xy,delta,edge,codes[s:e]))
    return desc


def affinity(q,t):
    l,r,n,cen,size,length,xy,axis,edge,ids=q
    i,j,m,c,z,b,y,other,where,keys=t
    k=r-l
    if k!=j-i:return 0.,False
    same=((ids[:,1]==keys[:,1])&(keys[:,1]>0))|(ids[:,0]==keys[:,1])|(ids[:,1]==keys[:,0])
    exact=bool(same.all())
    inside=(edge[0]!=where[0])+(edge[1]!=where[1])
    if inside and not exact:return 0.,False
    slope=np.mean((axis-other)**2)*2
    shape=np.mean((xy-y)**2)
    if not exact and (slope>.76 or shape>.069):return 0.,False
    distance=np.sum(((cen-c)/24.)**2)
    mass=np.abs(np.log((size+9)/(z+9))).sum()
    path=abs(np.log((length+8)/(b+8)))
    # The same nominal stroke can play a different role at another time.
    time=abs((l+r)/n-(i+j)/m)
    lengthdiff=abs(np.log(n/m))
    layout=.47*distance+.97*mass+.71*path+.53*time+.45*lengthdiff
    direction=2.12*slope+7.1*shape
    score=((1.2 if exact else .86)*
           np.exp(-direction*(.31 if exact else 1.)-
                  layout*(.34 if exact else .84)-.62*inside))
    return float(score),exact


@lru_cache(384)
def matches(c,refs):
    if c in refs:raise ValueError('No self citation')
    found=defaultdict(list)
    core=labels(c)
    for r in refs:
        target=labels(r)
        by_size=defaultdict(list)
        for i,t in enumerate(target):
            by_size[t[1]-t[0]].append((i,t))
        for j,q in enumerate(core):
            a,b,n=q[:3]
            pair=by_size[b-a]
            if not pair:continue
            (score,exact),i=max((affinity(q,t),i) for i,t in pair)
            if score>.065:found[j].append((round(score,6),r,i,exact))
    return {key:tuple(sorted(v,reverse=True)[:12]) for key,v in found.items()}
