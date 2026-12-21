# SPDX-License-Identifier: AGPL-3.0-only
"""Geometry adjustments supported by multiple other characters of one input.

Only intact pen contacts are adjusted. No pen state or reference trace is
spliced into the generated letter. Each corrective action has a geometric
eligibility test and limited strength.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .motifs26 import patterns
from .parts import description,OPS
from .universal_structure import roles


def track(line,n=21):
    points,arc=geo.station(line,1.)
    if len(points)<2 or arc[-1]<1:
        return None
    s=np.linspace(0,arc[-1],n)
    return np.stack([np.interp(s,arc,v) for v in points.T],1).astype('f')


@lru_cache(16384)
def terminal(q):
    x=pm.shape(q)[-1]
    v=geo.unit(x[4]-x[0])
    length=(x-x[0])@v
    return v,float(length.max()),np.array([np.ptp(x[:,0]),np.ptp(x[:,1])])


def end_piece(c,line):
    along,height,_=terminal(c)
    endpoint=(line-line[0])@along
    span=endpoint.max()
    if (height<38 or span<height*.56 or span>1.85*height or np.min(endpoint)<-11
            or len(line)<3 or np.linalg.norm(line[0]-pm.shape(c)[-1,0])>26):
        return None
    mid=int(np.argmax(endpoint))
    if mid<2:
        return None
    tail=line[mid:]
    if np.sum(geo.length(np.diff(line[:mid+1],axis=0)))>1.45*span:
        return None
    if np.sum(geo.length(np.diff(tail,axis=0)))>span*1.22:
        return None
    a=track(line[:mid+1],12)
    if a is None:
        return None
    b=track(tail,9)
    if b is None:
        b=np.repeat(a[-1:],9,0)
    # Canonical coordinates normal to the long, uninterrupted segment.
    u=np.array([along[1],-along[0]])
    rot=np.column_stack([u,along])
    return (np.vstack([a,b[1:]])-a[0])@rot/span,rot,float(span)


def terminal_bend(c,lines,style):
    # A repeated final movement is reliable only when both its nominal
    # neighbours and its isolation from the preceding ink are consistent.
    part=end_piece(c,lines[-1])
    if part is None or not style.online:
        return lines
    src,frame,length=part
    traces=[]
    k=len(pm.shape(c))
    for ex in style.examples:
        r=ex.label
        m=len(pm.shape(r))
        strength=max([w for w,i,j,n in patterns(c,r) if i+n==k and j+n==m] or [0.])
        if strength<1.65:
            continue
        other=end_piece(r,ex.lines[-1])
        if other is not None and (frame[:,1]@other[1][:,1])>.93:
            traces.append(other[0])
    if len(traces)<3:
        return lines
    v=np.stack(traces)
    # Robust mean shape. Fix the start and the axial depth of the original
    # stroke. Separate longitudinal movement from the return at the extremum.
    middle=np.median(v,0)
    spread=np.linalg.norm(v[:,-1]-middle[-1],axis=1)
    use=spread<=max(.22,float(np.median(spread)*1.35))
    if use.sum()<2:
        return lines
    consensus=np.mean(v[use],0)
    trust=min(.86,.43+.09*len(traces))*np.clip(1.12-np.median(spread),.35,1.)
    shift=consensus-src
    change=np.linalg.norm(shift,axis=1)
    shift*=np.minimum(1.,.40/change.clip(.001))[:,None]
    ease=np.r_[np.linspace(.0,.72,12),np.linspace(.77,1,8)]
    moved=src+trust*ease[:,None]*shift
    return lines[:-1]+[(moved@frame.T*length+lines[-1][0]).astype('f')]


def frame(c,seq,style):
    """Infer frame width and tilt from like-shaped enclosures in the input."""
    op,names,idx=roles(c)
    if op not in ('⿴','⿵','⿶','⿷') or not names or len(idx)<3:
        return seq
    ratios=[]
    slope=[]
    for e in style.examples:
        o,n,g=roles(e.label)
        if o!=op or not n or n[0]!=names[0]:
            continue
        if e.lines is None:
            y,x=np.nonzero(e.image>58)
            if not len(x):
                continue
            p=(np.column_stack([x,y])-23.5)*2
        else:
            p=np.vstack(e.lines)
            v=e.lines[0][-1]-e.lines[0][0]
            if v[1]>32 and abs(v[0]/v[1])<.39:
                slope.append(v[0]/v[1])
        w,h=np.ptp(p,axis=0)
        if w>15 and h>20:
            ratios.append(np.log(w/h))
    if len(ratios)<3:
        return seq
    width,height=np.ptp(np.vstack(seq),axis=0)
    if min(width,height)<12:
        return seq
    target=np.exp(np.median(ratios))
    sx=np.clip((height*target/width)**.68,.82,1.22)
    dy=0.
    v=seq[0][-1]-seq[0][0]
    if len(slope)>=3 and v[1]>32 and abs(v[0]/v[1])<.39:
        dy=np.clip((float(np.median(slope))-v[0]/v[1])*.57,-.09,.09)
    return geo.center([s@np.float32([[sx,0],[dy,1]]) for s in seq],72.)


@lru_cache(16000)
def suffix(c):
    q=pm.shape(c)
    op,seq=description(c)
    if not op or op[0] not in OPS or len(seq)!=len(q) or not seq[-1]:
        return None
    pick=[i for i,slot in enumerate(seq) if slot and slot[0]==seq[-1][0]]
    if len(pick)<2 or len(pick)>=len(seq) or pick[0]+len(pick)!=len(seq):
        return None
    area=q[pick].reshape(-1,2)
    span=np.ptp(area,axis=0)
    if min(span)<11 or max(span)>48 or len(pick)>6:
        return None
    return pick[0],len(pick),(area.min(0)+area.max(0))/2,span


def region(c,seq):
    # Require an isolated suffix, entirely within the expected part box.
    info=suffix(c)
    if info is None or len(seq)<2:
        return None
    start,n,centre,span=info
    if seq[-1][0].shape!=(2,):
        return None
    groups=[]
    for i in range(1,min(n+1,len(seq))):
        p=np.vstack(seq[-i:])
        lower=p.min(0)
        upper=p.max(0)
        wh=upper-lower
        xy=(lower+upper)/2
        if min(wh)<5 or max(wh)>58 or np.max(wh/(span+4))>2.3:
            continue
        penalty=geo.length((xy-centre)/span)+.4*geo.length(np.log((wh+5)/(span+5)))
        if np.linalg.norm(xy-centre)>21:
            continue
        groups.append((penalty,i,xy,wh))
    if not groups:
        return None
    _,n,pos,size=min(groups,key=lambda t:t[0])
    return n,pos,size,(pos-centre)/span,size/span
