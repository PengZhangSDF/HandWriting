# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer spatial ratios and recurring terminal gestures between characters.

Keep every original pen contact. Only bounded displacements of the chosen
public trajectories are allowed. The evidence must cover several other
letters, with the same decomposition role and order for a suffix.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from . import geometry as geo
from .refine26 import frame,region,suffix,track,patterns,terminal_bend,roles
from .parts import description,parse


@lru_cache(16000)
def leaf(c):
    if not suffix(c):
        return ''
    op,index=description(c)
    branch=parse(op)[1:][index[-1][0]]
    return branch if isinstance(branch,str) and branch not in '？?' else ''


def rescale(curve,delta,count):
    # 'delta' expresses bounded shifts at stations. Interpolate the shifts,
    # so a sharp corner or a brief return in the original remains present.
    arc=np.r_[0,np.cumsum(geo.length(np.diff(curve,axis=0)))]
    stations=np.linspace(0,arc[-1],count)
    if arc[-1]<1:
        return curve
    return (curve+np.stack([np.interp(arc,stations,x) for x in delta.T],1)).astype('f')


def match_return(line,refs,middle,span,amount):
    y=track(line)
    if y is None or len(refs)<3:
        return line
    ref=(y-middle)/span
    stack=np.stack(refs)
    dist=np.sqrt(np.square(ref-stack).sum(2).mean(1))
    # Similar contact duration alone does not justify reshaping a backwards
    # stroke. Match actual turns as well as their location within the part.
    good=dist<.39
    if good.sum()<3:
        return line
    goal=np.median(stack[good],0)
    gap=(goal-ref)*span
    gap*=np.minimum(1.,4.5/geo.length(gap).clip(.01))[:,None]
    adjusted=rescale(line,gap*amount,len(ref))
    def size(p):
        return geo.length(np.diff(p,axis=0)).sum()
    if not .79*size(line)<size(adjusted)<1.22*size(line):
        return line
    return adjusted


def finish_piece(c,seq,style,amount=.78,reshape=.58):
    if not style.online or not leaf(c):
        return seq
    data=region(c,seq)
    if data is None:
        return seq
    start,n,center,span=suffix(c)
    count,pos,wh,rel,ratio=data
    estimates=[]
    same=[]
    for e in style.examples:
        r=e.label
        if leaf(c)!=leaf(r):
            continue
        other=suffix(r)
        if n!=other[1]:
            continue
        if not any(w>1.1 and a<=start and b<=other[0] and a+k==start+n and b+k==sum(other[:2])
                   for w,a,b,k in patterns(c,r)):
            continue
        p=region(r,e.lines)
        if p is None:
            continue
        m,middle,width,disp,scale=p
        # Absolute occupied area mitigates the large difference between font
        # dimensions of the same component in several composition roles.
        aim=width*(span/other[3])**.22
        estimates.append(np.r_[disp,aim])
        if m==count:
            same.append((e.lines[-m:],middle,width))
    if len(estimates)<3:
        return seq
    med=np.median(estimates,0)
    target=med[2:]
    shift=((med[:2]-rel)*span*amount).clip(-5.4,5.4)
    scale=((target/wh)**amount).clip(.70,1.24)
    # Shifting upwards or growing across a visible gap to a previous
    # horizontal could close it. Limit movement to half that free space.
    front=np.vstack(seq[-count:])
    rest=np.vstack(seq[:-count])
    for axis in range(2):
        other=1-axis
        low,high=front.min(0),front.max(0)
        proj=rest[(rest[:,other]>=low[other]-1)&(rest[:,other]<=high[other]+1),axis]
        prior=proj[proj<low[axis]]
        if not len(prior) or np.any((proj>=low[axis])&(proj<=high[axis])):
            continue
        space=low[axis]-prior.max()
        pull=.5*wh[axis]*(scale[axis]-1)
        if space>1.4 and shift[axis]-pull<-space*.55:
            shift[axis]=min(4.,pull-space*.55)
            scale[axis]=min(scale[axis],1+2*(shift[axis]+space*.55)/wh[axis])
    piece=[]
    for i,line in enumerate(seq[-count:]):
        refs=[]
        if reshape:
            for group,middle,width in same:
                p=track(group[i])
                if p is not None:
                    refs.append((p-middle)/width)
            line=match_return(line,refs,pos,wh,reshape)
        piece.append(((line-pos)*scale+pos+shift).astype('f'))
    return geo.center(seq[:-count]+piece,72.)


def long_axis(s,axis,forward=True):
    if not forward:
        s=s[::-1]
    diff=s[-1]-s[0]
    n=diff[axis]
    if n<26 or abs(diff[1-axis])>.52*n or geo.length(np.diff(s,axis=0)).sum()>1.28*n:
        return None
    return np.vstack([s[0],s[-1]])


def adjust_walls(c,seq,style,amount=.72):
    op,names,idx=roles(c)
    if not style.online or op not in ('⿴','⿵','⿶','⿷') or not names or len(seq)<2:
        return seq
    samples=[]
    for e in style.examples:
        o,n,g=roles(e.label)
        if o==op and n and n[0]==names[0] and len(e.lines)>1:
            samples.append(e.lines)
    if len(samples)<3:
        return seq
    out=list(seq)
    span=np.ptp(np.vstack(seq),axis=0).clip(10)
    for contact,axis in [(0,1),(-1,0)]:
        current=long_axis(seq[contact],axis)
        if current is None:
            continue
        records=[]
        for ex in samples:
            v=long_axis(ex[contact],axis)
            if v is not None:
                records.append(v/np.ptp(np.vstack(ex),axis=0).clip(10))
        if len(records)<3:
            continue
        new=np.median(records,0)*span
        shift=((new-current)*amount).clip(-6,6)
        shift[:,1-axis]*=.63
        out[contact]=rescale(seq[contact],shift,2)
    return geo.center(out,72.)


def adjust(c,style,seq,amount=.78,reshape=.58):
    lines=frame(c,seq,style)
    lines=adjust_walls(c,lines,style)
    lines=finish_piece(c,lines,style,amount,reshape)
    terminal=terminal_bend(c,lines,style)
    if terminal is not lines:
        lines=geo.center(terminal,72.)
        lines[-1]=geo.smooth_line(lines[-1],.15,1.3)
    return lines
