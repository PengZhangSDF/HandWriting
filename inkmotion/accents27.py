# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer measured line lengths, angles and mark size across compatible roles.

Measurements are normalized first for the ordinary size of that gesture in
each letter. Short marks must be real contacts and have a compatible
direction. A long straight entry may be connected to the following gesture.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from .token27 import median,segments
from .warp26 import annotations
from .contour27 import smooth
from . import geometry as geo


@lru_cache(12000)
def kinds(c):
    q=median(c)
    n=len(q)
    length=geo.length(np.diff(q,axis=1)).sum(1)
    vector=q[:,-1]-q[:,0]
    y=geo.unit(vector)
    straight=geo.length(vector)/(length+.01)
    # Separate the first motion from any small flick at the right tip.
    ahead=geo.unit(q[:,5]-q[:,0])
    out=[]
    for i,line in enumerate(q):
        if straight[i]>.89 and y[i,0]>.92 and length[i]>17:category=0
        elif (straight[i]>.89 and y[i,1]>.92 and length[i]>21):category=1
        elif straight[i]>.86 and y[i,0]>.34 and y[i,1]>.27 and length[i]<28:category=2
        elif straight[i]>.91 and y[i,0]<-.48 and y[i,1]>.34:category=3
        else:continue
        # Direction at the turn after the entry stroke.
        second=ahead[i+1] if i+1<n else y[i]*0
        high=(line.mean(0)[1]<-16)
        out.append((category,i,n,line.mean(0),length[i],y[i],second,high))
    return out


@lru_cache(512)
def roles(c,refs):
    if c in refs:raise ValueError('Same label in observations')
    out=[]
    for kind,i,n,x,d,theta,nxt,top in kinds(c):
        sources=[]
        for r in refs:
            best=None
            for h,j,m,y,l,axis,other,upper in kinds(r):
                if h!=kind:continue
                same_start=(i==0)==(j==0)
                same_end=(i+1==n)==(j+1==m)
                same=bool(i==j==0 or i+1==n and j+1==m)
                distance=np.linalg.norm(y-x)
                disparity=abs(np.log((l+5)/(d+5)))
                turn=np.linalg.norm(nxt-other)
                value=np.exp(-.00097*distance**2-1.68*disparity**2-
                         2.6*(1-axis@theta)-.39*turn**2-.42*(not same_start)-
                         .63*(not same_end)-.14*abs(np.log(n/m)))
                if same:value*=1.55
                if kind==2 and i+1==n and j+1==m:value=max(value,.68*np.exp(-.57*disparity))
                if value>.16 and (best is None or value>best[0]):best=(float(value),r,j,l)
            if best:sources.append(best)
        if len(sources)>=2:
            out.append((kind,i,n,float(d),tuple(sorted(sources,reverse=True)[:12])))
    return tuple(out)


def observed(vals):
    # Axial span, two ends, chord and physical arc length. Gaps excluded.
    w=vals[...,2:4]*48
    a=vals[...,4:6]*36
    z=vals[...,6:8]*36
    d=z-a
    l=vals[...,18:19]*75
    return torch.cat([w,a,z,d,l],-1)


def suggestions(c,style,library,desc):
    """Estimate sizes from recurring observations in *different* letters."""
    info=roles(c,tuple(sorted(style.ranges27)))
    target=desc['frame']
    result=[]
    for kind,i,n,d,options in info:
        rows=[(style.ranges27[r][1][j],style.ranges27[r][-1][j],library[r][j]) for _,r,j,_ in options]
        raw,valid,meta=[torch.stack(z) for z in zip(*rows,strict=True)]
        frame=meta.to(raw.device)
        val=observed(raw)
        ref=observed(frame[:,:68])
        sd=observed(frame[:,68:])
        common=observed(target[i,:68])
        unit=observed(target[i,68:])
        span=val[:,:2]
        chord=val[:,6:8]
        duration=val[:,8]
        lift=raw[:,14:16].prod(1)>.99
        good=valid&(duration>2.)&(duration<98)&(raw[:,21]>.08)
        base=raw.new_tensor([s for s,_,_,_ in options])
        lengths=raw.new_tensor([l for _,_,_,l in options])
        if kind<2:
            main=kind
            cross=1-kind
            good=good&(span[:,main]>10.)&(span[:,cross]<span[:,main]*.65)
            good=good&(chord[:,main]>.16*span[:,main])
            good=good&(duration<2.23*span[:,main]+5.)
        else:
            good=good&lift&(duration<47)
            good&=(chord[:,1]>-5.) & ((chord[:,0] if kind==2 else -chord[:,0])>-4)
        weight=(base**1.61)*good*(.45+.55*raw[:,21].clamp(.0,1.))
        # A large hook and a dot can have the same nominal duration. Use
        # the local population's dispersion and a trimmed absolute measure.
        norm=(weight.sum()+.001)
        expected=common[:2]+(val[:,:2]-ref[:,:2])*((unit[:2]+5)/(sd[:,:2]+5)).clamp(.64,1.42)
        relative=((d+6)/(lengths+6))[:,None].pow(.57).clamp(.7,1.48)
        alternate=val[:,:2]*relative
        scaled=torch.lerp(expected,alternate,.40 if kind<2 else .64)
        anchors=(val[:,2:6]-ref[:,2:6])+common[2:6]
        measure=torch.cat([scaled,anchors,duration[:,None]*relative],1)
        median=measure.sort(0)
        order=weight[median.indices].cumsum(0)
        idx=(order<norm*.5).sum(0).clamp_max(len(weight)-1)
        typical=median.values.gather(0,idx[None])[0]
        avg=(weight[:,None]*measure).sum(0)/norm
        centre=.55*typical+.45*avg
        spread=((measure-centre).abs()*weight[:,None]).sum(0)/norm
        consensus=norm/(norm+1.27)*torch.exp(-.58*spread/(.26*common[:2].amax()+5.))
        consensus*=((good.sum()>=2)&(norm>.13))
        result.append((i,kind,d,centre,consensus))
    return result


def tracing(c,p,proposals,applied=1.,marks=1.):
    # Select only a clear movement along the expected axis. Move its
    # extremum and taper into any continuing stroke that shares this point.
    y,first,last,valid=segments(c,p)
    xy,mask,enter,leave,length,u,v,arc,left,right,part,time,total=annotations(p)
    col=torch.arange(p.size(1),device=p.device)
    delta=torch.zeros_like(xy)
    weight=length*0
    row=torch.arange(len(p),device=p.device)
    ids=sorted({entry[0] for tr in proposals for entry in tr})
    for i in ids:
        collection=[next((e for e in tr if e[0]==i),None) for tr in proposals]
        _,kind,d,_,_=next(e for e in collection if e is not None)
        centre,confidence=[torch.stack([e[t] if e is not None else p.new_zeros(7)
                                    for e in collection]) for t in (3,4)]
        a=first[:,i]
        b=last[:,i]
        wh=y[:,i,2:4]*48.
        low=y[:,i,10:12]*36.
        high=y[:,i,12:14]*36.
        current=(low+high)*.5
        length1=y[:,i,18]*75.
        ok=valid[:,i]&(a<b)&(y[:,i,21]>.06)&(length1>2.)
        inside=(col>=a[:,None])&(col<=b[:,None])&mask
        if kind<2:
            axis=kind
            across=1-kind
            interval=wh[:,axis]
            ok&=(interval>13)&(wh[:,across]<interval*.66)&(length1<2.1*interval)
            ok&=((xy[row,b,axis]-xy[row,a,axis])>.22*interval)
            # A start on the left and an extremum on the right. Locate a
            # real corner, leaving a connector's return free to taper off.
            prog=(xy[:,:,axis]-low[:,axis,None])/interval[:,None].clamp_min(1.)
            lo=xy[:,:,axis].masked_fill(~inside,1.e3).argmin(1)
            hi=xy[:,:,axis].masked_fill(~inside,-1.e3).argmax(1)
            ok&=(lo<hi)&(part[row,lo]==part[row,hi])
            angle=((centre[:,across+4]-centre[:,across+2])-
                     (xy[row,hi,across]-xy[row,lo,across]))
            shift=(centre[:,axis]-interval).clamp(-.38*interval,.42*interval)
            travel=(prog-.5).clamp(-.5,.5)
            travel=torch.where((col>hi[:,None])&inside,travel*prog.clamp(0,1),travel)
            move=torch.zeros_like(xy)
            move[:,:,axis]=(shift*confidence[:,axis])[:,None]*travel
            tilt=angle.clamp(-6,6)*confidence[:,axis]
            move[:,:,across]=.6*tilt[:,None]*travel
        else:
            ok&=enter[row,a]&leave[row,b]&(part[row,a]==part[row,b])&(length1<49.)
            target=(centre[:,6].clamp(3.,54.)+1.)/(length1+1.)
            factor=(target-1.).clamp(-.58,.52)*confidence[:,6]
            # Anchor at the start of an isolated mark, while allowing a
            # small displacement of its centre at the very end.
            origin=.73*xy[row,a]+.27*current
            move=(xy-origin[:,None])*factor[:,None,None]*marks
            bias=centre[:,2:4]-xy[row,a]
            move+=.36*(bias.clamp(-9.,9.)*confidence[:,2:4])[:,None]
        trust=inside*ok[:,None]
        delta+=move*trust[...,None]
        weight+=trust
    return smooth(p,applied*delta/weight.clamp_min(1.)[...,None])
