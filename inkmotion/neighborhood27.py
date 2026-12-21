# SPDX-License-Identifier: AGPL-3.0-only
"""Evidence from structurally corresponding groups in the support set.

A component inside another character can be sampled as directional evidence,
including its pen lifts. It is never returned as an entire target letter.
Small embedded groups are normalized before comparing local pen motion.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
import torch
import torch.nn.functional as F
import numpy as np
from .motifs26 import patterns
from .analogy26 import kin
from .warp26 import annotations
from .universal_path import stations


@lru_cache(384)
def relatives(c,letters):
    if c in letters:raise ValueError('Same-character support')
    base=kin(c)[:,:2].astype('i')
    n=len(base)
    found=defaultdict(list)
    for r in letters:
        src=kin(r)[:,:2].astype('i')
        m=len(src)
        seen=list(patterns(c,r))
        common=((base[:,None,0]==src[None,:,1])|
                (base[:,None,1]==src[None,:,0])|
                ((base[:,None,1]==src[None,:,1])&(src[None,:,1]!=0)))
        for a,b in zip(*np.nonzero(common),strict=True):
            if a and b and common[a-1,b-1]:continue
            k=1
            while a+k<n and b+k<m and common[a+k,b+k]:k+=1
            if k<2:continue
            d=kin(c)[a:a+k,8:14].reshape(k,3,2)
            t=kin(r)[b:b+k,8:14].reshape(k,3,2)
            if np.mean((d*t).sum(2))<.55:continue
            seen.append((1.26+.52*(k-2)+.35*(a==b==0)+.52*(a+k==n and b+k==m),int(a),int(b),k))
        for score,a,b,k in seen:
            if score<.82:continue
            same=bool(np.diag(common[a:a+k,b:b+k]).all())
            if not same and k<=2 and score<1.25:continue
            key=(a,a+k)
            value=(float(score),r,int(b),int(b+k),same)
            found[key].append(value)
    groups=[]
    for (a,e),hits in found.items():
        options=[]
        for v in sorted(hits,reverse=True):
            if not any(v[1]==p[1] for p in options):options.append(v)
        best=options[0][0]
        score=(best+.39*sum(min(2.,p[0]) for p in options[1:5]))
        if len(options)==1 and not options[0][-1] and (best<1.65 or e-a<3):continue
        groups.append((score,a,e,tuple(options[:7])))
    chosen=[]
    for row in sorted(groups,reverse=True):
        s,a,b,opt=row
        def unique(x):
            _,l,r,_=x
            return max(0,min(r,b)-max(l,a))<.76*min(b-a,r-l)
        if all(unique(x) for x in chosen):chosen.append(row)
    return tuple(chosen[:5])


def selection(p,first,last):
    b,m=p.shape[:2]
    count=(last-first+1).clamp(1,m)
    order=torch.arange(m,device=p.device)[None]
    pos=(first[:,None]+order).clamp(0,m-1)
    part=p.gather(1,pos[...,None].expand(-1,-1,3))
    valid=order<count[:,None]
    part=part*valid[...,None]
    part[torch.arange(b,device=p.device),count-1,2]=-1
    return part


def movement(p):
    xy,valid,enter,exit_,length,u,v,arc,left,right,part,time,total=annotations(p)
    lo=xy.masked_fill(~valid[...,None],100.).amin(1)
    hi=xy.masked_fill(~valid[...,None],-100.).amax(1)
    span=(hi-lo)
    mid=(hi+lo)*.5
    count=exit_.sum(1)
    # Combine directional arc samples with the course from the first to
    # the last extremum. Retain evidence if a tiny trailing stroke is skipped.
    pos,ids,t,_=stations(p,42)
    idx=torch.searchsorted(arc+length,t.contiguous(),right=True).clamp_max(p.size(1)-1)
    axis=u.gather(1,idx[...,None].expand(-1,-1,2))
    size=(span*.71+span.amax(1,keepdim=True)*.29).clamp_min(9.)
    direction=F.normalize(axis/size[:,None],dim=2)
    location=(pos-mid[:,None])/size[:,None]
    cal=3*direction
    ref=torch.cat([location*6.,cal*.56,ids[...,None]*1.27],2)
    tip=xy[torch.arange(len(xy),device=p.device),valid.sum(1)-1]
    endpoints=torch.stack([xy[:,0],tip],1)
    limit=(endpoints-mid[:,None])/size[:,None]
    duration=total[:,0]/(span.norm(dim=1)+3.)
    inward=(u*v).sum(2)
    turns=torch.stack([((inward<-.68)&valid).float().sum(1),
                       ((inward<-.17)&valid).float().sum(1),count,duration],1)
    return ref,limit,turns,span,mid


def agreement(raw,key):
    x,a,z,q,where=raw
    y,b,w,r,there=key
    distance=torch.cdist(x,y)
    n=x.size(1)
    time=(torch.arange(n,device=x.device)[None]-torch.arange(n,device=x.device)[:,None]).abs()
    d=distance+.093*time[None]
    cost=.5*(d.amin(1).mean(1)+d.amin(2).mean(1))
    limit=(a-b).norm(dim=2).mean(1)
    turns=((z-w).abs()*z.new_tensor([.20,.13,.52,.24])).sum(1)
    gap=(q+6.).log()-(r+6.).log()
    scale=(gap[:,0]-gap[:,1]).abs()
    return -(.58*cost+.76*limit+.49*turns+.31*scale)


def context(style,c):
    rows=relatives(c,tuple(sorted(style.ranges27)))
    out=[]
    for total,a,b,options in rows:
        group=[]
        for strength,r,s,e,same in options:
            p,y,start,stop,valid=style.ranges27[r]
            lo=start[s:s+1]
            hi=stop[e-1:e]
            useful=valid[s:e].all()&(hi[0]-lo[0]>=3)
            quality=y[s:e,21].mean().clamp(.09,1.)
            src=selection(p[None],lo,hi)
            real=(y[s,14]+y[e-1,15])/2.
            trust=(.52+.48*quality)*(.71+.29*real)*useful
            signal=movement(src)
            weight=trust*min(strength,4.4)
            group.append((weight,signal,y[s:e-1,15],same))
        out.append((total,a,b,group))
    return out


def cues(c,style,paths,measured):
    info=context(style,c)
    y,start,stop,ok=measured
    score=paths.new_zeros(len(paths),4)
    if not info:return score
    for mass,a,b,items in info:
        left=start[:,a]
        right=stop[:,b-1]
        part=selection(paths,left,right)
        actual=movement(part)
        local=paths.new_zeros(len(paths),4)
        pop=0
        for strength,target,contact,same in items:
            match=agreement(actual,target)
            keep=y[:,a:b-1,15]
            same_=(1.-(keep-contact).abs()).mean(1)
            # Suppress a positional comparison when two groups have
            # different sizes or are placed in different structural slots.
            position=-((actual[4]-target[4]).norm(dim=1)+.6*(actual[3]-target[3]).norm(dim=1))/24
            meaning=((target[4]-actual[4].mean(0)).norm()<19.)&((target[3]-actual[3].mean(0)).norm()<21.)
            local+=torch.stack([match,same_,match*(1 if same else .44),position*meaning],1)*strength
            pop=pop+strength
        trust=pop/(pop+.82)
        valid=ok[:,a:b].all(1)&(right>left)
        score+=(local/(pop+.03)-(~valid[:,None])*1.45)*trust
    return score/len(info)**.63
