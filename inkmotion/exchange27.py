# SPDX-License-Identifier: AGPL-3.0-only
"""Propose an intact repeated gesture taken from a *different* input letter.

Only initial and terminal runs are eligible. The remaining body comes
from the public alphabet. Preserve a real pen-up before or after the run.
For an interior join require both gestures to stay down and to agree on
the location of the corner. Never draw a line across a pen-up interval.
"""
from __future__ import annotations
from functools import lru_cache
import torch
import torch.nn.functional as F
from .rhythm27 import matches,partition,median
from .token27 import segments,normalize
from .splice27 import centered,valid_shapes


@lru_cache(768)
def roles(c,refs):
    n=len(median(c))
    tab=matches(c,refs)
    result=[]
    for before in (False,True):
        choices=[]
        for j,items in tab.items():
            a,b=partition(c)[j]
            width=b-a
            if width<2 or width>=n or (a>0 if before else b<n):continue
            rows=[]
            for score,r,i,exact in items:
                lo,hi=partition(r)[i]
                if (lo>0 if before else hi<len(median(r))):continue
                if score>=(.45 if exact else .38):
                    rows.append((score,r,i,exact))
            if len(rows)<2:continue
            agreement=sum(it[0] for it in rows[:3])/min(3,len(rows))
            strength=agreement*(1.+.24*min(4,width-2))
            choices.append((strength,j,rows[:9]))
        if choices:
            _,j,rows=max(choices)
            result.append((before,j,tuple(rows)))
    return tuple(result)


def summary(model,style,c,desc,j,rows):
    seqs=[]
    details=[]
    width=160
    for d,r,t,exact in rows:
        if r==c:raise ValueError('Repeated reference')
        line,values,start,stop,ok=style.ranges27[r]
        seqs.append(line)
        width=max(width,line.size(0))
        details.append((values[t],start[t],stop[t],ok[t],model.table27[r][t],d))
    a,ids,ends,ok,frames,prior=zip(*details,strict=True)
    source=torch.stack([F.pad(q,(0,0,0,width-len(q))) for q in seqs])
    width=source.size(1)
    obs=torch.stack(a)
    starts,stops,ok=map(torch.stack,(ids,ends,ok))
    frames=torch.stack(frames).to(device=obs.device)
    mean,sd=frames.chunk(2,1)
    target,dev=desc['frame'][j].chunk(2,-1)
    prior=obs.new_tensor(prior)
    ok=ok&(stops>starts)&(obs[:,18]>.14)&(obs[:,21]>.12)
    # A positional correction from the population keeps the surrounding
    # white space when the same part occurs at a slightly different scale.
    ratio=((target[2:4]+.14)/(mean[:,2:4]+.14)).clamp(.67,1.45)
    shift=36*(target[:2]-mean[:,:2])
    pivot=obs[:,:2]*36
    # Retain characteristic deviations (left-leaning, broad, short).
    normal=pivot+shift
    point=source[:,:,:2]
    warped=(point-pivot[:,None])*ratio[:,None]+normal[:,None]
    mapped=torch.cat([warped*(source[:,:,2:]!=0),source[:,:,2:]],2)
    return mapped,obs,starts,stops,ok,prior,frames


def combine(public,ends,source,starts,lift,width):
    ar=torch.arange(width,device=public.device)[None]
    cut=ends+lift.long()
    index=(ar+starts[:,None]-cut[:,None])
    left=ar<cut[:,None]
    x=public[:,ar[0].clamp_max(public.size(1)-1)]
    y=source.gather(1,index.clamp(0,source.size(1)-1)[...,None].expand(-1,-1,3))
    out=torch.where(left[...,None],x,y*(index<source.size(1))[...,None])
    return out


def swaps(model,style,c,desc,i,paths,base,index,j,before,rows,needed=100):
    n=len(paths)
    v,start,stop,valid=(desc[k][index,j] for k in ('bank','start','stop','valid'))
    public,obs,first,last,ok,prior,frame=summary(model,style,c,desc,j,rows)
    # Source and target agree whether the run is physically separated
    # from the body. Nominal segment identity is insufficient on its own.
    x,y=torch.meshgrid(torch.arange(n,device=paths.device),torch.arange(len(public),device=paths.device),indexing='ij')
    x,y=x.flatten(),y.flatten()
    bx,by=paths[x],public[y]
    u=stop[x] if before else start[x]
    t=last[y] if before else first[y]
    row=torch.arange(len(x),device=paths.device)
    origin=bx[row,u,:2]
    pick=by[row,t,:2]
    gap=origin-pick
    if before:
        lift=bx[row,u,2]<0
        source_lift=by[row,t,2]<0
        air=bx[row,(u+1).clamp_max(bx.size(1)-1),:2]
        valid_cut=u<(bx[:,:,2]!=0).sum(1)-1
    else:
        lift=bx[row,(u-1).clamp_min(0),2]<0
        source_lift=by[row,(t-1).clamp_min(0),2]<0
        air=bx[row,(u-1).clamp_min(0),:2]
        valid_cut=u>0
    shift=v[x,:2]*36-((obs[y,:2]+desc['frame'][j,:2]-frame[y,:2])*36)
    adhesion=gap.norm(dim=1)
    motion=shift*.24
    moved=motion*lift[:,None]+gap*~lift[:,None]
    by[:,:,:2]+=moved[:,None]*(by[:,:,2:]!=0)
    # The cut is either an existing lift or at the *same* ink position.
    if before:
        out=combine(by,t,bx,(u+lift.long()),lift,paths.size(1))
    else:
        out=combine(bx,u-lift.long(),by,t,lift,paths.size(1))
    size=v[x,2:4]
    scale=(size-obs[y,2:4]).abs().sum(1)
    strength=(v[x,21]*obs[y,21]).clamp_min(.01).sqrt()
    good=valid[x]&ok[y]&valid_cut&(lift==source_lift)&(strength>.16)
    good&=(adhesion<torch.where(lift,37.,11.))&(shift.norm(dim=1)<26.)
    good&=valid_shapes(out)
    # Avoid cutting a partially aligned dot or appending a second copy
    # of a component to a complete letter.
    wanted=(bx[:,:,2]!=0).sum(1)-(stop[x]-start[x])+(last[y]-first[y])
    good&=((out[:,:,2]!=0).sum(1)==wanted)
    mean=desc['frame'][j]
    scale_target=(mean[2:4]*48).norm().clamp_min(10)
    good&=((obs[y,2:4]*48).norm(dim=1)>.31*scale_target)
    good&=((obs[y,2:4]*48).norm(dim=1)<1.83*scale_target)
    risk=(.076+.16*(1-prior[y]).relu()+.043*(1-strength)+.10*scale+
          .064*~lift+.043*adhesion/torch.where(lift,23.,6.))
    order=(base[x]-risk).masked_fill(~good,-1.e5).topk(min(needed,len(x))).indices
    chosen=order[good[order]]
    return centered(out[chosen]),base[x[chosen]],risk[chosen],prior[y[chosen]]


def details(model,style,c,desc):
    refs=tuple(sorted(style.ranges27))
    return [(before,j,rows) for before,j,rows in roles(c,refs)]


def borrow(model,style,c,desc,i,source,base,ids):
    methods=details(model,style,c,desc)
    if not methods:return None
    groups=[]
    for before,j,rows in methods:
        values=swaps(model,style,c,desc,i,source[ids],base[ids],ids,j,before,rows,needed=86)
        if len(values[0]):groups.append(values)
    if not groups:return None
    return tuple(torch.cat(cols) for cols in zip(*groups,strict=True))


def common(model,style,c,desc,values,valid):
    # Agreement of the candidate with the other observations of the
    # same stroke or the same ordered series of strokes. Work in units
    # of each position's natural variability.
    refs=tuple(sorted(style.ranges27))
    items=matches(c,refs)
    bands=[]
    n=desc['n']
    targets=[]
    profiles=[]
    strength=[]
    for j,opt in items.items():
        a,b=partition(c)[j]
        if a==0 and b==n:continue
        entries=[(d,r,k,ok) for d,r,k,ok in opt if d>.30]
        if not entries:continue
        s=sum((z[0]**2.7) for z in entries)
        if s<.15:continue
        for d,r,k,ok in entries[:8]:
            line,m,start,stop,keep=style.ranges27[r]
            bands.append((j,m[k],model.table27[r][k],keep[k]))
            strength.append((d**3.1)*min(1,2.3/s)*(1. if b-a==1 else 1.7))
    if not bands:return dict(pose=values.new_zeros(len(values)),lift=values.new_zeros(len(values)))
    slot,obs,frames,ok=zip(*bands,strict=True)
    pos=torch.tensor(slot,device=values.device)
    y=torch.stack(obs)
    active=torch.stack(ok)
    meta=torch.stack(frames).to(device=y.device)
    ref=normalize(y,meta).clamp(-2.65,2.65)
    q=normalize(values,desc['frame'])[:,pos].clamp(-2.65,2.65)
    weight=y.new_tensor(strength)*active*(.52+.48*y[:,21])
    w=weight*valid[:,pos]
    def avg(x):
        return (w*x).sum(1)/(w.sum(1)+.92).pow(.79)
    def match(a,b):
        k=q[:,:,a:b]
        z=ref[:,a:b]
        return avg((k*z-.20*k.square()).mean(2))
    pose=.48*match(0,14)+.29*match(16,32)+.23*match(32,68)
    lift=match(14,18)
    return dict(pose=pose,lift=lift)
