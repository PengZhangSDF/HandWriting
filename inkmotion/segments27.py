# SPDX-License-Identifier: AGPL-3.0-only
"""Infer ordered nominal pieces while allowing real retraces, skips and lifts.

A standard median is only a guide. Estimate the ordered path locations of
its beginning, middle and end by a monotone sequence fit. Boundaries are
then snapped to actual pen-up gaps or corners. A weak fit is represented
as low evidence. No forced artificial pen-up at a component boundary.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from handwriting.pen import pen_model as pm
from .warp26 import annotations
from .universal_path import stations
from .universal import tensor


def median(c):
    return pm.shape(c).astype('f')


def align(c,p,steps=96):
    # Dynamic program in arc order using compact time stations. A lifted
    # pen has no stations in the air between contacts.
    std=tensor(median(c))
    n,k=std.shape[:2]
    increments=(std[:,1:]-std[:,:-1]).norm(dim=2)
    ink=increments.sum(1)
    starts=ink.cumsum(0)-ink
    ticks=torch.tensor([0,3,6,8,11],device=p.device)
    ideal=std[:,ticks].flatten(0,1)
    guide=F.normalize((std[:,(ticks+2).clamp_max(k-1)]-std[:,(ticks-2).clamp_min(0)]),dim=2).flatten(0,1)
    rel=ticks/(k-1)
    time=((starts[:,None]+ink[:,None]*rel)/ink.sum().clamp_min(1)).flatten()
    count=len(ideal)
    q,ids,clock,total=stations(p,steps)
    xy,ok,enter,leave,length,u,v,arc,left,right,part,phase,size=annotations(p)
    ix=torch.searchsorted(arc+length,clock.contiguous(),right=True).clamp_max(p.size(1)-1)
    d=u.gather(1,ix[...,None].expand(-1,-1,2))
    nearest=(
        q.square().sum(2)[:,None]+ideal.square().sum(1)[None,:,None]-
        2*(ideal@q.transpose(1,2))).clamp_min(.01).sqrt()
    direction=guide@d.transpose(1,2)
    schedule=(torch.arange(steps,device=p.device)+.5)/steps
    diff=(time[:,None]-schedule).abs()
    cost=nearest.clamp_max(27.)+7.15*(1-direction)+27*diff[None]
    # Prefer internal continuity over alignment to a different stroke at
    # the same coordinates. A penalty for waiting permits omitted strokes.
    cont=ids.float()
    t=torch.arange(steps,device=p.device)
    value=cost[:,0]+(t*11./steps)
    rows=[]
    for i in range(1,count):
        barrier=(i%len(ticks)!=0)
        acc=cont*10.+schedule*19. if barrier else schedule[None]*6.
        val,index=torch.cummin(value-acc,1)
        wait=value+(1.38 if barrier else 0.)
        below=F.pad(val[:,:-1],(1,0),value=1.e5)+acc
        predecessor=torch.where(wait<below,t[None],F.pad(index[:,:-1],(1,0)))
        value=torch.minimum(wait,below)+cost[:,i]
        rows.append(predecessor)
    index=(value+11*(1-schedule)).argmin(1)
    sequence=[index]
    for row in rows[::-1]:
        index=row.gather(1,index[:,None])[:,0]
        sequence.append(index)
    path=torch.stack(sequence[::-1],1)
    expense=cost.gather(2,path[...,None])[:,:,0].reshape(len(p),n,len(ticks)).mean(2)
    key=schedule[path].view(len(p),n,-1)
    mid=key[:,:,1:4].mean(2)
    # Real corner evidence and weak drift to the local pen-up gap.
    bend=1-(u*v).sum(2).clamp(-1.,1.)
    bend=bend.masked_fill(~ok,-1.)
    last=ok.sum(1)-1
    sheet=torch.arange(p.size(1),device=p.device)
    cuts=ok&(sheet[None]>0)&(sheet[None]<last[:,None])&~enter
    la=key[:,:-1,-1]
    ra=key[:,1:,0]
    lhs=mid[:,:-1]
    rhs=mid[:,1:]
    canon=.5*(la+ra)
    spread=(rhs-lhs).clamp_min(.025)
    error=(phase[:,None]-canon[...,None]).abs()/spread[...,None]
    # A corner may be the low point of the previous hook. Prefer a matched
    # start of the second stroke inside an uninterrupted return.
    score=error-1.58*leave[:,None]-.39*bend[:,None]
    support=cuts[:,None]&(phase[:,None]>lhs[...,None])&(phase[:,None]<rhs[...,None])
    pt=score.masked_fill(~support,1.e5).argmin(-1)
    hit=support.any(-1)
    point=phase.gather(1,pt)
    boundary=torch.where(hit,point,.5*(la+ra))
    rise=leave.gather(1,pt)&hit
    bounds=F.pad(F.pad(boundary,(1,0)),(0,1),value=1.)
    lifted=F.pad(rise,(1,1),value=True)
    # Locate the actual arc endpoint within each interval as well as its
    # enclosing stroke centre. Fractions computed independently per row.
    quality=((26.-expense)/14).clamp(0,1)
    return bounds,lifted,quality,mid,pt,hit
