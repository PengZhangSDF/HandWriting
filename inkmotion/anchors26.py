# SPDX-License-Identifier: AGPL-3.0-only
"""Trace-to-stroke alignment used by the shared local predictor.

An occurrence is a soft match of a nominal stroke to a piece of the input
trace. A crossing can look like a continuous stroke on paper. The two
contacts either side of it are therefore compared using their measured
stroke IDs as well as proximity, never by painting a line through air.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .universal_structure import roles
from .universal_stroke_context import layout

D=32
ARCS=[0,3,7,11]
FLOOR=[.11,.14,.14,.14,.08,.08,.09,.09,.08,.08,.08,.08,.08,.08,.08,.08]+[.08]*16


@lru_cache(12000)
def design(c):
    q=pm.shape(c)
    r=layout(c)[1]
    op,_,g=roles(c)
    flags=np.eye(5,dtype='f')[['⿰','⿱','⿴','⿸',''].index(op if op in ('⿰','⿱','⿴','⿸') else '')]
    n=len(q)
    first=np.r_[True,g[1:]!=g[:-1]]
    last=np.r_[g[:-1]!=g[1:],True]
    delta=q[:,-1]-q[:,0]
    arc=geo.length(np.diff(q,axis=1)).sum(1)
    straight=geo.length(delta)/np.maximum(1.,arc)
    attrs=np.column_stack([r,np.repeat(flags[None],n,0),arc/72,straight,first,last])
    before=np.vstack([np.zeros_like(r[:1]),r[:-1]])[:,:12]
    after=np.vstack([r[1:],np.zeros_like(r[:1])])[:,:12]
    return np.column_stack([attrs,before,after]).astype('f')


def actual(c,p):
    """[sample, nominal stroke, observations]. No input defaults to a lift."""
    q=torch.as_tensor(pm.shape(c),device=p.device)
    axis=F.normalize(torch.gradient(q,dim=1)[0],dim=2)
    n,k=q.shape[:2]
    u=q.flatten(0,1)
    a=axis.flatten(0,1)
    # Soft temporal tie-breaker for repeated horizontal strokes at nearby heights.
    sizes=(q[:,1:]-q[:,:-1]).norm(dim=2)
    along=F.pad(sizes,(1,0)).flatten().cumsum(0)
    where=along/along[-1].clamp_min(1)
    out=[]
    for z in p.split(128):
        xy=z[:,:,:2]
        state=z[:,:,2]
        v=(xy.roll(-1,1)-xy)*(state>0)[...,None]
        length=v.norm(dim=2)
        prior=length.cumsum(1)-length
        total=length.sum(1,keepdim=True).clamp_min(1.)
        unit=F.normalize(v,dim=2)
        delta=torch.bmm(u[None].expand(len(z),-1,-1),xy.transpose(1,2))
        dx=u.square().sum(1)[None,:,None]+xy.square().sum(2)[:,None]-2*delta
        proj=u@unit.transpose(1,2)-(xy*unit).sum(-1)[:,None]
        m=proj.clamp_min(0).minimum(length[:,None,:])
        real=(dx-m*(2*proj-m)).clamp_min(.001).sqrt()
        orient=a@unit.transpose(1,2)
        cost=real+4.5*(1-orient)
        cost.masked_fill_(state[:,None,:]==0,1.e4)
        min_cost,raw=cost.min(2)
        support=torch.sigmoid((9.2-min_cost.reshape(-1,n,k))/2.1)
        number=F.pad((state[:,:-1]<0).long().cumsum(1),(1,0))
        ids=number.gather(1,raw).view(-1,n,k)
        base=raw.reshape(-1,n,k)
        core=slice(2,-2)
        def same(gap):
            if gap>=n:
                return support.new_zeros(len(z),n)
            ok=(ids[:,:-gap,core,None]==ids[:,gap:,None,core])&(
                base[:,:-gap,core,None]<=base[:,gap:,None,core])
            mass=support[:,:-gap,core,None]*support[:,gap:,None,core]
            score=(ok*mass).sum((2,3))/(mass.sum((2,3))+.5)
            return F.pad(score,(0,gap))
        clock=(prior[:,None]+m)/total[:,None]
        timed=cost+((clock-where[None,:,None]).abs()-.08).relu()*22.
        # Lift endpoints with no following stroke have a zero tangent. Retain
        # them as potential dots but prefer the incident segment otherwise.
        idx=timed.argmin(2)
        def get(source):
            return source.gather(2,idx[:,:,None]).view(-1,n,k)
        def gather(source):
            return source.gather(1,idx[...,None].expand(-1,-1,2)).reshape(-1,n,k,2)
        direct=gather(unit)
        hit=gather(xy)+get(m)[...,None]*direct
        time=get(clock)
        id2=number.gather(1,idx).view(-1,n,k)
        at_start=(state!=0)&F.pad(state[:,:-1]<0,(1,0),value=True)
        start=(prior*at_start).cummax(1).values
        end=(torch.where(state<0,prior,total)).flip(1).cummin(1).values.flip(1)
        entry=(time[:,:,1]*total-start.gather(1,idx[:,1::k])).clamp_min(0)
        exit_=(end.gather(1,idx[:,k-2::k])-time[:,:,-2]*total).clamp_min(0)
        u0=direct[:,:,2:5].mean(2)
        u1=direct[:,:,-5:-2].mean(2)
        avg=direct[:,:,2:-2].mean(2)
        chord=(hit[:,:,-2]-hit[:,:,1])
        spread=chord.norm(dim=2)/36
        contact=(id2[:,:,2]==id2[:,:,-3]).float()
        features=torch.stack([support.mean(2),same(1),same(2),contact,
              (entry/-10).exp(),(exit_/-10).exp(),time.mean(2),spread,
              u0[:,:,0],u0[:,:,1],u1[:,:,0],u1[:,:,1],avg[:,:,0],avg[:,:,1],
              chord[:,:,0]/36,chord[:,:,1]/36],2)
        displacement=(hit[:,:,ARCS]-q[None,:,ARCS])/18
        dirs=direct[:,:,ARCS]
        out.append(torch.cat([features,displacement.flatten(2),dirs.flatten(2)],2))
    return torch.cat(out)


def standard(c,v):
    mu=v.mean(0)
    sd=v.std(0,unbiased=False).maximum(v.new_tensor(FLOOR))
    x=torch.as_tensor(design(c),device=v.device)
    return torch.cat([x,mu,sd],1),mu,sd
