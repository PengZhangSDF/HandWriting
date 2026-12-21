# SPDX-License-Identifier: AGPL-3.0-only
"""Time-ordered pen passages across nominal stroke boundaries.

The centres of two consecutive slots define an interval in actual writing
order. The geometry and duration of intervening ink, endpoint locations,
reversals and lift count in that interval are independent of any crossing
in the rendered image. Train and inference share the exact same measurement.
"""
from __future__ import annotations
from functools import lru_cache
import torch
import torch.nn.functional as F
import numpy as np
from handwriting.pen import pen_model as pm
from .analogy26 import kin
from .geometry import length,unit

BINS=8
WIDTH=12+BINS*8


@lru_cache(12000)
def guides(c):
    q=pm.shape(c)
    n=len(q)
    # Stroke centres may be written in a different order than the printed
    # model. Subdivide the total arc monotonically, using only the slots for
    # the central time estimates, never the position of any query handwriting.
    size=length(np.diff(q,axis=1)).sum(1).clip(2.)
    clock=(np.cumsum(size)-size*.5)/size.sum()
    left=np.concatenate([q[:1,0:1].repeat(12,axis=1),q])
    right=np.concatenate([q,q[-1:,-1:].repeat(12,axis=1)])
    ux,uy=left[:,-1]-left[:,0],right[:,-1]-right[:,0]
    gap=right[:,0]-left[:,-1]
    dl=length(np.diff(left,axis=1)).sum(1)
    dr=length(np.diff(right,axis=1)).sum(1)
    u=unit(left[:,-1]-left[:,6])
    v=unit(right[:,5]-right[:,0])
    ids=kin(c)[:,:2].astype('i')
    # An identifier is only used to detect equality of two standard regions.
    code=np.concatenate([np.pad(ids,((1,0),(0,0))),np.pad(ids,((0,1),(0,0)))],1)
    t=np.arange(n+1)
    shape=np.column_stack([u*1.32,v*1.32,unit(ux)*.66,unit(uy)*.66,
            gap/37,unit(gap)*.38,np.log((dl+10)/42)*.59,np.log((dr+10)/42)*.59,
            left[:,-1]/50,right[:,0]/50,left[:,6]/55,right[:,6]/55,
            t/n,(t==0)*2.3,(t==n)*2.3,(t==1)*.32,(t==n-1)*.32,
            (ux/60),(uy/60),np.full(n+1,np.log1p(n)*.40)]).astype('f')
    return clock.astype('f'),code,shape


def measure(c,p,centre):
    # Centres are projected to the pen path in fragments26. Use a small
    # nominal prior to resolve simultaneously covered or missing strokes.
    start,code,features=guides(c)
    prior=p.new_tensor(start)
    b,n=centre.shape
    inside=.73*centre.sort(1).values+.27*prior
    begin=F.pad(inside,(1,0))
    end=F.pad(inside,(0,1),value=1.)
    xy=p[:,:,:2]
    state=p[:,:,2]
    vec=(xy.roll(-1,1)-xy)*(state>0)[...,None]
    d=vec.norm(dim=2)
    unit_=F.normalize(vec,dim=2)
    stop=d.cumsum(1)
    before=stop-d
    total=stop[:,-1:]
    a,z=begin*total,end*total
    width=z-a
    # Sample all along visible ink, with separate treatment at the ends.
    u=(torch.arange(BINS,device=p.device)+.5)/BINS
    clock=a[...,None]+width[...,None]*u
    clock=torch.cat([a[...,None],clock,z[...,None]],2).flatten(1).contiguous()
    raw=torch.searchsorted(stop,clock,right=True)
    last=(state!=0).sum(1,keepdim=True).sub(1).clamp_min(0)
    ix=raw.minimum(last)
    def fetch(source,index):
        return source.gather(1,index[...,None].expand(-1,-1,2))
    step=(clock-before.gather(1,ix)).clamp_min(0).minimum(d.gather(1,ix))
    v=fetch(unit_,ix)
    pos=fetch(xy,ix)+step[...,None]*v
    contact=F.pad((state[:,:-1]<0).int().cumsum(1),(1,0))
    number=contact.gather(1,ix).view(b,n+1,-1)
    nn=(number[:,:,-1]-number[:,:,0]).float()
    i=ix.view(b,n+1,-1)[:,:,0]
    j=ix.view(b,n+1,-1)[:,:,-1]
    t=torch.arange(p.shape[1],device=p.device)
    lastpt=torch.where(state<0,t[None],p.shape[1]-1).flip(1).cummin(1).values.flip(1).gather(1,i)
    hit=lastpt<j
    # First departure, next arrival and distance through air.
    leave=fetch(xy,lastpt)
    enter=fetch(xy,(lastpt+1).clamp_max(p.size(1)-1))
    x=pos.view(b,n+1,-1,2)
    mid=.5*(x[:,:,0]+x[:,:,-1])
    rel=((stop.gather(1,lastpt)-a)/width.clamp_min(.1)).clamp(0,1)
    direct=(x[:,:,-1]-x[:,:,0])
    jumps=torch.cat([nn[:,:,None],hit[:,:,None],(rel*hit)[:,:,None],width[:,:,None]/42,
                (leave-mid)*hit[:,:,None]/24,(enter-mid)*hit[:,:,None]/24,
                mid/36,direct/42],2)
    q=x[:,:,1:-1]
    r=v.view(b,n+1,-1,2)[:,:,1:-1]
    touched=(number[:,:,1:-1]!=number[:,:,:-2])|(number[:,:,1:-1]!=number[:,:,2:])
    offset=(q-mid[:,:,None])/width.clamp_min(14)[:,:,None,None]
    progress=number[:,:,1:-1]-number[:,:,:1]
    seq=torch.cat([q/36,r,offset,touched[:,:,:,None],progress[:,:,:,None]],3)
    out=torch.cat([jumps,seq.flatten(2)],2)
    assert out.size(2)==WIDTH
    return out


def describe(c,values):
    mean=values.mean(0)
    sd=values.std(0,unbiased=False).clamp_min(.070)
    return torch.cat([mean,sd],1)


def norm(values,params):
    mu,sd=params.chunk(2,-1)
    return ((values-mu)/sd).clamp(-3.95,3.95)
