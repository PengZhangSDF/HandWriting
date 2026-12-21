# SPDX-License-Identifier: AGPL-3.0-only
"""Spatial and temporal evidence along individual pen contacts.

A nominal stroke locates a neighbourhood of the moving pen. Sample the real
path there at several distances, stopping at recorded lifts even at crossings.
For the outside two boundaries we know the true beginning and end of ink,
regardless of recognition, stroke order, or distance from the nominal glyph.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from handwriting.pen import pen_model as pm
from .anchors26 import design

# Each site uses actual directions, contact geometry, and both adjacent ends.
TAPS=(2,6,10)
SIDE=(6.,15.,30.)


def trajectory(c,p):
    q=torch.as_tensor(pm.shape(c),device=p.device)
    n=len(q)
    pos=q[:,TAPS].reshape(-1,2)
    axis=F.normalize(torch.gradient(q,dim=1)[0],dim=2)[:,TAPS].reshape(-1,2)
    arc=F.pad((q[:,1:]-q[:,:-1]).norm(dim=2),(1,0)).flatten().cumsum(0)
    where=(arc/arc[-1].clamp_min(.5)).view(n,-1)[:,TAPS].flatten()
    b=len(p)
    xy=p[:,:,:2]
    t=p[:,:,2]
    start=(t!=0)&F.pad(t[:,:-1]<0,(1,0),value=True)
    stop=t<0
    step=(xy.roll(-1,1)-xy)*(t>0)[:,:,None]
    span=step.norm(dim=2)
    vec=F.normalize(step,dim=2)
    after=span.cumsum(1).contiguous()
    before=after-span
    total=after[:,-1:].clamp_min(.1)
    # Projection to a real pen-down edge. For a singleton use its sole point.
    d2=pos.square().sum(1)[None,:,None]+xy.square().sum(2)[:,None]-2*(pos@xy.transpose(1,2))
    a=pos@vec.transpose(1,2)-(xy*vec).sum(-1)[:,None]
    m=a.clamp_min(0).minimum(span[:,None])
    distance=(d2-m*(2*a-m)).clamp_min(.01).sqrt()
    angle=axis@vec.transpose(1,2)
    relative=(before[:,None]+m)/total[:,None]-where[None,:,None]
    cost=distance+4.8*(1-angle)+30*(relative.abs()-.055).relu()
    cost.masked_fill_(t[:,None]==0,1.e4)
    score,i=cost.min(2)
    i=i.reshape(b,n,3)
    time=before.gather(1,i.flatten(1))+m.gather(2,i.flatten(1)[...,None]).squeeze(-1)
    time=time.reshape(b,n,3)
    # Anchor the first attack and terminal gesture even for a long atypical hook.
    i[:,0,0]=0
    time[:,0,0]=0
    i[:,-1,-1]=(t!=0).sum(1).sub(1).clamp_min(0)
    time[:,-1,-1]=after[:,-1]
    i=i.flatten(1)
    s=time.flatten(1)
    ids=torch.arange(t.shape[1],device=t.device)[None]
    head=(ids*start).cummax(1).values.gather(1,i)
    tail=torch.where(stop,ids,t.shape[1]-1).flip(1).cummin(1).values.flip(1).gather(1,i)
    low=before.gather(1,head)
    high=after.gather(1,tail)
    def pull(values,idx):
        return values.gather(1,idx[...,None].expand(-1,-1,2))
    def sample(clock):
        # Edge selection is bounded by this contact. Never step into air.
        j=torch.searchsorted(after,clock.contiguous()).maximum(head).minimum(tail)
        d=(clock-before.gather(1,j)).clamp_min(0).minimum(span.gather(1,j))
        return pull(xy,j)+d[...,None]*pull(vec,j)
    ref=sample(s)
    site=[ref/36,((ref-pos[None])/18).clamp(-2,2),s[:,:,None]/total[:,:,None],
          torch.exp(-score[:,:,None]/9)]
    for sign,u,boundary in [(-1,low,head),(1,high,tail)]:
        extent=((u-s)*sign).clamp_min(0)
        end=pull(xy,boundary)
        site.extend([end/36,torch.exp(-extent[:,:,None]/12),
                     torch.log1p(extent[:,:,None])/5])
        previous=ref
        last=0.
        for radius in SIDE:
            point=sample(s+sign*extent.clamp_max(radius))
            site.append((point-previous)*sign/(radius-last))
            last=radius
            previous=point
    v=torch.cat(site,2).view(b,n,-1)
    # Ordered joins between adjacent sites, plus exact predecessor/successor
    # endpoint offsets. A detached dot remains distinct from a continuous hook.
    h=head.view(b,n,3)
    entry=pull(xy,head).reshape(b,n,3,2)
    exit_=pull(xy,tail).reshape(b,n,3,2)
    conn=(h[:,1:,0]==h[:,:-1,2])&(time[:,1:,0]>=time[:,:-1,2])
    inside=(h[:,:,0]==h[:,:,2])
    gap=(entry[:,1:,0]-exit_[:,:-1,2])/36
    u=torch.stack([inside,F.pad(conn,(0,1)),F.pad(conn,(1,0))],2).float()
    return torch.cat([v,u,F.pad(gap,(0,0,0,1)),F.pad(gap,(0,0,1,0))],2)

F_DIM=85


def standard(c,y):
    mu=y.mean(0)
    sd=y.std(0,unbiased=False).clamp_min(.095)
    nominal=torch.as_tensor(design(c),device=y.device)
    z=((y-mu)/sd).clamp(-3.95,3.95)
    return torch.cat([nominal,mu,sd],1),z
