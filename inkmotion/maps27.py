# SPDX-License-Identifier: AGPL-3.0-only
"""Ink, directional travel and distinct lift/landing maps on a common grid.

The first 48 channels of every spatial token come from the bitmap alone.
Everything following them is measured on actual pen-down intervals.  A
crossing contributes mass twice but never invents a change of contact.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .features26 import SPLIT, split, digest
from .universal_sources import OUT
from .universal_path import stations
DEST=OUT/'stroke27'
P,K,D=9,8,128
L=P+K+1
S=K*24
V=48


def blocks(x):
    # b,c,12,12 -> b,9,c*16
    return x.reshape(len(x),-1,3,4,3,4).permute(0,2,4,1,3,5).reshape(len(x),P,-1)


def pixels(images):
    x=images.float()
    x=x/x.amax((2,3),keepdim=True).clamp_min(.01)
    z=F.avg_pool2d(x,3,1,1)
    dx=z.roll(1,3)-z.roll(-1,3)
    dy=z.roll(1,2)-z.roll(-1,2)
    scale=(dx.square()+dy.square()).clamp_min(.0001).sqrt()
    u=(dy.square()-dx.square())/scale
    v=(-2*dx*dy)/scale
    # Symmetric orientation (double angle) is visible even from still ink.
    a=torch.cat([x,u,v],1)
    a=F.avg_pool2d(a,5,1,2)
    return blocks(F.avg_pool2d(a,4)*7.)


def weights(q):
    centers=(torch.arange(12,device=q.device)-5.5)*8.
    t=((q[...,None]-centers)/6.2).square().mul(-.5).softmax(-1)
    return (t[:,:,1,:,None]*t[:,:,0,None,:]).flatten(2)


def movements(p):
    xy,state=p[:,:,:2],p[:,:,2]
    inside=state!=0
    enter=inside&F.pad(state[:,:-1]<0,(1,0),value=True)
    exit_=state<0
    edge=(xy.roll(-1,1)-xy)*(state>0)[...,None]
    dist=edge.norm(dim=2)
    after=dist.cumsum(1)
    before=after-dist
    length=after[:,-1:].clamp_min(.1)
    clock=before/length
    left=before-(before*enter).cummax(1).values
    right=torch.where(exit_,before,length).flip(1).cummin(1).values.flip(1)-before
    travel=left+right
    v=F.normalize(edge,dim=2)
    u=F.pad(v[:,:-1],(0,0,1,0))
    bend=(1-(u*v).sum(2)).relu()*inside*~(enter|exit_)
    marks=torch.stack([enter,exit_,bend*.55],1)@weights(xy)
    loc,ids,arc,_=stations(p,S)
    # Piecewise orientation. Never read across a pen lift, even within a bin.
    j=torch.searchsorted(after,arc.contiguous(),right=True).clamp_max(p.size(1)-1)
    move=v.gather(1,j[...,None].expand(-1,-1,2))
    x,y=move.unbind(-1)
    fields=(move.transpose(1,2)@weights(loc))*(length[:,:,None]/(S*16))
    spatial=blocks(torch.cat([fields,marks],1).reshape(-1,5,12,12))
    def bins(a):
        return a.reshape(len(p),K,-1,a.size(-1)).mean(2)
    def near(a):
        return a.gather(1,j)
    d0=(near(left)+arc-near(before)).clamp_min(0)
    d1=(near(right)-arc+near(before)).clamp_min(0)
    turn=near(bend)
    # A short piece or a retrace can disappear from a low-res bitmap.
    f=torch.stack([loc[:,:,0]/36,loc[:,:,1]/36,x,y,x*y,x*x-y*y,
                   (-d0/5).exp(),(-d1/5).exp(),turn,near(travel).clamp_max(240)/120],2)
    local=f.reshape(len(p),K,8,3,10).mean(3).flatten(2)
    phase=(torch.arange(K,device=p.device)+.5)/K
    w=(1-(clock[:,None]-phase[None,:,None]).abs()*K).relu()
    ends=[]
    for m,d in ((enter,v),(exit_,u)):
        mass=m[:,None]*w
        ends.append(torch.cat([mass.sum(2,keepdim=True),mass@xy/36,mass@d],2))
    angles=torch.arange(16,device=p.device)*torch.pi/8
    dirs=torch.stack([angles.cos(),angles.sin()])
    a=(move@dirs).relu()**13
    seqpos=loc.reshape(len(p),K,-1,2)/36
    count=exit_.sum(1,keepdim=True).float()
    other=torch.stack([near(left)/120,near(right)/120,
                       ids/count.clamp_min(1),turn.square(),x.relu()**10,y.relu()**10],2)
    stats=torch.cat([bins(a),*ends,seqpos.mean(2),seqpos.amax(2),seqpos.amin(2),
                 seqpos.std(2,unbiased=False),seqpos[:,:,0],seqpos[:,:,-1],bins(other),bins(move),
                 (length/360)[:,None].expand(-1,K,-1),(count/10)[:,None].expand(-1,K,-1)],2)
    temporal=torch.cat([local,stats],2)
    # Outline in sixteen directions. Count the extent and the mass separately.
    b=xy@dirs/36
    envelope=[b.masked_fill(~mask[:,:,None],-2.).amax(1) for mask in (inside,enter,exit_)]
    avg=loc@dirs/36
    hist=[avg.mean(1),avg.std(1,unbiased=False),a.mean(1),a.mean(1)*length/360]
    dwell=torch.stack([count[:,0]/10,length[:,0]/360,travel.amax(1)/length[:,0],
                       (bend>1).sum(1)/10,(bend>1.8).sum(1)/10,
                       (dist.sum(1)-travel.amax(1))/360,dist.amax(1)/24,
                       ((travel<12)&exit_).sum(1)/5],1)
    def contact(i):
        return torch.cat([xy[i]/36,(v+u)[i]],1)
    ind=torch.arange(len(p),device=p.device)
    first=contact((ind,0))
    last=contact((ind,(inside.sum(1)-1).clamp_min(0)))
    summary=torch.cat([*envelope,*hist,dwell,first,last],1)
    assert summary.size(1)==D and temporal.size(2)==D
    return spatial,temporal,summary[:,None]


def capture(image,p=None):
    optical=pixels(image)
    if p is None:
        return F.pad(optical,(0,D-V,0,L-P))
    spatial,temporal,global_=movements(p)
    return torch.cat([torch.cat([optical,spatial],2),temporal,global_],1)


def population(z,valid):
    mask=valid[...,None,None]
    n=mask.sum(1).clamp_min(1)
    mu=(z*mask).sum(1)/n
    sd=(((z-mu[:,None]).square()*mask).sum(1)/n).sqrt().clamp_min(.025)
    return torch.cat([mu,sd],-1)


def normalize(z,meta):
    mu,sd=meta.chunk(2,-1)
    return ((z-mu)/sd).clamp(-3.95,3.95)
