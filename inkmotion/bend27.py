# SPDX-License-Identifier: AGPL-3.0-only
"""A continuous displacement of an anonymous pen path, conditioned on ink maps.

Use the ink immediately surrounding a vertex, the current contact, and the
whole path. Opening or closing a contact is handled separately. All public
paths use the same predictor.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .maps27 import L,D,P,K
from .warp26 import annotations
from .field27 import head


def window(p):
    info=annotations(p)
    xy,ok,enter,leave,length,u,v,s,left,right,part,time,total=info
    size=(left+right).clamp_min(1)
    pose=F.normalize(u+v,dim=2)
    dot=(u*v).sum(-1)
    turn=u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
    leading=F.pad(length[:,:-1],(1,0))
    line=(xy.roll(-1,1)-xy)
    arc=s[:,None]-s[:,:,None]
    distance=(xy.square().sum(2)[:,:,None]+xy.square().sum(2)[:,None]-2*(xy@xy.transpose(1,2))).clamp_min(0)
    same=(part[:,:,None]==part[:,None])
    def weights(z):
        return z.masked_fill(~ok[:,None],-1.e4).softmax(-1)
    close=weights(-distance/90)
    medium=weights(-distance/435)
    along=weights(-arc.abs()/8-13*(~same).float())
    stay=weights(-14*(~same).float())
    cond=(.30*close+.48*along+.22*stay)
    channel=torch.stack([enter,leave,dot,turn,(1-dot)*~(enter|leave),
                         length/10,leading/10,left/90,right/90,
                         torch.log1p(size)/5,left/size,part/8,time,
                         (-left/7).exp(),(-right/7).exp(),total.expand_as(time)/380],2)
    # Direction of travel and geometry are preserved even at pen-up endings.
    feature=torch.cat([xy/36,u,v,pose,channel],2)
    motion=torch.cat([xy,pose,enter[...,None],leave[...,None]],2)
    for w in (close,medium,along,stay):
        agg=w@motion
        feature=torch.cat([feature,(agg[:,:,:2]-xy)/20,agg[:,:,2:]],2)
    assert feature.size(2)==48
    grid=xy.new_tensor([-24.,0.,24.])
    q=torch.stack(torch.meshgrid(grid,grid,indexing='xy'),2).reshape(P,2)
    space=-(xy[:,:,None,:]-q).square().sum(3)/521
    centres=(torch.arange(K,device=p.device)+.5)/K
    duration=-((time[:,:,None]-centres)*K).square()*.88
    focus=F.pad(torch.cat([space,duration],2).clamp_min(-10),(0,1),value=-.8)
    prior=torch.stack([(-distance/525).clamp_min(-9),(-arc.abs()/31).clamp_min(-10),
                       (-arc.abs()/15).clamp_min(-9)-3*(~same).float(),torch.zeros_like(distance)],1)
    prior=prior.masked_fill(~ok[:,None,None],-1.e4)
    return feature,focus,prior,cond,ok


class Step(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.d=d
        self.read=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2))
        self.ask=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d))
        self.mix=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*3))
        self.local=nn.Linear(d,d)
        self.out=head(d*2,d*2,d)
        self.sharpness=nn.Parameter(torch.tensor([.95,.38,.2,1.5]))

    def forward(self,q,memory,focus,prior):
        def split(a):
            return a.unflatten(-1,(4,-1)).transpose(1,2)
        def attention(x,k,v,mask):
            a=F.scaled_dot_product_attention(split(x),split(k),split(v),attn_mask=mask.to(x.dtype))
            return a.transpose(1,2).flatten(2)
        bias=focus[:,None]*self.sharpness.clamp(.1,2.5)[None,:,None,None]
        h=attention(self.ask(q),*self.read(memory).chunk(2,-1),bias)
        x=q+self.local(h)
        r=attention(*self.mix(x).chunk(3,-1),prior)
        return x+self.out(torch.cat([x,r],-1))


class Bend(nn.Module):
    def __init__(self,d=96,n=2):
        super().__init__()
        self.path=nn.Sequential(nn.Linear(48,d*2),nn.LayerNorm(d*2),nn.SiLU(),nn.Linear(d*2,d))
        self.sense=nn.Sequential(nn.Linear(D*4,d*2),nn.LayerNorm(d*2),nn.SiLU(),nn.Linear(d*2,d))
        self.where=nn.Parameter(torch.randn(L,d)*.18)
        self.steps=nn.ModuleList([Step(d) for _ in range(n)])
        self.out=head(d*2,2*d,4)

    def forward(self,p,context,strength=1.):
        with torch.autocast('cuda',enabled=False):
            x,focus,prior,smooth,ok=window(p.float())
        h=self.path(x)
        memory=self.sense(context)+self.where
        current=h
        for layer in self.steps:
            current=layer(current,memory,focus,prior)
        step,salience=self.out(torch.cat([h,current],-1)).float().chunk(2,2)
        with torch.autocast('cuda',enabled=False):
            weight=.14+.48*salience.sigmoid()
            move=step.tanh()*12
            delta=(move*weight+(smooth@move)*(1-weight))*ok[...,None]
            pos=p[:,:,:2]+strength*delta
            upper=pos.masked_fill(~ok[:,:,None],-1000).amax(1,keepdim=True)
            lower=pos.masked_fill(~ok[:,:,None],1000).amin(1,keepdim=True)
            xy=(pos-(upper+lower)*.5)*(72/(upper-lower).amax(2,keepdim=True).clamp_min(1.))
            out=torch.cat([xy*ok[:,:,None],p[:,:,2:]],2)
        return out,delta,smooth


def observations(h,mu,log,chosen):
    # The candidate's residual indicates whether it already realizes a forecast.
    return torch.cat([h.float(),mu,log,(chosen-mu)*(-log*.45).exp()],-1)
