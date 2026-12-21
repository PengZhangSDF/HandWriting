# SPDX-License-Identifier: AGPL-3.0-only
"""Small shared deformation of ink, preserving the pen states of the source.

The field is predicted on the vertices of the chosen trajectory. Short
distances tie neighbouring movements together. Repeated pen visits to an
intersection constrain, but do not merge, the original pen contacts.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .arc26 import P, K, W


def annotations(p):
    xy,state=p[:,:,:2],p[:,:,2]
    valid=state!=0
    start=valid&F.pad(state[:,:-1]<0,(1,0),value=True)
    stop=state<0
    seg=(xy.roll(-1,1)-xy)*(state>0)[...,None]
    length=seg.norm(dim=2)
    head=F.normalize(seg,dim=2)
    tail=F.pad(head[:,:-1],(0,0,1,0))
    after=length.cumsum(1)
    arc=after-length
    total=after[:,-1:].clamp_min(.1)
    left=arc-(arc*start).cummax(1).values
    right=torch.where(stop,arc,total).flip(1).cummin(1).values.flip(1)-arc
    touches=stop.float().cumsum(1)-stop.float()
    phase=arc/total
    return xy,valid,start,stop,length,head,tail,arc,left,right,touches,phase,total


def inputs(p):
    info=annotations(p)
    xy,valid,start,stop,length,head,tail,arc,left,right,ids,time,total=info
    distances=torch.cdist(xy,xy).square()
    progress=(arc[:,None]-arc[:,:,None]).abs()
    def norm(w):
        w=w*valid[:,None]
        return w/w.sum(2,keepdim=True).clamp_min(.01)
    near=norm((-distances/65).exp())
    far=norm((-distances/534).exp())
    same=ids[:,None]==ids[:,:,None]
    # Absolute proximity and along-contact distance have distinct effects.
    smooth=norm((.53*(-distances/72).exp()+.47*(-progress/6).exp()*same))
    v=F.normalize(head+tail,dim=2)
    pose=torch.stack([start,stop,left/(left+right).clamp_min(1),
                      (-left/8).exp(),(-right/8).exp(),length/12,time,ids/8,
                      (head*tail).sum(2),torch.log1p(left+right)/5],2)
    local=torch.cat([xy/36,head,tail,pose,far@v,near@v,(far@xy-xy)/16],2)
    # A spatial region and a pen-progress interval can refer to the same
    # point without agreeing in writing order.
    grid=torch.linspace(-24,24,3,device=p.device)
    centres=torch.stack(torch.meshgrid(grid,grid,indexing='xy'),2).reshape(P,2)
    xy_bias=-torch.cdist(xy,centres[None]).square()/545
    f=(torch.arange(K,device=p.device)+.5)/K
    temporal=-((time[:,:,None]-f)*K).square()*.94
    align=torch.cat([xy_bias,temporal],2).clamp_min(-9.)
    bias=torch.stack([(-distances/470).clamp_min(-12),(-progress/40).clamp_min(-9),
                      (-progress/13).clamp_min(-10)-2*(~same).float(),torch.zeros_like(distances)],1)
    bias=bias.masked_fill(~valid[:,None,None],-1.e4)
    return local,align,bias,smooth,info


class Warp(nn.Module):
    def __init__(self,d=80):
        super().__init__()
        self.d=d
        self.path=nn.Sequential(nn.Linear(22,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.ref=nn.Sequential(nn.Linear(112+W*3,d*2),nn.LayerNorm(d*2),nn.SiLU(),nn.Linear(d*2,d),
                               nn.LayerNorm(d))
        self.q=nn.Linear(d,d)
        self.read=nn.Linear(d,d*2)
        self.combine=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.relate=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*3))
        self.out=nn.Sequential(nn.Linear(d*3,d*2),nn.LayerNorm(d*2),nn.SiLU(),nn.Dropout(.05),
                               nn.Linear(d*2,d),nn.SiLU(),nn.Linear(d,2))
        self.focus=nn.Parameter(torch.tensor([1.,1.,.56,.35]))

    def forward(self,p,values,alpha=1.):
        x,align,bias,smooth,info=inputs(p)
        xy,valid=info[:2]
        b,n=xy.shape[:2]
        def split(a):
            return a.reshape(b,-1,4,self.d//4).transpose(1,2)
        def attention(q,k,v,mask):
            part=F.scaled_dot_product_attention(split(q),split(k),split(v),attn_mask=mask.to(q.dtype))
            return part.transpose(1,2).reshape(b,n,self.d)
        path=self.path(x)
        r=self.ref(values)
        k,v=self.read(r).chunk(2,-1)
        h=attention(self.q(path),k,v,self.focus.clamp(.12,2.)[None,:,None,None]*align[:,None])
        f=path+self.combine(torch.cat([path,h],-1))
        y=attention(*self.relate(f).chunk(3,-1),bias)
        raw=self.out(torch.cat([f,h,y],-1)).float().tanh()*9
        with torch.autocast('cuda',enabled=False):
            shift=(.34*raw+.66*(smooth@raw))*valid[:,:,None]
            moved=xy+shift*alpha
            low=moved.masked_fill(~valid[:,:,None],100.).amin(1,keepdim=True)
            high=moved.masked_fill(~valid[:,:,None],-100.).amax(1,keepdim=True)
            normalized=(moved-.5*(low+high))*(72./(high-low).amax(2,keepdim=True).clamp_min(1.))
            out=torch.cat([normalized*valid[:,:,None],p[:,:,2:]],2)
        return out,shift,smooth
