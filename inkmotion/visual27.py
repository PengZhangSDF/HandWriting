# SPDX-License-Identifier: AGPL-3.0-only
"""Differentiable descriptors for perceptual comparisons of pen paths.

A contour is represented in B-spline bins by ink, local directions, crossings
and physical pen starts and finishes. Coarse and fine fields are separate.
No optical recognizer or target-language confidence is involved.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .warp26 import annotations

GRID=20
N=128
CHANNELS=15


def sample(p):
    xy,valid,start,stop,length,head,tail,arc,left,right,ids,time,total=annotations(p)
    # Limit stations to actual strokes, stop the gradient through the
    # correspondence to avoid erasing short marks when length changes.
    n=N
    s=((torch.arange(n,device=p.device)+.5)*total/n).detach()
    j=torch.searchsorted((arc+length).detach(),s.contiguous(),right=True).clamp_max(p.size(1)-1)
    idx=j[...,None].expand(-1,-1,2)
    direction=head.gather(1,idx)
    portion=((s-arc.detach().gather(1,j))/length.detach().gather(1,j).clamp_min(.001)).clamp(0,1)
    loc=xy.gather(1,idx)+direction*length.gather(1,j)[...,None]*portion[:,:,None]
    return loc,direction,ids.gather(1,j),total,xy,valid,start,stop,head,tail,arc,time,left,right,ids


def splat(xy,values,size=GRID):
    # Bilinear splatting of actual line elements. The frame extends beyond
    # the normal ink box so a trailing flick retains a nonzero gradient.
    pos=(xy/96+.5)*size-.5
    base=pos.floor()
    off=pos-base
    delta=pos.new_tensor([[0,0],[0,1],[1,0],[1,1]])
    j=base[:,:,None]+delta
    w=(1.-(off[:,:,None]-delta).abs()).prod(3)
    ix=(j[...,0]+size*j[...,1]).long().clamp(0,size*size-1).flatten(1)
    val=(values[:,:,None]*w[:,:,:,None]).flatten(1,2)
    canvas=xy.new_zeros(len(pos),size*size,values.size(2))
    canvas.scatter_add_(1,ix[...,None].expand_as(val),val)
    return canvas.transpose(1,2).reshape(len(pos),values.size(2),size,size)


def normalize(x):
    return F.normalize(x.flatten(2),dim=2,eps=.0005).reshape_as(x)


def group(x):
    return F.normalize(x.flatten(1),dim=1,eps=.0005).reshape_as(x)


def blur(x,r):
    kernel=torch.arange(-r,r+1,device=x.device,dtype=x.dtype)
    w=(-.5*(kernel/(r*.51)).square()).exp()
    w=w/w.sum()
    a=x.flatten(0,1)[:,None]
    h=F.conv2d(a,w[None,None,None,:],padding=(0,r))
    return F.conv2d(h,w[None,None,:,None],padding=(r,0)).reshape_as(x)


def maps(p):
    (loc,direction,ids,total,xy,valid,enter,exit_,u,v,arc,time,left,right,parts)=sample(p)
    theta=torch.arange(8,device=p.device)*torch.pi/4.
    hist=(direction@torch.stack([theta.cos(),theta.sin()])).relu()**7
    mass=torch.ones_like(hist[:,:,:1])/10
    line=splat(loc,torch.cat([mass,hist],-1))
    presence=line[:,:1]
    fine=blur(presence,1)
    broad=blur(presence,2)
    velocity=blur(line[:,1:],2)
    # Reversals and bends when the stroke does not lift.
    curvature=((1-(u*v).sum(2)).relu()*(~(enter|exit_)&valid))
    dots=((left+right<19)&(left+right>0)&(enter|exit_)).float()
    ends=torch.stack([enter,exit_,curvature,dots],2)
    contacts=blur(splat(xy,ends),2)
    return torch.cat([normalize(fine),normalize(broad),group(velocity),
                     normalize(contacts),normalize(blur(presence,3))],1)


def compare(estimate,reference):
    # A common unit norm per channel makes the conditional mean of a
    # normalized map an estimate of expected cosine similarity.
    scale=estimate.shape[-1]
    value=(estimate*reference).flatten(-2).sum(-1)
    return torch.cat([value[...,:2],value[...,2:10].sum(-1,keepdim=True),value[...,10:]],-1)


def target_ink(p):
    return torch.cat([maps(t) for t in p.split(288)])


class Completion(nn.Module):
    """Decode smooth expected maps using population fields and the user's
    shared reference activations. Predict a conditional residual whose spatial
    norm reflects how often that feature repeats across handwriting styles.
    """
    def __init__(self,d=96,width=72):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(384,d*2),nn.LayerNorm(d*2),nn.GELU(),nn.Linear(d*2,d))
        self.mix=nn.Sequential(nn.Linear(96,128),nn.GELU(),nn.Linear(128,64))
        self.key=nn.Conv2d(CHANNELS*2+2,64,3,padding=1)
        self.channel=nn.Sequential(nn.Conv2d(64+64,width,1),nn.GroupNorm(8,width),nn.SiLU())
        self.net=nn.ModuleList([nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width),
                    nn.SiLU(),nn.Conv2d(width,width,3,padding=1)) for _ in range(4)])
        self.out=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,CHANNELS,1))
        self.query=nn.Sequential(nn.Linear(64,d),nn.LayerNorm(d))
        self.kv=nn.Linear(d,d*2)

    def forward(self,features,mean,sd):
        x=self.body(features)
        b,t=x.shape[:2]
        # Set of 9 spatial, 8 ordered and 1 global feature vector.
        token=x.flatten(0,1)
        a=self.mix(token[:,:9]).unflatten(1,(3,3)).permute(0,3,1,2)
        h=F.interpolate(a,size=(GRID,GRID),mode='bilinear',align_corners=True)
        centers=torch.linspace(-1,1,GRID,device=h.device)
        xy=torch.stack(torch.meshgrid(centers,centers,indexing='xy'))[None].expand(len(h),-1,-1,-1)
        def broadcast(y):return y.expand(b,-1,-1,-1,-1).flatten(0,1)
        sel=torch.cat([broadcast(mean)*12,broadcast(sd)*15,xy],1)
        prior=self.key(sel)
        query=self.query(prior.flatten(2).transpose(1,2))
        key,value=self.kv(token).chunk(2,-1)
        def split(x):return x.unflatten(-1,(4,-1)).transpose(1,2)
        delta=F.scaled_dot_product_attention(split(query),split(key),split(value))
        delta=self.mix(delta.transpose(1,2).flatten(2)).transpose(1,2).reshape_as(h)
        z=self.channel(torch.cat([prior,h+delta],1))
        for layer in self.net:
            z=z+layer(z)
        change=self.out(z).float().unflatten(0,(b,t))
        return (mean+(sd+.0015)*change).clamp_min(0.)
