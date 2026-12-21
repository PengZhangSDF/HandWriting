# SPDX-License-Identifier: AGPL-3.0-only
"""Multiwriter cross-modal training. There are no writer-specific weights.

Start/end and bend maps supervise the static encoder through modality dropout.
Writer labels never enter the network; contrastive episodes pair different
characters from the same hand and use other hands as alternative examples.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from . import atlas


def layer(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,stride=stride,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.f=nn.Sequential(layer(d,d),nn.Conv2d(d,d,3,padding=1,bias=False),nn.BatchNorm2d(d))

    def forward(self,x):
        return F.silu(self.f(x)+x)


class Universal(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(layer(7,32),layer(32,40),Residual(40))
        self.mid=nn.Sequential(layer(40,72,2),Residual(72))
        self.high=nn.Sequential(layer(72,128,2),Residual(128),Residual(128))
        self.embed=nn.Sequential(nn.BatchNorm1d(480),nn.Linear(480,256),nn.BatchNorm1d(256),
                                 nn.SiLU(),nn.Linear(256,128),nn.BatchNorm1d(128))
        self.geometry=nn.Sequential(nn.Linear(480,128),nn.SiLU(),nn.Linear(128,9))
        self.events=nn.Sequential(layer(112,48),nn.Conv2d(48,6,1))

    def forward(self,x):
        a=self.first(x)
        b=self.mid(a)
        c=self.high(b)
        def stats(v):
            v=v.float()
            return [v.mean((2,3)),(v.square().mean((2,3))+1.e-5).sqrt()]
        feat=torch.cat([*stats(a),*stats(b),*stats(c)],1)
        z=F.normalize(self.embed(feat).float(),dim=1)
        geom=self.geometry(feat).float()
        fields=self.events(torch.cat([a,F.interpolate(b,scale_factor=2,mode='nearest')],1)).float()
        return z,geom,fields


def supervision(p):
    stats,motion,events=atlas.targets(p)
    xy=p[:,:,:2]
    draw=p[:,:,2]>0
    v=(xy.roll(-1,1)-xy)*draw[:,:,None]
    u=F.normalize(v,dim=2)
    turn=(1-(u*u.roll(1,1)).sum(2)).clamp(0,2)*draw*draw.roll(1,1)
    ix=((xy+48)*.25).long().clamp(0,23)
    im=p.new_zeros(len(p),24*24)
    im.scatter_add_(1,ix[:,:,0]+24*ix[:,:,1],turn)
    bend=F.avg_pool2d(im.view(-1,1,24,24),3,1,1)*3.
    length=torch.linalg.vector_norm(v,dim=2)
    weight=length/length.sum(1,keepdim=True).clamp_min(1.)
    mid=xy+.5*v
    center=(mid*weight[:,:,None]).sum(1)
    dev=(((mid-center[:,None])**2*weight[:,:,None]).sum(1)+.001).sqrt()
    span=(xy.amax(1)-xy.amin(1))
    left=(length.cumsum(1)-length)
    start=draw & ~F.pad(draw[:,:-1],(1,0))
    continuous=length.cumsum(1)-(left*start).cummax(1).values
    geom=torch.cat([stats,(dev-17.)/6.,(span-63.)/15.,(turn.sum(1,keepdim=True)-12)/10,
                    (continuous.amax(1,keepdim=True)-100.)/75,
                    (weight*torch.abs(u[:,:,0])).sum(1,keepdim=True)*4.-2.],1)
    return geom,torch.cat([motion,events,bend.clamp_max(1.)],1)


def inputs(img,reference,field,available):
    # Larger paper pens and thin public trajectories share a density scale.
    v=F.avg_pool2d(img,2)
    v=v/v.amax((2,3),keepdim=True).clamp_min(.15)
    ref=F.avg_pool2d(reference,2)
    ref=ref/ref.amax((2,3),keepdim=True).clamp_min(.08)
    return torch.cat([v,ref,field[:,1:5]*available,
                      available.expand(-1,1,24,24)],1).contiguous(memory_format=torch.channels_last)
