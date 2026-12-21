# SPDX-License-Identifier: AGPL-3.0-only
"""Calibrate real reach in body units, using untouched public strokes.

Infer the conditional *change* in the distribution of prominent pen-tip
excursions. The eight directions share a regressor. Never fit a private hand.
"""
import torch
from torch import nn
VISIBLE=6
D=14


def arrange(opt,runs):
    # Each feature has an eight-way directional axis. Equivalent macroscopic
    # positions are available in both modes. Photos do not provide directions.
    shape=opt.shape[:-1]
    as_axes=lambda t:t.reshape(*shape,-1,8).transpose(-1,-2)
    return torch.cat([as_axes(opt[...,:48]),as_axes(opt[...,54:102]),as_axes(runs[...,15:31])],-1)


def content(x,ok):
    # The dimensionless ratio of maximum displacement to body size, and
    # the unscaled span, describe whether the content affords a long stroke.
    w=ok[:,:,None]
    n=w.sum(1).clamp_min(1)
    v=x[...,15:31]
    mu=(v*w).sum(1)/n
    sd=(((v-mu[:,None]).square()*w).sum(1)/n).sqrt()
    return torch.cat([mu,sd],1).view(len(x),4,8).transpose(1,2)


def channels(x):
    return torch.cat([x,x.roll(4,-2),.5*(x.roll(1,-2)+x.roll(-1,-2))],-1)


class ExtensionNet(nn.Module):
    """Share a single head across all directions and writing systems."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(3*(D+4)+1,96),nn.SiLU(),nn.Linear(96,64))
        self.q=nn.Linear(12,32)
        self.k=nn.Linear(64,32)
        self.out=nn.Sequential(nn.Linear(64+12+3*D+1,128),nn.SiLU(),nn.Dropout(.07),
                               nn.Linear(128,64),nn.SiLU(),nn.Linear(64,6))

    def forward(self,x,src,tgt,valid,online):
        # x is [batch, reference, direction, field]. All transformations
        # commute with a circular shift of the direction axis.
        b,n,k,_=x.shape
        x=torch.cat([x[...,:VISIBLE],x[...,VISIBLE:]*online[:,None,None,None]],-1)
        q=channels(tgt)
        obs=channels(x)
        h=self.embed(torch.cat([obs,channels(src),online[:,None,None,None].expand(b,n,k,1)],3))
        attn=(self.q(q)[:,None]*self.k(h)).sum(3)/32**.5
        weight=attn.float().masked_fill(~valid[:,:,None],-1.e6).softmax(1)
        ctx=(weight[:,:,:,None]*h).sum(1)
        avg=(obs*valid[:,:,None,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None,None]
        return self.out(torch.cat([ctx,avg,q,online[:,None,None].expand(b,k,1)],2)).float()
