# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate expected human-relevant differences between alternative gestures.

All losses are measured on training-writer pairs. The conditioning hand is
not in the candidate bank. No model step sees the evaluation feedback.
The final choice is a path from one candidate, not a raster average.
"""
from __future__ import annotations
import torch
from torch import nn
from .features26 import SIGHT,RASTER


def orientation(x):
    # Global unsigned principal axes from directional moments, in radians.
    g=x[...,SIGHT:SIGHT+160].reshape(*x.shape[:-1],10,16).sum(-1)
    return (g[...,[1,3]]/g[...,[0,2]].clamp_min(.5)/3).clamp(-.5,.5)


def diff(x,other):
    if not x.shape[-1]:
        return x.new_zeros(len(x),len(other))
    return torch.cdist(x,other,p=1)/max(1,x.shape[-1])


def criteria(pool,profile):
    # Candidates are fixed for all anonymous supports; use a posterior over
    # the same pool to assess the stability of directions and local spans.
    raw=pool.raw
    actual=pool.anchors[1]
    delta=profile['change']
    pred=profile['estimates']
    n=len(delta)
    num=len(raw)
    w=profile['posterior']
    logits=profile['logits']
    y=pool.observations
    angles=orientation(raw)
    feats=[]
    def add(*vals):
        for v in vals:
            if v.ndim==1:
                v=v[None,:]
            if v.ndim!=2:
                raise ValueError(v.shape)
            feats.append(v.expand(n,num))
    add(profile['expectation'],logits/10,profile['radial']/10,profile['joint'],profile['count'],
        profile['deviation'],profile['angle'],profile['landmark'],profile['prior'])
    add(w.sqrt(),(logits-logits.amax(1,keepdim=True))/10,
        (w*logits).sum(1,keepdim=True)/10,
        (w*torch.log(w.clamp_min(1e-9))).sum(1,keepdim=True)/5)
    # Feature families have different dynamic ranges and noise distributions.
    for group in (slice(0,RASTER),slice(RASTER,SIGHT-12),slice(SIGHT-12,SIGHT),
                  slice(SIGHT,SIGHT+160),slice(SIGHT+160,SIGHT+170),
                  slice(SIGHT+170,SIGHT+202),slice(SIGHT+202,SIGHT+206),slice(SIGHT+206,None)):
        a=delta[:,group]
        b=y[:,group]
        add(b.square().mean(1),a@b.T/a.shape[1],
            diff(a,b),diff(w@b,b),a.square().mean(1,keepdim=True))
    for group in ([0],[1],[2],[3,4,5],[6,7],[8,9,10,11,12,13],[14,15],list(range(16,24)),
                  list(range(24,32))):
        a=pred[:,:,group].flatten(1)
        b=actual[:,:,group].flatten(1)
        dev=b-b.mean(0)
        add(diff(a,b),diff(w@b,b),dev.abs().mean(1),
            (a-b.mean(0))@dev.T/a.shape[1])
    # Absolute and relative statistics at both ends, so motion late in a
    # stroke cannot substitute for missing contact at its beginning.
    for idx in [0,-1]:
        a=pred[:,idx]
        b=actual[:,idx]
        add(diff(a,b),diff(w@b,b),diff(a[:,4:8],b[:,4:8]),diff(a[:,8:16],b[:,8:16]))
    for x in (angles,raw[:,SIGHT+202:SIGHT+206],raw[:,[SIGHT-12,SIGHT-7,SIGHT-6,SIGHT-1]]):
        for b in x.T:
            add(b,(b[None]-(w@b)[:,None]).abs())
    for x in (raw[:,SIGHT+202:SIGHT+206],angles):
        add(diff(x,w@x).T)
    for x in (actual[:,:-1,1],actual[:,:-2,2],actual[:,:,0]):
        if x.shape[-1]:
            # Expected absolute and quadratic errors for multimodal contacts.
            m=diff(x,x)
            add(w@m,m.mean(0),diff(w@x,x))
        else:
            z=w.new_zeros(1,num)
            add(z,z,z)
    obs=pool.descriptors
    for j in range(5):
        a=obs[j]
        add((w@a)@a.T,a@a.mean(0))
    add(1.-actual[:,:,0].mean(1),actual[:,:,0].amin(1),
        torch.full((n,1),actual.size(1)/12,device=w.device))
    return torch.stack(feats,2)

# All targets are errors. Scales are fixed, shared units independent of the user.
SCALES=[.14,.10,.13,.14,.25,.26,.24,.19,.34,.5,1.4,.11,.115]
DEFAULT=[.16,.12,.055,.07,.09,.16,.055,.04,.04,.045,.06,.05,.055]


class Utility(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.register_buffer('mu',torch.zeros(d))
        self.register_buffer('sd',torch.ones(d))
        self.net=nn.Sequential(nn.Linear(d,128),nn.LayerNorm(128),nn.SiLU(),
                               nn.Linear(128,96),nn.SiLU(),nn.Linear(96,len(SCALES)))

    def forward(self,x):
        x=((x-self.mu)/self.sd).clamp(-6,6)
        return self.net(x).float()
