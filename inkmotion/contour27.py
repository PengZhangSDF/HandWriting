# SPDX-License-Identifier: AGPL-3.0-only
"""Local coordinate corrections constrained by measured pen boundaries.

Only the printed path is displaced. Every position has one displacement,
even on a retraced stroke. Keep each physical contact intact.
"""
from __future__ import annotations
import torch
from .warp26 import annotations
from .splice27 import centered


def smooth(p,delta):
    xy,ok,enter,leave,length,u,v,arc,left,right,part,time,total=annotations(p)
    diff=torch.diff(torch.eye(p.size(1),device=p.device),dim=0)
    live=(p[:,:-1,2]>0)
    # A nearby point on another contact is weak evidence for a shared
    # displacement. Stronger ties along one line protect its continuity.
    gap=torch.cdist(xy,xy).square()
    same=part[:,:,None]==part[:,None,:]
    w=((.35*same+.14)*(-gap/20).exp()+.023*(-gap/213).exp())*ok[:,None]*ok[:,:,None]
    tension=(13/(length[:,:-1].square()+3))*live
    bend=diff[None]/length[:,:-1,None].clamp_min(1.5)
    bend=bend.diff(dim=1)
    straight=(v*u).sum(2)[:,1:-1].relu().square()
    strength=(live[:,1:]&live[:,:-1])*(4+93*straight)
    system=torch.diag_embed(1.+w.sum(2))-w
    system+=diff.T@(tension[...,None]*diff)
    system+=bend.transpose(1,2)@(strength[...,None]*bend)
    shift=torch.linalg.solve(system,delta)
    size=shift.norm(dim=2,keepdim=True)
    limit=10./size.clamp_min(10.)
    return centered(torch.cat([xy+shift*limit*ok[...,None],p[:,:,2:]],2))
