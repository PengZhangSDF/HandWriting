# SPDX-License-Identifier: AGPL-3.0-only
"""Read physical pen patterns and the corresponding stroke proportions.

These shared heads see geometry and anonymous cross-character activations.
No head takes character numbers, writer keys, or stored handwriting. Only
a few discrete events from a proposed trajectory are used when asking for
its expected proportions, leaving its size and position to be predicted.
"""
from __future__ import annotations
import torch
from torch import nn
from .field27 import head
from .token27 import WIDTH

# Both outer boundaries can be real lifts or internal points. Also count
# internal releases and near-reversals, capping each count at two.
CLASSES=4*3*3


def pattern(raw):
    release=(raw[...,14:16]>.5).long()
    jumps=raw[...,16].round().long().clamp(0,2)
    reverse=(raw[...,26]*3).round().long().clamp(0,2)
    return release[...,0]+2*release[...,1]+4*jumps+12*reverse


def signs(raw):
    # Coarsely distinguish lead-in and exit direction. In particular, a
    # dot going to the right should not be supervised with a leftward hook.
    q=raw[...,22:26].unflatten(-1,(2,2))
    v=torch.arange(8,device=q.device)*torch.pi/4.
    basis=torch.stack([v.cos(),v.sin()])
    return (q@basis).argmax(-1)


class Proportions(nn.Module):
    def __init__(self,d=128):
        super().__init__()
        self.base=head(112,d*2,d)
        self.cond=head(224+2*WIDTH+2,d*2,d)
        self.check=head(d,d,CLASSES)
        self.entry=nn.Embedding(CLASSES,d)
        self.route=head(d*2,d*2,16)
        self.orientation=nn.Embedding(17,d)
        self.pose=head(3*d,d*2,d)
        self.project=head(d,d*2,2*WIDTH)

    def context(self,meta,h,mu,log,joint):
        q=meta[:,None].expand_as(h)
        zero=self.base(q)
        user=zero+self.cond(torch.cat([q,h,mu,log,joint],-1))
        return zero,user

    def predict(self,hidden,kind,directions):
        mark=self.entry(kind)
        initial,final=directions.unbind(-1)
        pen=self.orientation(initial)+self.orientation(final+8)
        turn=self.route(torch.cat([hidden,mark],-1)).float().unflatten(-1,(2,8))
        out=self.pose(torch.cat([hidden,mark,pen],-1))
        value,noise=self.project(out+hidden).float().chunk(2,-1)
        return value,noise.clamp(-2.,1.),turn
