# SPDX-License-Identifier: AGPL-3.0-only
"""Shared correspondence between spatial observations and ordered pen travel.

The input consists only of different letters. Attention is over those letters
and their cells within a single anonymous style set. An optical observation
has no motion cells at all. The reconstruction heads are shared for both modes.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .arc26 import P, W, PATCHES


class Sequence(nn.Module):
    def __init__(self,d=112):
        super().__init__()
        self.d=d
        self.register_buffer('mean',torch.zeros(PATCHES,W*2))
        self.register_buffer('sd',torch.ones(PATCHES,W*2))
        self.register_buffer('floor',torch.ones(PATCHES,W))
        self.content=nn.Sequential(nn.Linear(W*2,d),nn.LayerNorm(d),nn.SiLU(),
                                   nn.Linear(d,d))
        self.slot=nn.Parameter(torch.randn(PATCHES,d)*.35)
        self.form=nn.LayerNorm(d)
        self.observe=nn.Sequential(nn.Linear(d+W,d*2),nn.LayerNorm(d*2),nn.SiLU(),
                                   nn.Linear(d*2,d),nn.LayerNorm(d))
        self.read=nn.Linear(d,d*2)
        self.query=nn.Linear(d,d)
        self.read_again=nn.Linear(d,d*2)
        self.query_again=nn.Sequential(nn.Linear(d*2,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.mix=nn.Sequential(nn.Linear(d*3,d*2),nn.LayerNorm(d*2),nn.SiLU(),nn.Dropout(.09),
                               nn.Linear(d*2,d),nn.LayerNorm(d))
        self.learn=nn.Sequential(nn.Linear(d,W*2),nn.SiLU(),nn.Linear(W*2,W*2))
        self.key=nn.Linear(d,64)
        self.question=nn.Linear(d,64)
        self.summary=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,80))
        self.survey=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,80))
        self.temperature=nn.Parameter(torch.tensor([2.6,1.8]))

    def geometry(self,meta):
        x=(meta-self.mean)/self.sd
        return self.form(self.content(x.clamp(-4,4))+self.slot)

    def measurements(self,z,meta):
        # Features are standardized by content (from training authors only).
        sd=meta[...,W:]
        return z*(sd/sd.maximum(self.floor))

    def reference(self,z,meta):
        base=self.geometry(meta).expand(*z.shape[:-1],self.d)
        return base,self.observe(torch.cat([base,self.measurements(z,meta)],-1))

    def decode(self,query,base,observed,valid):
        b=observed.size(0)
        # b x reference letters x cells x d. Hide missing letters and
        # every motion cell from photos, including placeholder values.
        m=valid.reshape(b,1,1,-1)
        heads=lambda x:x.reshape(b,-1,4,self.d//4).transpose(1,2)
        q=query.expand(b,-1,-1,-1)
        def attend(question,source):
            key,value=source.chunk(2,dim=-1)
            y=F.scaled_dot_product_attention(heads(question),heads(key),heads(value),attn_mask=m)
            return y.transpose(1,2).reshape_as(q)
        att=attend(self.query(q),self.read(base)+self.read_again(observed))
        more=attend(self.query_again(torch.cat([q,att],-1)),self.read_again(observed))
        out=self.mix(torch.cat([q,att,more],-1))
        shift,log=self.learn(out).float().chunk(2,-1)
        return out,shift,log.clamp(-1.2,.60)

    def match(self,context,bank):
        # Each target letter has an independent set of public templates.
        def aggregate(x):
            return torch.cat([x[...,:P,:].mean(-2),x[...,P:,:].mean(-2)],-1)
        def similarity(a,b):
            return F.normalize(a.float(),dim=-1)@F.normalize(b.float(),dim=-1).transpose(-1,-2)
        t=self.temperature.exp().clamp_max(42)
        body=t[0]*similarity(self.survey(aggregate(context)),self.summary(aggregate(bank)))
        loc=t[1]*similarity(self.question(context).transpose(-2,-3),self.key(bank).transpose(-2,-3))
        return body+loc.mean(-3),loc
