# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer a short pen passage using other letters with similar neighbours.

This reader sees neither the requested pen path nor an identifier for its
writer. It compares articulations at one boundary at a time. The same network
also handles an initial downstroke and a terminal release.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn
from .transitions26 import WIDTH as W


def affinity(form,code,other,links):
    # A region can be the entire other letter. Never match missing ids at
    # margins. First dimension of form contains only standard geometry.
    def similar(q,r):
        a,b=q.unbind(-1)
        x,y=r.unbind(-1)
        return ((a>0)&(a==y))|((b>0)&((b==x)|(b==y)))
    left=similar(code[...,:2],links[...,:2])
    right=similar(code[...,2:],links[...,2:])
    distance=(form-other).square().sum(-1)
    match=(left.float()+right.float())
    rank=-distance/(1+.28*match)+1.12*match+2.8*(match==2).float()
    edge=((form[...,23:25]-other[...,23:25]).abs().sum(-1)>0)
    rank=rank-3.2*edge
    return rank,match


class Junction(nn.Module):
    def __init__(self,din,d=96):
        super().__init__()
        self.register_buffer('average',torch.zeros(din))
        self.register_buffer('std',torch.ones(din))
        self.d=d
        self.shape=nn.Sequential(nn.Linear(din,d),nn.LayerNorm(d),nn.SiLU(),
                                nn.Linear(d,d),nn.LayerNorm(d))
        self.obs=nn.Sequential(nn.Linear(d+W,d*2),nn.LayerNorm(2*d),nn.SiLU(),
                              nn.Linear(d*2,d),nn.LayerNorm(d))
        self.att=nn.Linear(2*d,d+4)
        self.proj=nn.Linear(d,2*d)
        self.query=nn.Linear(d,2*d)
        self.value=nn.Linear(d,d)
        self.after=nn.Sequential(nn.Linear(d*3,d*2),nn.LayerNorm(2*d),nn.SiLU(),
                                nn.Dropout(.075),nn.Linear(2*d,d),nn.LayerNorm(d))
        self.prefer=nn.Linear(d,64)
        self.test=nn.Linear(d,64)
        self.scale=nn.Parameter(torch.tensor(2.1))
        self.reconstruct=nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,W*2+4))
        self.weight=nn.Parameter(torch.tensor([[.0,.035,.17,.28],[.0,.82,.63,1.4]]))

    def describe(self,x):
        return self.shape(((x-self.average)/self.std).clamp(-5,5))

    def observe(self,form,z):
        return self.obs(torch.cat([form.expand(*z.shape[:-1],-1),z],-1))

    def decode(self,query,refs,z,prior,valid):
        # Q requests x B anonymous hands x K other locations x variables.
        q=self.describe(query)
        src=self.describe(refs)
        b=z.shape[1]
        base=self.observe(src[:,None],z)
        ctx=src[:,None].expand_as(base)
        gate=self.att(torch.cat([ctx,base],3))
        proj=gate[...,:self.d]
        weights=self.weight.clamp(-.4,1.8)
        pref=(prior.float()@weights)[:,None]
        shape=self.proj(src)
        key=self.query(q)
        def average(logits,value):
            v=logits.float()+pref
            inv=v.masked_fill(~valid[:,:,:,None],-1.e4).softmax(2)
            inv=inv*valid[:,:,:,None]
            blocks=value.unflatten(-1,(4,-1))
            return (inv[...,None]*blocks).sum(2).flatten(2)
        geometry=(shape*key[:,None]).unflatten(-1,(4,-1)).sum(3)/(self.d/2)**.5
        first=average(geometry[:,None],self.value(base))
        other=average(geometry[:,None]+gate[...,self.d:],proj)
        h=self.after(torch.cat([q[:,None].expand(-1,b,-1),first,other],2))
        pred=self.reconstruct(h).float()
        shift,scale,categories=pred.split([W,W,4],2)
        return h,shift,scale.clamp(-1.25,.5),categories

    def predict(self,h,form,bank):
        kn=self.observe(self.describe(form)[:,None],bank)
        a=F.normalize(self.prefer(h).float(),dim=2)
        b=F.normalize(self.test(kn).float(),dim=2)
        return self.scale.exp().clamp_max(32)*(a@b.transpose(1,2))
