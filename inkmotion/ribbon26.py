# SPDX-License-Identifier: AGPL-3.0-only
"""Shared model for transfer of local pen gestures between different characters.

A reference that shares an identified multi-stroke component gets an attention
prior at the corresponding location, and no other position. The dictionary
never contains handwritten examples, reference IDs or weights.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from handwriting.pen import pen_model as pm
from .fragments26 import F_DIM
from .anchors26 import D
from .parts import description,parse,OPS

M=F_DIM+D


@lru_cache(12000)
def addresses(c):
    """Stroke positions in both the whole and an immediate component."""
    ids,order=description(c)
    n=len(pm.shape(c))
    out=np.zeros((n,2),dtype=np.int32)
    out[:,0]=ord(c)*64+np.arange(n)
    if len(order)!=n or not ids or ids[0] not in OPS:
        return out
    children=parse(ids)[1:]
    for slot,name in enumerate(children):
        if not isinstance(name,str) or name in '？?' or name not in pm.medians():
            continue
        pick=[i for i,s in enumerate(order) if s and s[0]==slot]
        if len(pick)<2 or len(pick)!=len(pm.medians()[name]):
            continue
        out[pick,1]=ord(name)*64+np.arange(len(pick))
    return out


def correspondence(q,x):
    u,v=q.unbind(-1)
    r,s=x.unbind(-1)
    # Compare a whole character only with an identified part in a different one.
    common=(u[:,:,None]==s[:,None,:])|(v[:,:,None]==r[:,None,:])
    pair=(v[:,:,None]>0)&(v[:,:,None]==s[:,None,:])
    return (common|pair).float()


class Ribbon(nn.Module):
    def __init__(self,dim,width=112):
        super().__init__()
        self.width=width
        self.form=nn.Sequential(nn.Linear(dim,width),nn.LayerNorm(width),nn.SiLU(),
                                nn.Linear(width,width),nn.LayerNorm(width))
        self.encode=nn.Sequential(nn.Linear(width+M,width*2),nn.LayerNorm(width*2),nn.SiLU(),
                                  nn.Linear(width*2,width),nn.LayerNorm(width))
        self.k=nn.Linear(width,width)
        self.v=nn.Linear(width,width)
        self.q=nn.Linear(width,width)
        self.k1=nn.Linear(width*2,width)
        self.v1=nn.Linear(width,width)
        self.q1=nn.Sequential(nn.Linear(width*2,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.combine=nn.Sequential(nn.Linear(width*3,width*2),nn.LayerNorm(width*2),nn.SiLU(),
                                   nn.Dropout(.10),nn.Linear(width*2,width),nn.LayerNorm(width))
        self.base_residual=nn.Linear(width,64)
        self.alt=nn.Linear(width,64)
        self.estimate=nn.Linear(width,M*2)
        self.compare=nn.Linear(width,64)
        self.question=nn.Linear(width,64)
        self.edge_bias=nn.Parameter(torch.tensor([.0,1.,3.,4.]))
        self.amount=nn.Parameter(torch.tensor(2.))
        self.amount_local=nn.Parameter(torch.tensor(1.8))

    def decode(self,q,form,z,mask,related):
        # All examples are different characters. Correspondence shifts only the
        # attention distribution and cannot override the missing-example mask.
        n=q.size(0)
        def heads(x):
            return x.view(n,-1,4,self.width//4).transpose(1,2)
        def att(query,key,value):
            bias=related[:,None]*self.edge_bias[None,:,None,None].clamp(-2,6)
            bias=bias.masked_fill(~mask[:,None,None],-1.e4)
            a=F.scaled_dot_product_attention(heads(query),heads(key),heads(value),attn_mask=bias)
            return a.transpose(1,2).reshape(n,-1,self.width)
        x=self.form(form)
        f=self.form(q)
        obs=self.encode(torch.cat([x,z],2))
        first=att(self.q(f),self.k(x),self.v(obs))
        second=att(self.q1(torch.cat([f,first],2)),self.k1(torch.cat([x,obs],2)),self.v1(obs))
        h=self.combine(torch.cat([f,first,second],2))
        mu,log_scale=self.estimate(h).float().chunk(2,dim=-1)
        return h,mu,log_scale.clamp(-1.3,.55)

    def compare_group(self,queries,bank,valid):
        # (..., support hands or candidates, nominal strokes, width)
        keep=valid[...,None,:,None]
        def avg(z):
            return (z*keep).sum(-2)/keep.sum(-2).clamp_min(1)
        def norm(z):
            return F.normalize(z.float(),dim=-1)
        a=norm(self.compare(avg(bank)))
        b=norm(self.question(avg(queries)))
        logits=self.amount.exp().clamp_max(40)*(b@a.transpose(-1,-2))
        k=norm(self.alt(bank)).transpose(-2,-3)
        q=norm(self.base_residual(queries)).transpose(-2,-3)
        local=self.amount_local.exp().clamp_max(24)*(q@k.transpose(-2,-1))
        joint=logits+.6*(local*valid[...,None,None]).sum(-3)/valid.sum(-1)[...,None,None].clamp_min(1)
        return joint,local

    def bank(self,q,target):
        # Accept a shared list of possible movements for the target.
        shape=self.form(q).unsqueeze(-3).expand(*target.shape[:-1],self.width)
        return self.encode(torch.cat([shape,target],-1))
