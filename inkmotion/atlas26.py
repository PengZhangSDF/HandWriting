# SPDX-License-Identifier: AGPL-3.0-only
"""Shared prediction of handwriting style from other characters.

The support and query heads share the same stroke encoder. A support
episode can be a set of photos or trajectories. There are no writer IDs,
character IDs, private weights, or trained user vectors in this network.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .features26 import SIGHT, DIM


class Block(nn.Module):
    def __init__(self,n,drop):
        super().__init__()
        self.inner=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,n*2),nn.SiLU(),
                                 nn.Dropout(drop),nn.Linear(n*2,n))

    def forward(self,x):
        return x+self.inner(x)


class Atlas(nn.Module):
    def __init__(self,hidden=320,width=160,drop=.12):
        super().__init__()
        self.register_buffer('mean',torch.zeros(DIM))
        self.register_buffer('sd',torch.ones(DIM))
        self.register_buffer('floor',torch.ones(DIM))
        self.body=nn.Sequential(nn.Linear(2*DIM+1,hidden),nn.LayerNorm(hidden),
                                nn.SiLU(),Block(hidden,drop),Block(hidden,drop))
        self.support=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,width*2))
        self.candidate=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,width))
        self.content=nn.Sequential(nn.Linear(DIM,128),nn.SiLU(),nn.Linear(128,64))
        self.combine=nn.Sequential(nn.Linear(width*2+64,hidden),nn.LayerNorm(hidden),
                                    nn.SiLU(),Block(hidden,drop),nn.LayerNorm(hidden))
        self.query=nn.Linear(hidden,width)
        self.predict=nn.Linear(hidden,DIM)
        self.temperature=nn.Parameter(torch.tensor(2.95))

    def norm(self,x,mu,sd):
        # A nearly invariant patch must not be magnified to unit variance.
        return ((x-mu)/sd.maximum(self.floor)).clamp(-3.8,3.8)

    def standard(self,mu):
        return ((mu-self.mean)/self.sd).clamp(-4,4)

    def encode(self,z,base,mode):
        x=torch.cat([z[...,:SIGHT],z[...,SIGHT:]*mode,base.expand_as(z),mode],-1)
        return self.body(x)

    def reference(self,norm,base,mode):
        return self.support(self.encode(norm,base,mode))

    def candidates(self,norm,base):
        x=self.encode(norm,base,torch.ones_like(norm[...,:1]))
        return F.normalize(self.candidate(x).float(),dim=-1)

    def attend(self,values,refs,valid,targets):
        """One batch of anonymous reference sets and one common query list.

        values: writers x refs x 2d. References can be shared across the
        batch or vary per hand. Content features are population averages.
        """
        k=self.content(refs).float()
        q=self.content(targets).float()
        score=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-1,-2)
        a=(score*7).masked_fill(~valid[:,None,:],-1.e3).softmax(-1)
        # Uniform evidence prevents a single matching radical dominating a hand.
        x,y=values.float().chunk(2,dim=-1)
        whole=(valid[...,None]*x).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        nearby=a@y
        v=torch.cat([whole[:,None].expand_as(nearby),nearby,
                      q[None].expand(len(x),-1,-1)],-1)
        z=self.combine(v)
        query=F.normalize(self.query(z).float(),dim=-1)
        return query,self.predict(z).float()

    def match(self,query,keys):
        # Contrast only within the same character, never across different glyphs.
        return (query.transpose(0,1)@keys.transpose(1,2))*self.temperature.exp().clamp_max(60)

    def forward(self,x,mu,sd,valid,n,mode):
        refs=self.standard(mu[:n])
        targets=self.standard(mu[n:])
        z=self.norm(x,mu[None],sd[None])
        val=self.reference(z[:,:n],refs,mode.expand(-1,n,1))
        keys=self.candidates(z[:,n:],targets).transpose(0,1)
        query,change=self.attend(val,refs,valid[:,:n],targets)
        return self.match(query,keys),change,z[:,n:]
