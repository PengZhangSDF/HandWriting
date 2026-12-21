# SPDX-License-Identifier: AGPL-3.0-only
"""Predict a distribution of pen motion over content, conditioned on other glyphs.

All matrices are shared. A row is a set of observations, never a lookup key.
Attention spans tokens from the same anonymous set and training-only summary
statistics. Only at training time does a loss compare different rows.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .maps27 import L,D,P,V


def attend(q,k,v,heads,mask=None):
    def split(a):
        return a.unflatten(-1,(heads,-1)).transpose(1,2)
    bias=None if mask is None else mask[:,None,None,:]
    z=F.scaled_dot_product_attention(split(q),split(k),split(v),attn_mask=bias)
    return z.transpose(1,2).flatten(2)


class Mix(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads=heads
        self.project=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d))
        self.fuse=nn.Linear(d,d)
        self.finish=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(approximate='tanh'),
                                  nn.Dropout(.05),nn.Linear(2*d,d))

    def forward(self,x):
        sh=x.shape
        v=x.reshape(-1,sh[-2],sh[-1])
        z=attend(*self.project(v).chunk(3,-1),self.heads)
        h=v+self.fuse(z)
        return (h+self.finish(h)).reshape(sh)


def head(a,h,b):
    return nn.Sequential(nn.LayerNorm(a),nn.Linear(a,h),nn.GELU(approximate='tanh'),nn.Linear(h,b))


class Field(nn.Module):
    def __init__(self,d=128,heads=4):
        super().__init__()
        self.d=d
        self.heads=heads
        self.register_buffer('center',torch.zeros(L,D*2))
        self.register_buffer('scale',torch.ones(L,D*2))
        visual=torch.zeros(L,D,dtype=torch.bool)
        visual[:P,:V]=True
        self.register_buffer('optical',visual)
        self.position=nn.Parameter(torch.randn(L,d)*.18)
        self.content=nn.Sequential(nn.Linear(D*2,d*2),nn.GELU(approximate='tanh'),nn.Linear(d*2,d))
        self.frame=Mix(d,heads)
        self.sense=nn.Linear(D,d)
        self.pair=head(2*d,d*2,d)
        self.context=Mix(d,heads)
        self.paper=nn.Parameter(torch.randn(L,d)*.15)
        self.memory=head(2*d,2*d,2*d)
        self.summary=head(d,2*d,d)
        self.request=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d))
        self.merge=head(3*d,d*2,d)
        self.relate=Mix(d,heads)
        self.seek=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d))
        self.retrieve=head(2*d,d*2,d)
        self.detail=Mix(d,heads)
        self.forecast=head(d,2*d,2*D)
        self.palette=head(d,2*d,64)
        self.compare=head(2*d,d*2,64)
        self.profile=head(d*2,d*2,d)
        self.question=head(d*2,d*2,d)
        self.gain=nn.Parameter(torch.tensor([2.85,2.45]))

    def layout(self,meta):
        t=((meta-self.center)/self.scale).clamp(-5,5)
        return self.frame(self.content(t)+self.position)

    def encode(self,observations,base,online=None):
        if online is not None:
            # A hidden channel is unobserved, including its normalized residual.
            observed=self.optical|online[:,None,None,None]
            observations=observations*observed
        h=self.sense(observations)
        if online is not None:
            h=h+(~online[:,None,None,None])*self.paper
        y=self.pair(torch.cat([h,base.expand_as(h)],-1))
        return self.context(h+y)

    def remember(self,obs,base,active):
        accept=active[:,:,None].expand(-1,-1,L).flatten(1)
        z=torch.cat([obs,base.expand_as(obs)],-1)
        k,v=self.memory(z).flatten(1,2).chunk(2,-1)
        summary=self.summary(obs)
        common=(summary*active[:,:,None,None]).sum(1)/active.sum(1).clamp_min(1)[:,None,None]
        return k,v,accept,common

    def decode(self,memory,base):
        k,v,visible,common=memory
        b=len(k)
        q=base.expand(b,-1,-1,-1)
        def focus(u):
            z=attend(u.flatten(1,2),k,v,self.heads,visible)
            return z.reshape_as(q)
        h=focus(self.request(q))
        summary=common[:,None].expand_as(q)
        stage=self.relate(q+self.merge(torch.cat([q,h,summary],-1)))
        r=focus(self.seek(stage))
        final=self.detail(stage+self.retrieve(torch.cat([stage,r],-1)))
        shift,scale=self.forecast(final).float().chunk(2,-1)
        local=self.palette(final).float()
        whole=self.question(torch.cat([final.mean(2),final[:,:,-1]],-1)).float()
        return final,shift,scale.clamp(-2,1),local,whole

    def candidates(self,z,base):
        h=self.encode(z,base)
        local=self.compare(torch.cat([h,base.expand_as(h)],-1)).float()
        whole=self.profile(torch.cat([h.mean(2),h[:,:,-1]],-1)).float()
        return local,whole

    def match(self,prediction,candidates):
        gains=self.gain.exp().clamp(1.,60.)
        def product(q,k):
            x=F.normalize(q.transpose(0,1).flatten(2),dim=2)
            y=F.normalize(k.transpose(0,1).flatten(2),dim=2)
            return x@y.transpose(1,2)
        local=product(prediction[-2],candidates[0])*gains[0]
        whole=product(prediction[-1],candidates[1])*gains[1]
        return local,whole

    def forward(self,z,meta,mask,online,n):
        base=self.layout(meta)
        x=self.encode(z[:,:n],base[:n],online)
        memory=self.remember(x,base[:n],mask[:,:n])
        pred=self.decode(memory,base[n:])
        scores=self.match(pred,self.candidates(z[:,n:],base[n:]))
        return scores,pred
