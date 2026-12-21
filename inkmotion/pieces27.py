# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-character motion model on nominal runs, multi-run parts and whole glyphs."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .token27 import WIDTH
from .field27 import head

DIM=64


def affinity(q,ids,x,codes):
    # Select the nearest geometric roles in the anonymous supports.
    def gap(a,b):return (q[...,a:b]-x[...,a:b]).square().mean(-1)
    pos=gap(0,2)
    flux=gap(2,4)
    shape=gap(8,22)
    directions=gap(22,46)
    passage=gap(46,54)
    l=gap(55,56)
    ends=gap(59,61)
    same=(ids==codes)&(codes!=0)
    common=same[...,:4].float().sum(-1)
    neighbor=same[...,4:].float().sum(-1)
    match=common+neighbor*.41
    score=(1.43*match-1.43*pos-1.42*flux-1.55*shape-4.4*directions-
          .88*passage-1.8*l-1.6*ends-1.05*gap(57,59)-.57*gap(63,64))
    return score,match


class Pieces(nn.Module):
    def __init__(self,d=112):
        super().__init__()
        self.d=d
        dim=DIM+WIDTH*2
        self.register_buffer('center',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))
        self.descriptor=nn.Sequential(nn.Linear(dim,d*2),nn.GELU(approximate='tanh'),nn.Linear(d*2,d),nn.LayerNorm(d))
        self.position=head(d*3+2,d*2,d)
        self.sign=nn.Sequential(nn.Linear(WIDTH,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.motif=head(d*2,d*2,d)
        self.mix=head(d*2,d*2,d*2)
        self.vote=head(d,d,4)
        self.listen=head(d*2,d,d)
        self.revise=head(d*3,d*2,d)
        self.raw=head(d,d*2,WIDTH*2+2)
        self.point=head(d,d,64)
        self.label=head(d*2,d,64)
        self.temperature=nn.Parameter(torch.tensor(2.5))

    def features(self,base):
        return self.descriptor(((base-self.center)/self.scale).clamp(-5,5))

    def read(self,query,keys,examples,distance,active):
        # query [g,dim], keys [g,r,dim], examples [g,b,r,w].
        q=self.features(query)
        x=self.features(keys)
        n,m,r,_=examples.shape
        a=q[:,None].expand_as(x)
        link=self.position(torch.cat([a,x,x-a,distance],-1))
        context=self.sign(examples)
        direction=link[:,None].expand_as(context)
        delta=self.motif(torch.cat([context,direction],-1))
        value=self.mix(torch.cat([delta+context,direction],-1))
        logits=self.vote(link).float()[:,None].expand(-1,m,-1,-1)
        def summarize(x,w):
            v=x.unflatten(-1,(4,-1))
            weights=w.masked_fill(~active[...,None],-1.e4).softmax(2)*active[...,None]
            return (v*weights[...,None]).sum(2).flatten(2)
        summary=summarize(value,logits).float()
        one,two=summary.chunk(2,-1)
        whole=q[:,None].expand_as(one)
        request=self.listen(torch.cat([one,whole],-1))
        context2=(value[:,:,:,:self.d]*request[:,:,None]).unflatten(-1,(4,-1)).sum(-1)/5.
        detail=summarize(context,logits+context2)
        final=two+self.revise(torch.cat([whole,one,detail],-1))
        raw=self.raw(final).float()
        mu,log,joint=raw.split([WIDTH,WIDTH,2],2)
        return final,mu,log.clamp(-1.8,1.),joint

    def match(self,hidden,query,candidates):
        x=self.features(query)
        code=self.sign(candidates)
        key=self.label(torch.cat([code,x[:,None].expand_as(code)],-1))
        z=self.point(hidden)
        return self.temperature.exp().clamp(1,55)*(
              F.normalize(z.float(),dim=2)@F.normalize(key.float(),dim=2).transpose(1,2))
