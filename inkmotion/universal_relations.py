# SPDX-License-Identifier: AGPL-3.0-only
"""Shared cross-character attention over movement and stroke-coverage examples.

Construct training targets only from the writer-disjoint base split. The
anonymous support set is resampled for every batch; neither character IDs nor
a private writer record are learned parameters.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from handwriting.pen import pen_model as pm
from handwriting.pen import pen_structure
from .gesture_events import tensor
from .universal import graphic
from . import geometry as geo
D=64


def descriptors(c):
    q=pm.shape(c)
    n=len(q)
    group=pen_structure.components(c)[2]
    d=geo.length(np.diff(q,axis=1)).sum(1)
    local=(q[:,::3]-q.mean(1)[:,None])/25
    a=geo.unit(q[:,2]-q[:,0])
    b=geo.unit(q[:,-1]-q[:,-3])
    s=np.column_stack([q[:,0]/36,q[:,-1]/36,a,b,local.reshape(n,-1),d/50,
                       np.arange(n)/max(1,n-1),np.full(n,n/12)])
    rows=[]
    for gap in range(min(n,3)):
        i=np.arange(n-gap)
        j=i+gap
        v=q[j,0]-q[i,-1]
        u=geo.unit(v)
        edge=np.column_stack([s[i],s[j],v/35,geo.length(v)/35,(b[i]*u).sum(1),(a[j]*u).sum(1),
                              group[i]==group[j],np.eye(3)[np.full(len(i),gap)]])
        rows.append(edge)
    return tensor(np.vstack(rows))


def standard(c,e):
    mu=e.mean(0)
    std=e.std(0,unbiased=False).clamp_min(.13)
    return torch.cat([descriptors(c),mu[:,None],std[:,None]],1),mu,std


@torch.inference_mode()
def photo_posterior(target,bank,e,exclude_self=False):
    """Distribution over possible pen contacts for an observed static form."""
    a=graphic(target)
    b=graphic(bank)
    sim=a@b.T
    if exclude_self:
        sim.fill_diagonal_(-1)
    best,ix=sim.topk(min(12,len(e)),1)
    prob=((best-best[:,:1])*56).softmax(1)
    return (prob[:,:,None]*e[ix]).sum(1)


class Relations(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.features=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,D),nn.LayerNorm(D))
        self.value=nn.Sequential(nn.Linear(D+2,128),nn.SiLU(),nn.Linear(128,D))
        self.query=nn.Linear(D,D)
        self.key=nn.Linear(D,D)
        self.decode=nn.Sequential(nn.Linear(2*D,128),nn.SiLU(),nn.Dropout(.13),nn.Linear(128,64),
                                  nn.SiLU(),nn.Linear(64,1))

    def forward(self,support,observed,mask,query):
        x=self.features(support)
        q=self.features(query)
        def heads(t):
            return t.view(len(t),t.size(1),4,D//4).transpose(1,2)
        key=heads(self.key(x))
        val=heads(self.value(torch.cat([x,observed],2)))
        ctx=F.scaled_dot_product_attention(heads(self.query(q)),key,val,attn_mask=mask[:,None,None,:])
        ctx=ctx.transpose(1,2).reshape_as(q)
        return self.decode(torch.cat([q,ctx],2)).squeeze(2)
