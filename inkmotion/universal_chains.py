# SPDX-License-Identifier: AGPL-3.0-only
"""Conditional histograms of chain length, structure, marks and directional runs."""
import torch
from torch import nn
from .universal_runs import BINS
from .universal_reach_transfer import descriptors
FIELDS=34
PHOTO=14
COUNT=14


def standard(x,mask):
    """Population reference at the same glyph, over non-held-out authors only."""
    m=mask[:,:,None]
    n=m.sum(1).clamp_min(1)
    mu=(x*m).sum(1)/n
    floor=x.new_tensor([.5,.05,.06]*2+[.045]*8+[.6]+[.03]*8+[.085]*8+[.04,.03,.025])
    sd=(((x-mu[:,None]).square()*m).sum(1)/n).sqrt().clamp_min(floor)
    z=((x-mu[:,None])/sd[:,None]).clamp(-4,4)
    levels=x.new_tensor([-1.5,-.85,-.4,0.,.4,.85,1.5])
    idx=torch.bucketize(z,levels)
    idx[:,:,COUNT]=(x[:,:,COUNT].long()-1).clamp(0,BINS-1)
    prior=x.new_zeros(len(x),FIELDS,BINS)
    prior.scatter_add_(2,idx.transpose(1,2),m.transpose(1,2).expand(-1,FIELDS,-1).float())
    return z,mu,sd,idx,prior/n[:,:,None]


class Distribution(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.geometry=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,64),nn.LayerNorm(64))
        self.query=nn.Linear(64,64)
        self.key=nn.Linear(64,64)
        self.value=nn.Sequential(nn.Linear(64+FIELDS*2+1,192),nn.SiLU(),nn.Linear(192,192))
        self.predict=nn.Sequential(nn.Linear(64+192+2*FIELDS+1,384),nn.SiLU(),nn.Dropout(.12),
                                   nn.Linear(384,256),nn.SiLU(),nn.Linear(256,FIELDS*BINS))

    def forward(self,src,query,values,valid,online,prior):
        n,k,_=values.shape
        visible=torch.cat([values[:,:,:PHOTO],values[:,:,PHOTO:]*online[:,None,None]],2)
        v=torch.cat([visible,visible.abs()],2)
        x=self.geometry(src)
        y=self.geometry(query)
        keys=self.key(x).reshape(n,k,4,16)
        q=self.query(y).reshape(n,1,4,16)
        score=(keys*q).sum(-1)/4
        w=score.float().masked_fill(~valid[:,:,None],-1.e5).softmax(1)
        embed=self.value(torch.cat([x,v,online[:,None,None].expand(-1,k,1)],2)).reshape(n,k,4,48)
        ctx=(embed*w[:,:,:,None]).sum(1).flatten(1)
        mean=(v*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        r=self.predict(torch.cat([ctx,y,mean,online[:,None]],1)).reshape(n,FIELDS,BINS).float()
        return (prior.clamp_min(1.e-9).log()+r).masked_fill(prior==0,-1.e5).log_softmax(2)
