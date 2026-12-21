# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate the range of a free stroke from a writer's other free strokes.

Use only complete, nearly straight physical contacts, excluding air. Estimate
the conditional quartiles from geometry, not from character or author IDs.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .universal_structure import pm,roles


@lru_cache(12000)
def design(c):
    q=pm.shape(c)
    a,b=q[:,0],q[:,-1]
    d=b-a
    size=np.linalg.norm(d,axis=1)
    u=d/size.clip(1)[:,None]
    arc=np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1)
    flat=(size>=12)&(size>=.94*arc)
    mid=(a+b)*.5
    i=np.arange(len(q))
    _,_,group=roles(c)
    part=np.stack([np.ptp(q[group==k],axis=(0,1)) for k in group])
    width=np.ptp(q,axis=(0,1))
    return np.column_stack([mid/36,u,size/72,part/72,np.tile(width/72,(len(q),1)),
        len(q)/15*np.ones(len(q)),i/max(len(q)-1,1),i==0,i==len(q)-1,flat]).astype('f')


def observations(c,p):
    """Assign at most one complete contact to one compatible straight stroke."""
    xy,t=p[:,:,:2],p[:,:,2]
    n,m=t.shape
    row=torch.arange(m,device=p.device)
    start=(t!=0)&F.pad(t[:,:-1]<=0,(1,0),value=True)
    idx=torch.where(start,row,0).cummax(1).values
    first=xy.gather(1,idx[:,:,None].expand(-1,-1,2))
    delta=xy-first
    length=delta.norm(dim=2)
    arc=((xy.roll(-1,1)-xy).norm(dim=2)*(t>0)).cumsum(1)
    arc=arc-F.pad(arc[:,:-1],(1,0)).gather(1,idx)
    valid=(t<0)&(length>6)&(length>.82*arc)
    spec=torch.as_tensor(design(c),device=p.device)
    mid=(xy+first)*.5
    axis=spec[:,2:4]
    diff=mid[:,None]-spec[None,:,None,:2]*36
    along=(diff*axis[:,None]).sum(3)
    cross=(diff*axis[:,None].flip(2)*diff.new_tensor([-1.,1.])).sum(3)
    cos=axis@F.normalize(delta,dim=2).transpose(1,2)
    cost=(along/17)**2+(cross/9)**2+(1-cos)*10
    cost.masked_fill_(~valid[:,None]|(spec[:,None,-1]<.5),1.e5)
    loss,j=cost.min(2)
    back=cost.argmin(1).gather(1,j)
    ok=(loss<3.)&(back==torch.arange(len(spec),device=p.device))
    return spec[:,:-1],length.gather(1,j),ok,j,idx.gather(1,j)


class Lengths(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(13,64),nn.SiLU(),nn.Linear(64,48),nn.LayerNorm(48))
        self.logits=nn.Linear(48,48)
        self.value=nn.Sequential(nn.Linear(49,64),nn.SiLU(),nn.Linear(64,48))
        self.final=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,3))

    def forward(self,forms,length,valid,query):
        x=self.embed(forms)
        q=self.embed(query)
        def heads(x):return x.view(len(x),x.size(1),4,12).transpose(1,2)
        value=self.value(torch.cat([x,length[:,:,None]/72],2))
        h=F.scaled_dot_product_attention(heads(self.logits(q)),heads(x),heads(value),
                                         attn_mask=valid[:,None,None,:])
        a=self.final(torch.cat([q,h.transpose(1,2).reshape_as(q)],2))
        return a.sort(2).values*72
